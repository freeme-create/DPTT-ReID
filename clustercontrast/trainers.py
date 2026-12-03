from __future__ import print_function, absolute_import
from audioop import cross
import time
from .utils.meters import AverageMeter
import torch.nn as nn
import torch
from torch.nn import functional as F
import math
from torch.cuda.amp import GradScaler, autocast # <--- [新增]



def pdist_torch(emb1, emb2):
    '''
    compute the eucilidean distance matrix between embeddings1 and embeddings2
    using gpu
    '''
    m, n = emb1.shape[0], emb2.shape[0]
    emb1_pow = torch.pow(emb1, 2).sum(dim = 1, keepdim = True).expand(m, n)
    emb2_pow = torch.pow(emb2, 2).sum(dim = 1, keepdim = True).expand(n, m).t()
    dist_mtx = emb1_pow + emb2_pow
    dist_mtx = dist_mtx.addmm_(1, -2, emb1, emb2.t())
    # dist_mtx = dist_mtx.clamp(min = 1e-12)
    dist_mtx = dist_mtx.clamp(min = 1e-12).sqrt()
    return dist_mtx 
def softmax_weights(dist, mask):
    max_v = torch.max(dist * mask, dim=1, keepdim=True)[0]
    diff = dist - max_v
    Z = torch.sum(torch.exp(diff) * mask, dim=1, keepdim=True) + 1e-6 # avoid division by zero
    W = torch.exp(diff) * mask / Z
    return W
def normalize(x, axis=-1):
    """Normalizing to unit length along the specified dimension.
    Args:
      x: pytorch Variable
    Returns:
      x: pytorch Variable, same shape as input
    """
    x = 1. * x / (torch.norm(x, 2, axis, keepdim=True).expand_as(x) + 1e-12)
    return x

class ClusterContrastTrainer(object):
    def __init__(self, encoder, memory=None):
        super(ClusterContrastTrainer, self).__init__()
        self.encoder = encoder
        self.memory_ir = memory
        self.memory_rgb = memory
        self.memory_common_rgb= memory
        self.memory_common_ir = memory
        # self.tri = TripletLoss_ADP(alpha = 1, gamma = 1, square = 1)
        self.scaler = GradScaler()  # <--- [新增] 初始化 Scaler
    def train(self, epoch, data_loader_ir,data_loader_rgb, optimizer, print_freq=10, train_iters=400, i2r=None, r2i=None):
        self.encoder.train()

        batch_time = AverageMeter()
        data_time = AverageMeter()
        losses = AverageMeter()
        criterion_tri = OriTripletLoss(256, 0.3) # (batchsize, margin)
        # 建立 Meter 字典，动态记录所有 Loss
        meters = {}

        def update_meter(name, val, avg=True):
            if name not in meters:
                meters[name] = AverageMeter()
            meters[name].update(val)

        end = time.time()
        for i in range(train_iters):
            # load data
            inputs_ir = data_loader_ir.next()
            inputs_rgb = data_loader_rgb.next()
            data_time.update(time.time() - end)

            # # process inputs
            # inputs_ir, labels_ir, indexes_ir = self._parse_data_ir(inputs_ir)
            # inputs_rgb,inputs_rgb1, labels_rgb, indexes_rgb = self._parse_data_rgb(inputs_rgb)
            # # KL any?
            #
            # # forward
            # inputs_rgb = torch.cat((inputs_rgb,inputs_rgb1),0)
            # labels_rgb = torch.cat((labels_rgb,labels_rgb),-1)
            # _,f_out_rgb,f_out_ir,labels_rgb,labels_ir,pool_rgb,pool_ir = self._forward(inputs_rgb,inputs_ir,label_1=labels_rgb,label_2=labels_ir,modal=0)
            # --- [修改点 1]：接收 camids ---
            inputs_ir, labels_ir, cams_ir, indexes_ir = self._parse_data_ir(inputs_ir)
            inputs_rgb, inputs_rgb1, labels_rgb, cams_rgb, indexes_rgb = self._parse_data_rgb(inputs_rgb)
            # -----------------------------

            # --- [修改点 2]：处理相机 ID (转为 0-based 索引) ---
            # SYSU 的相机 ID 通常是 1-6，而 Embedding 层需要 0-5
            # # 如果你的数据集已经是 0-5 则不需要 -1，但通常 ReID 数据集是 1-based
            # cams_ir = cams_ir - 1
            # cams_rgb = cams_rgb - 1
            # ---------------- [工程化健壮写法 START] ----------------


            cams_ir = self._process_cam_ids(cams_ir)
            cams_rgb = self._process_cam_ids(cams_rgb)

            # RGB 数据做了增强 (inputs_rgb 和 inputs_rgb1)，所以 cam ID 也要拼接
            cams_rgb = torch.cat((cams_rgb, cams_rgb), -1)
            # -----------------------------

            # forward
            inputs_rgb = torch.cat((inputs_rgb, inputs_rgb1), 0)
            labels_rgb = torch.cat((labels_rgb, labels_rgb), -1)

            ##  Following is used for clip_usl_model_v0
            # # --- [修改点 3]：传入 cid1 和 cid2 ---
            # _, f_out_rgb, f_out_ir, labels_rgb, labels_ir, pool_rgb, pool_ir = self._forward(
            #     inputs_rgb, inputs_ir,
            #     label_1=labels_rgb, label_2=labels_ir,
            #     modal=0,
            #     cid1=cams_rgb, cid2=cams_ir  # <--- 传入相机 ID
            # )
            # # ------------------------------------
            # # intra-modality nce loss
            # loss_ir = self.memory_ir(f_out_ir, labels_ir)
            # loss_rgb = self.memory_rgb(f_out_rgb, labels_rgb)
            #
            # # cross contrastive learning
            # if r2i:
            #     rgb2ir_labels = torch.tensor([r2i[key.item()] for key in labels_rgb]).cuda()
            #     ir2rgb_labels = torch.tensor([i2r[key.item()] for key in labels_ir]).cuda()
            #     alternate = True
            #     if alternate:
            #         # accl
            #         if epoch % 2 == 1:
            #             cross_loss = 1 * self.memory_rgb(f_out_ir, ir2rgb_labels.long())
            #         else:
            #             cross_loss = 1 * self.memory_ir(f_out_rgb, rgb2ir_labels.long())
            #     else:
            #         cross_loss = self.memory_rgb(f_out_ir, ir2rgb_labels.long()) + self.memory_ir(f_out_rgb, rgb2ir_labels.long())
            #         # Unidirectional
            #         # cross_loss = self.memory_rgb(f_out_ir, ir2rgb_labels.long())
            #         # cross_loss = self.memory_ir(f_out_rgb, rgb2ir_labels.long())
            # else:
            #     cross_loss = torch.tensor(0.0)
            #
            # new_loss_rgb = loss_rgb
            # new_cross_loss = cross_loss
            #
            # loss = loss_ir+new_loss_rgb+0.25*new_cross_loss # total loss
            # optimizer.zero_grad()
            # loss.backward()
            # optimizer.step()
            #
            # losses.update(loss.item())

            ## Following is used for clip_usl_model_v1
            # 接收 feat_common
            optimizer.zero_grad()

            # 2. 开启混合精度 (Scaler)
            with autocast():
                # # [关键修改] 接收 feat_common (确保 _forward 也改了解包)
                # _, f_out_rgb, f_out_ir, labels_rgb, labels_ir, feat_common = self._forward(
                #     inputs_rgb, inputs_ir,
                #     label_1=labels_rgb, label_2=labels_ir,
                #     modal=0,
                #     cid1=cams_rgb, cid2=cams_ir
                # )
                #
                # # ================= 原有 Loss 逻辑 (严格保留) =================
                # # intra-modality nce loss
                # loss_ir = self.memory_ir(f_out_ir, labels_ir)
                # loss_rgb = self.memory_rgb(f_out_rgb, labels_rgb)

                # 接收 Forward 的返回值 (注意解包的数量要对应)
                (
                    f_out,
                    f_out_rgb, f_out_ir,
                    labels_rgb, labels_ir,
                    _, _,  # 原始特征忽略
                    feat_common,
                    feat_rgb_512, feat_ir_512,  # <--- 拿到 512 维特征
                    a_shared, a_rgb, a_ir  # <--- 拿到 512 维锚点
                ) = self.encoder(
                    inputs_rgb, inputs_ir,
                    label_1=labels_rgb, label_2=labels_ir,
                    modal=0,
                    cam1=cams_rgb, cam2=cams_ir
                )

                # 1. 主 ReID Loss (使用 768维，保持高性能)
                loss_ir = self.memory_ir(f_out_ir, labels_ir)
                loss_rgb = self.memory_rgb(f_out_rgb, labels_rgb)
                loss_main = loss_ir + loss_rgb

                # # 2. Common Aux Loss (使用 768维，Split-BN)
                # loss_aux = torch.tensor(0.0).cuda()
                # if feat_common is not None and getattr(self, 'memory_common_rgb', None) is not None:
                #     b = f_out_rgb.size(0)
                #     l_c_rgb = self.memory_common_rgb(feat_common[:b], labels_rgb)
                #     l_c_ir = self.memory_common_ir(feat_common[b:], labels_ir)
                #     loss_aux = l_c_rgb + l_c_ir

                # 3. 文本三角解耦 Loss (使用 512维，利用 CLIP 原生空间)
                # ==================================================

                # (A) 桥梁 Loss (Alignment): RGB/IR 512 -> Shared Anchor
                loss_bridge_rgb = 1.0 - torch.cosine_similarity(feat_rgb_512, a_shared.expand_as(feat_rgb_512)).mean()
                loss_bridge_ir = 1.0 - torch.cosine_similarity(feat_ir_512, a_shared.expand_as(feat_ir_512)).mean()
                loss_bridge = loss_bridge_rgb + loss_bridge_ir

                # (B) 模态吸附 Loss: RGB 512 -> RGB Anchor
                loss_mod_rgb = 1.0 - torch.cosine_similarity(feat_rgb_512, a_rgb.expand_as(feat_rgb_512)).mean()
                loss_mod_ir = 1.0 - torch.cosine_similarity(feat_ir_512, a_ir.expand_as(feat_ir_512)).mean()
                loss_mod = loss_mod_rgb + loss_mod_ir

                # (C) 正交 Loss: Anchors 之间垂直
                sim_shared_rgb = torch.mm(a_shared, a_rgb.t())
                sim_shared_ir = torch.mm(a_shared, a_ir.t())
                loss_ortho = (sim_shared_rgb ** 2) + (sim_shared_ir ** 2)

                # ==================================================


                # cross contrastive learning (PGM 逻辑)
                if r2i:
                    rgb2ir_labels = torch.tensor([r2i[key.item()] for key in labels_rgb]).cuda()
                    ir2rgb_labels = torch.tensor([i2r[key.item()] for key in labels_ir]).cuda()
                    alternate = True
                    if alternate:
                        # accl
                        if epoch % 2 == 1:
                            cross_loss = 1 * self.memory_rgb(f_out_ir, ir2rgb_labels.long())
                        else:
                            cross_loss = 1 * self.memory_ir(f_out_rgb, rgb2ir_labels.long())
                    else:
                        cross_loss = self.memory_rgb(f_out_ir, ir2rgb_labels.long()) + self.memory_ir(f_out_rgb,
                                                                                                      rgb2ir_labels.long())
                else:
                    cross_loss = torch.tensor(0.0).cuda()  # 确保在 cuda 上
                # 汇总总 Loss (保留原有权重 0.25，新增辅助权重 0.5)
                new_loss_rgb = loss_rgb
                new_cross_loss = cross_loss
                # loss = loss_ir + new_loss_rgb + 0.25 * new_cross_loss + 0.5 * loss_aux
                loss = loss_ir + new_loss_rgb + 0.25 * new_cross_loss+ 0.75 * loss_bridge + 0.1 * loss_mod + 0.1 * loss_ortho
                ## ================= 新增: 辅助 Loss (Common Prompt) =================
                # loss_aux = torch.tensor(0.0).cuda()
                # if feat_common is not None:
                #     # feat_common 是 [RGB; IR] 拼接的，需要按 Batch Size 拆分
                #     b = f_out_rgb.size(0)
                #     common_rgb = feat_common[:b]
                #     common_ir = feat_common[b:]
                #
                #     # 让 # 使用刚才挂载的 memory_common_rgb/ir 也能做分类
                #     loss_common_rgb = self.memory_common_rgb(common_rgb, labels_rgb)
                #     loss_common_ir = self.memory_common_ir(common_ir, labels_ir)
                #
                #     loss_aux = loss_common_rgb + loss_common_ir
                # =================================================================


                # ================= 2. 自动正交 Loss (Ortho Loss) =================
                # 只有当 Common Prompt 存在时才计算
                # 权重建议：0.1 (参数级约束不需要太大)
                # loss_ortho = self._compute_ortho_loss(self.encoder)
                # if loss_ortho > 0:
                #     loss += 0.0001 * loss_ortho
                #     update_meter('Loss_Ortho', loss_ortho.item())

                # ================= 3. 辅助 Loss (Common Aux) [你现在的版本] =================
                # 如果 memory_common 存在，就计算
                # (如果你决定不用 Aux 而只用 Ortho，这里会自动跳过)
                if feat_common is not None and getattr(self, 'memory_common_rgb', None) is not None:
                    pass
                    b = f_out_rgb.size(0)
                    l_c_rgb = self.memory_common_rgb(feat_common[:b], labels_rgb)
                    l_c_ir = self.memory_common_ir(feat_common[b:], labels_ir)
                    loss_aux = l_c_rgb + l_c_ir

                    loss += 0.65 * loss_aux
                    update_meter('Loss_Aux', loss_aux.item())
                    # from IPython import embed;embed();quit()
                update_meter('Loss', loss.item())
                update_meter('Loss ir', loss_ir.item())
                update_meter('Loss rgb', new_loss_rgb.item())
                update_meter('Loss cross', new_cross_loss.item())
                update_meter('Loss bridge', loss_bridge.item())
                update_meter('Loss mod', loss_mod.item())
                update_meter('Loss ortho', loss_ortho.item())
            # 3. 反向传播 (Scaler)
            # self.scaler.scale(loss).backward()
            # self.scaler.step(optimizer)
            # self.scaler.update()
            loss.backward()
            optimizer.step()


            losses.update(loss.item())
            # ... (日志打印代码)

            # print log
            batch_time.update(time.time() - end)
            end = time.time()

            # if (i + 1) % print_freq == 0:
            #     print('Epoch: [{}][{}/{}]\t'
            #           'Time {:.3f} ({:.3f})\t'
            #           'Data {:.3f} ({:.3f})\t'
            #           'Loss {:.3f} ({:.3f})\t'
            #           'Loss ir {:.3f}\t'
            #           'Loss rgb {:.3f}\t'
            #           'Loss cross {:.3f}\t'
            #           'Loss ortho {:.3f}\t'
            #           # 'Loss aux {:.3f}\t'
            #         #   'Loss tri rgb {:.3f}\t'
            #         #   'Loss tri ir {:.3f}\t'
            #           .format(epoch, i + 1, len(data_loader_rgb),
            #                   batch_time.val, batch_time.avg,
            #                   data_time.val, data_time.avg,
            #                   losses.val, losses.avg,loss_ir,new_loss_rgb,new_cross_loss,loss_ortho
            #                   #,loss_aux
            #                 #   , loss_tri_rgb
            #                 # , loss_tri_ir
            #                   ))
            if (i + 1) % print_freq == 0:
                # 动态打印所有 Meter
                log_str = "Epoch: [{}][{}/{}]\tTime {:.3f}\tData {:.3f}\t".format(
                    epoch, i + 1, train_iters, batch_time.val, data_time.val)
                for name, meter in meters.items():
                    log_str += "{}: {:.4f}\t".format(name, meter.val)
                print(log_str)
                # from  IPython import embed;embed();quit()

    # def _parse_data_rgb(self, inputs):
    #     imgs,imgs1, _, pids, _, indexes = inputs
    #     return imgs.cuda(),imgs1.cuda(), pids.cuda(), indexes.cuda()
    def _process_cam_ids(self, cams):
        # 获取相机总数
        if hasattr(self.encoder, 'module'):
            total_cams = self.encoder.module.camera_num
        else:
            total_cams = self.encoder.camera_num

        if total_cams == 0: return cams  # 如果没开启相机 Prompt，直接返回

        cams = cams.long()
        if cams.max() >= total_cams or cams.min() >= 1:
            cams = cams - 1
        return torch.clamp(cams, min=0, max=total_cams - 1)

    def _compute_ortho_loss(self, model):
        """
        自动检测模型中的 prompt 参数，计算 Common 与其他所有 Prompt 的正交 Loss
        """
        if hasattr(model, 'module'):
            model = model.module

        # 1. 必须有 Common Prompt 才有正交一说
        if not hasattr(model, 'prompt_common') or not model.use_common:
            return torch.tensor(0.0).cuda()

        p_common = model.prompt_common  # [1, N, D]
        p_c_norm = F.normalize(p_common.squeeze(0), dim=1)

        loss_ortho = torch.tensor(0.0).cuda()
        count = 0

        # 2. 遍历所有可能的 "Specific Prompts"
        # 自动检测 RGB, IR, Camera
        target_prompts = []

        if hasattr(model, 'prompt_rgb') and model.use_modal:
            target_prompts.append(model.prompt_rgb)
        if hasattr(model, 'prompt_ir') and model.use_modal:
            target_prompts.append(model.prompt_ir)
        if hasattr(model, 'prompt_cam') and model.use_cam:
            # prompt_cam 是 [Camera_Num, N, D]，需要展平处理
            # 策略：Common 应该与【每一个】相机的 Prompt 都垂直
            # 为了计算高效，我们可以取平均或者 view 成 [Cam*N, D]
            # 这里选择 view 成 [Cam*N, D] 进行全量正交
            target_prompts.append(model.prompt_cam)

        # 3. 计算正交性
        for p_target in target_prompts:
            # 处理 Shape
            if p_target.dim() == 3 and p_target.size(0) == 1:  # [1, N, D] like RGB/IR
                p_t_flat = p_target.squeeze(0)
            elif p_target.dim() == 3 and p_target.size(0) > 1:  # [C, N, D] like Camera
                p_t_flat = p_target.view(-1, p_target.size(-1))
            else:
                continue

            p_t_norm = F.normalize(p_t_flat, dim=1)

            # 计算余弦相似度矩阵: [N_common, N_target]
            sim_matrix = torch.mm(p_c_norm, p_t_norm.t())

            # 我们希望矩阵中每个元素都接近 0 (即相互垂直)
            loss_ortho += torch.mean(sim_matrix ** 2)
            count += 1

        return loss_ortho  # 已经自动适配了存在的 Prompt
    def _parse_data_rgb(self, inputs):
        # inputs 顺序对应 Preprocessor_color: (img, img1, fname, pid, camid, index)
        imgs, imgs1, _, pids, camids, indexes = inputs
        # 返回增加 camids
        return imgs.cuda(), imgs1.cuda(), pids.cuda(), camids.cuda(), indexes.cuda()
    # def _parse_data_ir(self, inputs):
    #     imgs, _, pids, _, indexes = inputs
    #     return imgs.cuda(), pids.cuda(), indexes.cuda()

    def _parse_data_ir(self, inputs):
        # inputs 顺序对应 Preprocessor: (img, fname, pid, camid, index)
        imgs, _, pids, camids, indexes = inputs
        # 返回增加 camids
        return imgs.cuda(), pids.cuda(), camids.cuda(), indexes.cuda()
    ## Following is used for clip_usl_model_v0
    # def _forward(self, x1, x2, label_1=None,label_2=None,modal=0, cid1=None, cid2=None):
    #     # return self.encoder(x1, x2, modal=modal,label_1=label_1,label_2=label_2)
    #     # 传递 cam1 和 cam2 给 model
    #     return self.encoder(x1, x2, modal=modal, label_1=label_1, label_2=label_2, cam1=cid1, cam2=cid2)

    ## Following is used for clip_usl_model_v1, with independent constrains on conmmon_prompt
    def _forward(self, x1, x2, label_1=None, label_2=None, modal=0, cid1=None, cid2=None):
        # 接收额外的返回值 feat_common
        # 注意：需要修改 model 的 return 数量，这里要解包正确
        ret = self.encoder(x1, x2, modal=modal, label_1=label_1, label_2=label_2, cam1=cid1, cam2=cid2)

        # 解包 (对应 model forward 的 return)
        # feat_bn, feat_bn[:], feat_bn[:], label_1, label_2, feat[:], feat[:], feat_common
        f_out = ret[0]
        f_out_rgb = ret[1]
        f_out_ir = ret[2]
        l1 = ret[3]
        l2 = ret[4]
        # pool_rgb = ret[5] # 如果不需要可以忽略
        # pool_ir = ret[6]
        feat_common = ret[7]  # <--- 拿到 Common 特征

        return f_out, f_out_rgb, f_out_ir, l1, l2, feat_common

class OriTripletLoss(nn.Module):
    """Triplet loss with hard positive/negative mining.
    
    Reference:
    Hermans et al. In Defense of the Triplet Loss for Person Re-Identification. arXiv:1703.07737.
    Code imported from https://github.com/Cysu/open-reid/blob/master/reid/loss/triplet.py.
    
    Args:
    - margin (float): margin for triplet.
    """
    
    def __init__(self, batch_size, margin=0.3):
        super(OriTripletLoss, self).__init__()
        self.margin = margin
        self.ranking_loss = nn.MarginRankingLoss(margin=margin)

    def forward(self, inputs, targets):
        """
        Args:
        - inputs: feature matrix with shape (batch_size, feat_dim)
        - targets: ground truth labels with shape (num_classes)
        """
        n = inputs.size(0)
        
        # Compute pairwise distance, replace by the official when merged
        dist = torch.pow(inputs, 2).sum(dim=1, keepdim=True).expand(n, n)
        dist = dist + dist.t()
        dist.addmm_(1, -2, inputs, inputs.t())
        dist = dist.clamp(min=1e-12).sqrt()  # for numerical stability
        
        # For each anchor, find the hardest positive and negative
        mask = targets.expand(n, n).eq(targets.expand(n, n).t())
        dist_ap, dist_an = [], []
        for i in range(n):
            dist_ap.append(dist[i][mask[i]].max().unsqueeze(0))
            dist_an.append(dist[i][mask[i] == 0].min().unsqueeze(0))
        dist_ap = torch.cat(dist_ap)
        dist_an = torch.cat(dist_an)
        
        # Compute ranking hinge loss
        y = torch.ones_like(dist_an)
        loss = self.ranking_loss(dist_an, dist_ap, y)
        
        # compute accuracy
        correct = torch.ge(dist_an, dist_ap).sum().item()
        return loss, correct