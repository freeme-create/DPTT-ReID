# import collections
# import numpy as np
# from abc import ABC
# import torch
# import torch.nn.functional as F
# from torch import nn, autograd
#
#
# class CM(autograd.Function):
#
#     @staticmethod
#     def forward(ctx, inputs, targets, features, momentum):
#         ctx.features = features
#         ctx.momentum = momentum
#         ctx.save_for_backward(inputs, targets)
#         outputs = inputs.mm(ctx.features.t())
#
#         return outputs
#
#     @staticmethod
#     def backward(ctx, grad_outputs):
#         inputs, targets = ctx.saved_tensors
#         grad_inputs = None
#         if ctx.needs_input_grad[0]:
#             grad_inputs = grad_outputs.mm(ctx.features)
#
#         # momentum update
#         for x, y in zip(inputs, targets):
#             ctx.features[y] = ctx.momentum * ctx.features[y] + (1. - ctx.momentum) * x
#             ctx.features[y] /= ctx.features[y].norm()
#
#         return grad_inputs, None, None, None
#
#
# def cm(inputs, indexes, features, momentum=0.5):
#     return CM.apply(inputs, indexes, features, torch.Tensor([momentum]).to(inputs.device))
#
#
# class CM_Hard(autograd.Function):
#
#     @staticmethod
#     def forward(ctx, inputs, targets, features, momentum):
#         ctx.features = features
#         ctx.momentum = momentum
#         ctx.save_for_backward(inputs, targets)
#         outputs = inputs.mm(ctx.features.t())
#
#         return outputs
#
#     @staticmethod
#     def backward(ctx, grad_outputs):
#         inputs, targets = ctx.saved_tensors
#         grad_inputs = None
#         if ctx.needs_input_grad[0]:
#             grad_inputs = grad_outputs.mm(ctx.features)
#
#         batch_centers = collections.defaultdict(list)
#         for instance_feature, index in zip(inputs, targets.tolist()):
#             batch_centers[index].append(instance_feature)
#
#         for index, features in batch_centers.items():
#             distances = []
#             for feature in features:
#                 distance = feature.unsqueeze(0).mm(ctx.features[index].unsqueeze(0).t())[0][0]
#                 distances.append(distance.cpu().numpy())
#
#             median = np.argmin(np.array(distances))
#             ctx.features[index] = ctx.features[index] * ctx.momentum + (1 - ctx.momentum) * features[median]
#             ctx.features[index] /= ctx.features[index].norm()
#
#         return grad_inputs, None, None, None
#
#
# def cm_hard(inputs, indexes, features, momentum=0.5):
#     return CM_Hard.apply(inputs, indexes, features, torch.Tensor([momentum]).to(inputs.device))
#
#
# class ClusterMemory(nn.Module, ABC):
#     def __init__(self, num_features, num_samples, temp=0.05, momentum=0.2, use_hard=False):
#         super(ClusterMemory, self).__init__()
#         self.num_features = num_features
#         self.num_samples = num_samples
#
#         self.momentum = momentum
#         self.temp = temp
#         self.use_hard = use_hard
#
#         self.register_buffer('features', torch.zeros(num_samples, num_features))
#
#     def forward(self, inputs, targets, momentum=None):
#         if not momentum:
#             inputs = F.normalize(inputs, dim=1).cuda()
#             if self.use_hard:
#                 outputs = cm_hard(inputs, targets, self.features, self.momentum)
#             else:
#                 outputs = cm(inputs, targets, self.features, self.momentum)
#             outputs /= self.temp
#             loss = F.cross_entropy(outputs, targets)
#             return loss
#             # dynamic ccl loss
#             # lamda = 0.5
#             # weight = torch.pow((1 - F.softmax(outputs,1)), lamda)
#             # outputs = F.softmax(outputs, dim=1)
#             # loss = 0.0
#             # for b in range(targets.shape[0]):
#             #     loss -= torch.pow((1 - outputs[b][targets[b]]), lamda) * torch.log(outputs[b][targets[b]])
#             # return loss / targets.shape[0]
#         # cross specific momentum
#         else:
#             inputs = F.normalize(inputs, dim=1).cuda()
#             if self.use_hard:
#                 outputs = cm_hard(inputs, targets, self.features, momentum)
#             else:
#                 outputs = cm(inputs, targets, self.features, momentum)
#             outputs /= self.temp
#             loss = F.cross_entropy(outputs, targets)
#             return loss
#             # dynamic ccl loss
#             # lamda = 0.5
#             # weight = torch.pow((1 - F.softmax(outputs,1)), lamda)
#             # outputs = F.softmax(outputs, dim=1)
#             # loss = 0.0
#             # for b in range(targets.shape[0]):
#             #     loss -= torch.pow((1 - outputs[b][targets[b]]), lamda) * torch.log(outputs[b][targets[b]])
#             # return loss / targets.shape[0]
# 文件: clustercontrast/models/cm.py

import collections
import numpy as np
from abc import ABC
import torch
import torch.nn.functional as F
from torch import nn, autograd
from ..loss.CELoss_Smooth import  CrossEntropyLabelSmooth


class CM(autograd.Function):

    @staticmethod
    def forward(ctx, inputs, targets, features, momentum):
        ctx.features = features
        ctx.momentum = momentum
        ctx.save_for_backward(inputs, targets)
        outputs = inputs.mm(ctx.features.t())

        return outputs

    @staticmethod
    def backward(ctx, grad_outputs):
        inputs, targets = ctx.saved_tensors
        grad_inputs = None
        if ctx.needs_input_grad[0]:
            # [修复] 显式转换 grad_outputs 类型以匹配 features (通常为 float32)
            grad_inputs = grad_outputs.to(ctx.features.dtype).mm(ctx.features)

        # momentum update
        for x, y in zip(inputs, targets):
            # 注意: 如果 inputs 是 float16, 这里加法会自动提升为 float32，通常没问题
            ctx.features[y] = ctx.momentum * ctx.features[y] + (1. - ctx.momentum) * x.to(ctx.features.dtype)
            ctx.features[y] /= ctx.features[y].norm()

        return grad_inputs, None, None, None


def cm(inputs, indexes, features, momentum=0.5):
    return CM.apply(inputs, indexes, features, torch.Tensor([momentum]).to(inputs.device))


class CM_Hard(autograd.Function):

    @staticmethod
    def forward(ctx, inputs, targets, features, momentum):
        ctx.features = features
        ctx.momentum = momentum
        ctx.save_for_backward(inputs, targets)
        outputs = inputs.mm(ctx.features.t())

        return outputs

    @staticmethod
    def backward(ctx, grad_outputs):
        inputs, targets = ctx.saved_tensors

        # [修复] 统一输入类型，防止后面计算距离时报错
        if inputs.dtype != ctx.features.dtype:
            inputs = inputs.to(ctx.features.dtype)

        grad_inputs = None
        if ctx.needs_input_grad[0]:
            # [修复] 类型对齐
            grad_inputs = grad_outputs.to(ctx.features.dtype).mm(ctx.features)

        batch_centers = collections.defaultdict(list)
        for instance_feature, index in zip(inputs, targets.tolist()):
            batch_centers[index].append(instance_feature)

        for index, features in batch_centers.items():
            distances = []
            for feature in features:
                # 这里 inputs 已经转为 float32，计算不会报错
                distance = feature.unsqueeze(0).mm(ctx.features[index].unsqueeze(0).t())[0][0]
                distances.append(distance.cpu().numpy())

            median = np.argmin(np.array(distances))
            ctx.features[index] = ctx.features[index] * ctx.momentum + (1 - ctx.momentum) * features[median]
            ctx.features[index] /= ctx.features[index].norm()

        return grad_inputs, None, None, None


def cm_hard(inputs, indexes, features, momentum=0.5):
    return CM_Hard.apply(inputs, indexes, features, torch.Tensor([momentum]).to(inputs.device))


class CM_HCL(autograd.Function):

    @staticmethod
    def forward(ctx, inputs, targets, features, momentum):
        ctx.features = features
        ctx.momentum = momentum
        ctx.save_for_backward(inputs, targets)
        outputs = inputs.mm(ctx.features.t())

        return outputs

    @staticmethod
    def backward(ctx, grad_outputs):
        inputs, targets = ctx.saved_tensors
        nums = len(ctx.features) // 2

        # ==========================================
        # [修复 1] 统一 inputs 的类型，防止后续算距离时 float16 和 float32 冲突
        # ==========================================
        if inputs.dtype != ctx.features.dtype:
            inputs = inputs.to(ctx.features.dtype)

        grad_inputs = None
        if ctx.needs_input_grad[0]:
            # grad_inputs = grad_outputs.mm(ctx.features)
            # ==========================================
            # [修复 2] 强制把传回来的 float16 梯度转成 float32，再和中心做矩阵乘法
            # ==========================================
            grad_inputs = grad_outputs.to(ctx.features.dtype).mm(ctx.features)

        batch_centers = collections.defaultdict(list)
        for instance_feature, index in zip(inputs, targets.tolist()):
            batch_centers[index].append(instance_feature)

        for index, features in batch_centers.items():
            distances = []
            for feature in features:
                distance = feature.unsqueeze(0).mm(ctx.features[index].unsqueeze(0).t())[0][0]
                distances.append(distance.cpu().numpy())

            mean = torch.stack(features, dim=0).mean(0)
            ctx.features[index] = ctx.features[index] * ctx.momentum + (1 - ctx.momentum) * mean
            ctx.features[index] /= ctx.features[index].norm()

            hard = np.argmin(np.array(distances))
            ctx.features[index + nums] = ctx.features[index + nums] * ctx.momentum + (1 - ctx.momentum) * features[hard]
            ctx.features[index + nums] /= ctx.features[index + nums].norm()

        return grad_inputs, None, None, None


def cm_hcl(inputs, indexes, features, momentum=0.5):
    return CM_HCL.apply(inputs, indexes, features, torch.Tensor([momentum]).to(inputs.device))

class ClusterMemory(nn.Module, ABC):
    def __init__(self, num_features, num_samples, temp=0.05, momentum=0.2, mode='CM', smooth=0,num_instances=0,use_hard=False):
        super(ClusterMemory, self).__init__()
        self.num_features = num_features
        self.num_samples = num_samples

        self.momentum = momentum
        self.temp = temp
        self.use_hard = use_hard
        self.mode = mode

        # self.register_buffer('features', torch.zeros(num_samples, num_features))
        if smooth > 0:
            self.cross_entropy = CrossEntropyLabelSmooth(self.num_samples, 0.1, True)
            print('>>> Using CrossEntropy with Label Smoothing.')
        else:
            self.cross_entropy = nn.CrossEntropyLoss().cuda()
        if self.mode == 'CM':
            self.register_buffer('features', torch.zeros(num_samples, num_features))
        elif self.mode == 'CMhcl':
            self.register_buffer('features', torch.zeros(2 * num_samples, num_features))
        else:
            raise TypeError('Cluster Memory {} is invalid!'.format(self.mode))
    # def forward(self, inputs, targets, momentum=None):
    #     # inputs 可能是 float16 (autocast), features 是 float32
    #     # 我们在传入 cm/cm_hard 前，可以不转 inputs，让 forward 里的 mm 自动处理(如果支持)
    #     # 但为了稳妥，这里建议强制 inputs 转为 features 类型
    #     inputs = F.normalize(inputs, dim=1).cuda()
    #
    #     # [可选优化] 确保 inputs 类型与 features 一致，避免 forward 里的 mm 潜在问题
    #     # inputs = inputs.to(self.features.dtype)
    #
    #     if momentum is None:
    #         momentum = self.momentum
    #
    #     if self.use_hard:
    #         outputs = cm_hard(inputs, targets, self.features, momentum)
    #     else:
    #         outputs = cm(inputs, targets, self.features, momentum)
    #
    #     outputs /= self.temp
    #     loss = F.cross_entropy(outputs, targets)
    #     return loss

    # def forward(self, inputs, targets, momentum=None, weights=None):  # [修改] 新增 weights 参数
    #     # inputs: [B, Dim], targets: [B]
    #
    #     # 归一化 (确保 inputs 类型与 features 一致)
    #     inputs = F.normalize(inputs, dim=1).cuda()
    #
    #     if momentum is None:
    #         momentum = self.momentum
    #
    #     # 计算 Logits
    #     if self.use_hard:
    #         outputs = cm_hard(inputs, targets, self.features, momentum)
    #     else:
    #         outputs = cm(inputs, targets, self.features, momentum)
    #
    #     outputs /= self.temp
    #
    #     # [核心修改] 支持加权 Loss (Meta-Learning / Reliability-Aware)
    #     if weights is not None:
    #         # reduction='none' 算出每个样本的 loss
    #         loss = F.cross_entropy(outputs, targets, reduction='none')
    #         # 乘以权重后求平均
    #         loss = (loss * weights).mean()
    #     else:
    #         loss = F.cross_entropy(outputs, targets)
    #
    #     return loss
    # 修改 forward 函数签名，接收 reliability
    def forward(self, inputs, targets, momentum=None, reliability=None,reduction='mean'):
        inputs = F.normalize(inputs, dim=1).cuda()
        if self.mode == 'CM':
            if momentum is None:
                momentum = self.momentum

            if self.use_hard:
                outputs = cm_hard(inputs, targets, self.features, momentum)
            else:
                outputs = cm(inputs, targets, self.features, momentum)

            # ---------------------------------------------------------------------
            # 【创新点：Meta-Learning】可靠性自适应温度 (Reliability-Adaptive Temperature)
            # ---------------------------------------------------------------------
            # 原理：样本越不可信(reliability低) -> 温度越高 -> 分布越平滑 -> 抗噪
            # 样本越可信(reliability高) -> 温度越低(接近原始temp) -> 判别性越强

            if reliability is not None:
                # 1. 将 reliability (0~1) 映射到温度系数
                # 假设原始 temp=0.05
                # reliability=1.0 (靠谱) -> temp_dynamic = 0.05
                # reliability=0.0 (离谱) -> temp_dynamic = 0.05 + 0.1 = 0.15 (更平滑)

                # 确保 reliability 维度匹配 [B, 1]
                if reliability.dim() == 1:
                    reliability = reliability.unsqueeze(1)

                # 动态温度公式: T_new = T_base + lambda * (1 - reliability)
                # lambda 设为 0.1 左右比较合适
                lambda_temp = 0.01
                # from IPython import embed;embed();quit()
                dynamic_temp = self.temp + lambda_temp * (1.0 - reliability)

                outputs /= dynamic_temp
            else:
                outputs /= self.temp

            loss = F.cross_entropy(outputs, targets,reduction=reduction)
            return loss
        elif self.mode == 'CMhcl':
            if momentum is None:
                momentum = self.momentum
            outputs = cm_hcl(inputs, targets, self.features, self.momentum)
            if reliability is not None:
                # 1. 将 reliability (0~1) 映射到温度系数
                # 假设原始 temp=0.05
                # reliability=1.0 (靠谱) -> temp_dynamic = 0.05
                # reliability=0.0 (离谱) -> temp_dynamic = 0.05 + 0.1 = 0.15 (更平滑)

                # 确保 reliability 维度匹配 [B, 1]
                if reliability.dim() == 1:
                    reliability = reliability.unsqueeze(1)

                # 动态温度公式: T_new = T_base + lambda * (1 - reliability)
                # lambda 设为 0.1 左右比较合适
                lambda_temp = 0.01
                # from IPython import embed;embed();quit()
                dynamic_temp = self.temp + lambda_temp * (1.0 - reliability)

                outputs /= dynamic_temp
            else:
                outputs /= self.temp

            mean, hard = torch.chunk(outputs, 2, dim=1)
            r = 0.2
            loss = 0.5 * (self.cross_entropy(hard, targets) + torch.relu(self.cross_entropy(mean, targets) - r))
            # loss = 0.5 * (self.cross_entropy(hard, targets) + self.cross_entropy(mean, targets))
            return loss

