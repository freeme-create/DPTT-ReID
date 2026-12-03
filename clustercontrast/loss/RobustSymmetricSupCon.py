import torch
import torch.nn.functional as F

def robust_symmetric_supcon(features_v, features_t, labels, reliability=None, tau=0.05):
    """
    鲁棒对称多模态监督对比损失
    features_v: 视觉特征 [B, D]
    features_t: 文本特征 [B, D]
    labels: 伪标签 [B]
    reliability: 样本可靠性得分 [B] (可选，0~1之间)
    tau: 温度系数
    """
    # 1. 特征 L2 归一化 (确保点乘等于余弦相似度)
    v = F.normalize(features_v, p=2, dim=1)
    t = F.normalize(features_t, p=2, dim=1)

    # 2. 计算相似度矩阵与 Logits (引入温度系数 tau 锐化分布)
    logits_v2t = torch.matmul(v, t.t()) / tau  # 视觉找文本
    logits_t2v = logits_v2t.t()                # 文本找视觉

    # 3. 构建正样本 Mask [B, B]
    mask = torch.eq(labels.unsqueeze(1), labels.unsqueeze(0)).float().to(features_v.device)

    # -----------------------------------------------------------
    # [核心精华] 融入可靠性 (Reliability-Aware Mask)
    # 如果两个样本被聚为一类，但其中有样本的可靠性很低，我们就削弱它们之间的拉力
    # -----------------------------------------------------------
    if reliability is not None:
        # 取两者之间较小的可靠性作为成对可靠性
        # rel_matrix = torch.min(reliability.unsqueeze(1), reliability.unsqueeze(0))
        rel_matrix =reliability.unsqueeze(1)
        # 软化 Mask！原本是 1.0 的正样本权重，现在变成了比如 0.51
        mask = mask * rel_matrix

    # 4. 计算 Log-Softmax (自带了防数值溢出的 max 减法技巧)
    log_prob_v2t = F.log_softmax(logits_v2t, dim=1)
    log_prob_t2v = F.log_softmax(logits_t2v, dim=1)

    # 5. 只累加正样本的 log_prob，并求平均
    # (mask.sum(1) + 1e-8) 是为了防止有孤立样本导致分母为 0
    mean_log_prob_v2t = (mask * log_prob_v2t).sum(1) / (mask.sum(1) + 1e-8)
    mean_log_prob_t2v = (mask * log_prob_t2v).sum(1) / (mask.sum(1) + 1e-8)

    # 6. 对称求和并取负号
    loss = -0.5 * (mean_log_prob_v2t.mean() + mean_log_prob_t2v.mean())

    return loss