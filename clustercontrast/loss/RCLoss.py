import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
# from IPython import embed

class RCLoss(nn.Module):
    def __init__(self, sigma=1, delta=1):
        super(RCLoss, self).__init__()
        self.sigma = sigma
        self.delta = delta

    def forward(self, s_emb, t_emb):
        N = len(s_emb)
        S_dist = torch.cdist(s_emb, s_emb)
        S_dist = S_dist / S_dist.mean(1, keepdim=True)

        with torch.no_grad():
            T_dist = torch.cdist(t_emb, t_emb)
            W = torch.exp(-T_dist.pow(2) / self.sigma)

            identity_matrix = torch.eye(N).cuda(non_blocking=True)
            pos_weight = (W) * (1 - identity_matrix)
            neg_weight = (1 - W) * (1 - identity_matrix)

        pull_losses = torch.relu(S_dist).pow(2) * pos_weight
        push_losses = torch.relu(self.delta - S_dist).pow(2) * neg_weight

        loss = (pull_losses.sum() + push_losses.sum()) / (len(s_emb) * (len(s_emb) - 1))

        return loss


def pdist(A, B, squared=False, eps=1e-12):
    D = A.pow(2).sum(1) + (-2) * B.mm(A.t())
    D = (B.pow(2).sum(1) + D.t()).clamp(min=eps)

    if not squared:
        D = D.sqrt()

    if torch.equal(A, B):
        D = D.clone()
        D[range(len(A)), range(len(A))] = 0

    return D