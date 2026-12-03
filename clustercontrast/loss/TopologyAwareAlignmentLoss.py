import torch
import torch.nn as nn
import torch.nn.functional as F


class TopologyAwareAlignmentLoss(nn.Module):
    """Topology-Aware Optimal Transport alignment loss combining soft
    cross-modal contrastive alignment and Gromov-Wasserstein structural alignment.
    """

    def __init__(self, tau=0.05):
        super(TopologyAwareAlignmentLoss, self).__init__()
        self.tau = tau

    def forward(self, features_rgb, features_ir, P_target, D_rgb=None, D_ir=None):
        """
        Args:
            features_rgb (Tensor): RGB features or cluster centers of shape [N, D].
            features_ir (Tensor): IR features or cluster centers of shape [M, D].
            P_target (Tensor): Optimal transport plan of shape [N, M] (detached).
            D_rgb (Tensor, optional): Intra-modality distance matrix [N, N].
            D_ir (Tensor, optional): Intra-modality distance matrix [M, M].
        """
        P = P_target.detach()
        N, M = P.shape

        # 1. Topology-guided soft contrastive loss
        features_rgb_norm = F.normalize(features_rgb, dim=1)
        features_ir_norm = F.normalize(features_ir, dim=1)
        sim_matrix = torch.mm(features_rgb_norm, features_ir_norm.T) / self.tau

        log_prob_rgb2ir = F.log_softmax(sim_matrix, dim=1)
        loss_soft_con = -torch.sum(P * log_prob_rgb2ir) / N

        # 2. Cross-domain Gromov-Wasserstein alignment loss
        loss_gw = torch.tensor(0.0, device=features_rgb.device)
        if D_rgb is not None and D_ir is not None:
            marginal_p = torch.sum(P, dim=1, keepdim=True)      # [N, 1]
            marginal_q = torch.sum(P, dim=0, keepdim=True).T    # [M, 1]

            term1 = torch.sum((D_rgb ** 2) * marginal_p.T)
            term2 = torch.sum((D_ir ** 2) * marginal_q.T)
            term3 = 2 * torch.trace(torch.mm(torch.mm(D_rgb, P), torch.mm(D_ir, P.T)))

            loss_gw = (term1 + term2 - term3) / (N * M)

        return loss_soft_con, loss_gw