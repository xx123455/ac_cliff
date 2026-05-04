import torch
import torch.nn as nn
import torch.nn.functional as F


class CliffAwareLoss(nn.Module):
    def __init__(self, regression_weight=1.0, triplet_weight=0.5, triplet_margin=1.0, cliff_boost_weight=0.3):
        super().__init__()
        self.regression_weight = regression_weight
        self.triplet_weight = triplet_weight
        self.triplet_margin = triplet_margin
        self.cliff_boost_weight = cliff_boost_weight
        self.mse_loss = nn.MSELoss()
        self.huber_loss = nn.SmoothL1Loss()

    def forward(self, predictions, targets, cliff_labels=None,
                anchor_emb=None, positive_emb=None, negative_emb=None):
        loss = torch.tensor(0.0, device=predictions.device)
        reg_loss = self.huber_loss(predictions, targets)
        loss = loss + self.regression_weight * reg_loss
        if cliff_labels is not None:
            cliff_mask = (cliff_labels > 0.5).float()
            if cliff_mask.sum() > 0:
                cliff_loss = F.mse_loss(predictions * cliff_mask, targets * cliff_mask, reduction='sum')
                cliff_loss = cliff_loss / (cliff_mask.sum() + 1e-8)
                loss = loss + self.cliff_boost_weight * cliff_loss
        if anchor_emb is not None and positive_emb is not None and negative_emb is not None:
            triplet_loss = self._triplet_loss(anchor_emb, positive_emb, negative_emb)
            loss = loss + self.triplet_weight * triplet_loss
        return loss

    def _triplet_loss(self, anchor, positive, negative):
        pos_dist = F.pairwise_distance(anchor, positive, p=2)
        neg_dist = F.pairwise_distance(anchor, negative, p=2)
        loss = F.relu(pos_dist - neg_dist + self.triplet_margin)
        return loss.mean()


class RegressionLoss(nn.Module):
    def __init__(self, loss_type="huber"):
        super().__init__()
        if loss_type == "mse":
            self.loss_fn = nn.MSELoss()
        elif loss_type == "huber":
            self.loss_fn = nn.SmoothL1Loss()
        elif loss_type == "mae":
            self.loss_fn = nn.L1Loss()
        else:
            self.loss_fn = nn.MSELoss()

    def forward(self, predictions, targets):
        return self.loss_fn(predictions, targets)
