"""Multi-label losses on logits. Start with plain BCE; others are compared on validation data."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def positive_weights(labels: np.ndarray, cap: float = 10.0) -> torch.Tensor:
    """neg/pos per class from training labels (N, C), capped to avoid huge weights."""
    labels = np.asarray(labels, dtype=np.float64)
    pos = labels.sum(axis=0)
    neg = labels.shape[0] - pos
    w = np.where(pos > 0, neg / np.maximum(pos, 1e-9), 1.0)
    return torch.tensor(np.minimum(w, cap), dtype=torch.float32)


class FocalLoss(nn.Module):
    """Binary focal loss (Lin et al. 2017) on logits."""

    def __init__(self, gamma: float = 2.0, alpha: float | None = None):
        super().__init__()
        self.gamma, self.alpha = gamma, alpha

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)
        loss = (1 - p_t) ** self.gamma * bce
        if self.alpha is not None:
            loss = loss * (self.alpha * targets + (1 - self.alpha) * (1 - targets))
        return loss.mean()


class AsymmetricLoss(nn.Module):
    """Asymmetric loss (Ridnik et al. 2021) on logits; supports soft targets."""

    def __init__(self, gamma_neg: float = 4.0, gamma_pos: float = 0.0, clip: float = 0.05, eps: float = 1e-8):
        super().__init__()
        self.gamma_neg, self.gamma_pos, self.clip, self.eps = gamma_neg, gamma_pos, clip, eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        p = torch.sigmoid(logits)
        p_neg = (p - self.clip).clamp(min=0) if self.clip > 0 else p  # probability shifting for negatives
        loss_pos = targets * torch.log(p.clamp(min=self.eps)) * (1 - p) ** self.gamma_pos
        loss_neg = (1 - targets) * torch.log((1 - p_neg).clamp(min=self.eps)) * p_neg ** self.gamma_neg
        return -(loss_pos + loss_neg).mean()


def build_loss(name: str, pos_weight: torch.Tensor | None = None, **kwargs) -> nn.Module:
    name = name.lower()
    if name == "bce":
        return nn.BCEWithLogitsLoss()
    if name == "weighted_bce":
        if pos_weight is None:
            raise ValueError("weighted_bce needs pos_weight (see positive_weights)")
        return nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    if name == "focal":
        return FocalLoss(**kwargs)
    if name == "asl":
        return AsymmetricLoss(**kwargs)
    raise ValueError(f"Unknown loss {name!r}")
