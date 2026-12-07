"""Multi-label chest X-ray classifiers: pretrained backbone + small head, one logit per class.

The forward pass is split into `features()` (last convolutional feature map) and
`classify()` (pool + head) so Grad-CAM / Grad-CAM++ can take gradients with respect to
the final feature map without hooks.
"""
from __future__ import annotations

import timm
import torch
from torch import nn

# Pretrained weight tags (timm). Recorded in every run config for reproducibility.
BACKBONES = {
    "convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k",
    "resnet50": "resnet50.tv2_in1k",
    "efficientnetv2_s": "tf_efficientnetv2_s.in21k_ft_in1k",
}


class MultiLabelClassifier(nn.Module):
    def __init__(self, backbone_name: str, num_classes: int, pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        if backbone_name not in BACKBONES:
            raise ValueError(f"Unknown backbone {backbone_name!r}; choose from {sorted(BACKBONES)}")
        self.backbone_name = backbone_name
        self.weights_tag = BACKBONES[backbone_name]
        # num_classes=0 and global_pool="" -> timm returns the raw feature map from forward_features
        self.backbone = timm.create_model(self.weights_tag, pretrained=pretrained, num_classes=0, global_pool="")
        n_feat = self.backbone.num_features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.LayerNorm(n_feat),
            nn.Dropout(dropout),
            nn.Linear(n_feat, num_classes),
        )
        self.num_classes = num_classes
        cfg = self.backbone.pretrained_cfg
        self.mean = tuple(cfg.get("mean", (0.485, 0.456, 0.406)))
        self.std = tuple(cfg.get("std", (0.229, 0.224, 0.225)))

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """Final convolutional feature map, shape (B, C, h, w)."""
        return self.backbone.forward_features(x)

    def classify(self, feats: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(feats))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Returns logits (B, num_classes). Apply sigmoid for scores; never softmax."""
        return self.classify(self.features(x))

    # ---- fine-tuning helpers -------------------------------------------------
    def freeze_backbone(self, frozen: bool = True) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = not frozen

    def param_groups(self, backbone_lr: float, head_lr: float, weight_decay: float) -> list[dict]:
        """AdamW groups: separate LRs for backbone/head, no weight decay on norms and biases."""
        groups = []
        for module, lr in ((self.backbone, backbone_lr), (self.head, head_lr)):
            decay, no_decay = [], []
            for name, p in module.named_parameters():
                if not p.requires_grad:
                    continue
                (no_decay if p.ndim <= 1 or name.endswith(".bias") else decay).append(p)
            if decay:
                groups.append({"params": decay, "lr": lr, "weight_decay": weight_decay})
            if no_decay:
                groups.append({"params": no_decay, "lr": lr, "weight_decay": 0.0})
        return groups


def build_model(name: str, num_classes: int, pretrained: bool = True, dropout: float = 0.2) -> MultiLabelClassifier:
    return MultiLabelClassifier(name, num_classes, pretrained=pretrained, dropout=dropout)


def count_parameters(model: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad or not trainable_only)
