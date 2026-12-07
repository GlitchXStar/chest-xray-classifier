"""Grad-CAM (Selvaraju et al. 2017) and Grad-CAM++ (Chattopadhyay et al. 2018).

Both use the model's final convolutional feature map (`model.features`) and the class
logit (pre-sigmoid) as the target score. Maps are class-specific, so each finding of a
multi-label image gets its own map.

These maps show which regions increased the score; they do not prove causal reasoning
or clinical correctness.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

METHODS = ("gradcam", "gradcampp")


def _weights(grads: torch.Tensor, acts: torch.Tensor, method: str) -> torch.Tensor:
    """Channel weights (B, C, 1, 1)."""
    if method == "gradcam":
        return grads.mean(dim=(2, 3), keepdim=True)
    if method == "gradcampp":
        # Closed form for an exponential of the score (Chattopadhyay et al., eq. 19)
        g2, g3 = grads.pow(2), grads.pow(3)
        sum_a = acts.sum(dim=(2, 3), keepdim=True)
        denom = 2 * g2 + sum_a * g3
        denom = torch.where(denom != 0, denom, torch.ones_like(denom))
        alpha = g2 / denom
        return (alpha * F.relu(grads)).sum(dim=(2, 3), keepdim=True)
    raise ValueError(f"method must be one of {METHODS}")


def compute_cams(
    model,
    x: torch.Tensor,
    class_indices: list[int] | None = None,
    methods: tuple[str, ...] = METHODS,
    upsample: bool = True,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    """Compute class-specific maps for a batch.

    Returns ({method: tensor (B, K, H, W) in [0, 1]}, logits (B, num_classes)).
    K = len(class_indices). Maps are min-max normalised per image and class; an all-zero
    map means no positive evidence was found for that class.
    """
    was_training = model.training
    model.eval()
    if class_indices is None:
        class_indices = list(range(model.num_classes))
    with torch.enable_grad():
        feats = model.features(x).detach().requires_grad_(True)
        logits = model.classify(feats)
        out = {m: [] for m in methods}
        for k in class_indices:
            grads = torch.autograd.grad(logits[:, k].sum(), feats, retain_graph=True)[0]
            for m in methods:
                w = _weights(grads.float(), feats.float(), m)
                cam = F.relu((w * feats.float()).sum(dim=1))  # (B, h, w)
                out[m].append(cam)
    model.train(was_training)
    result = {}
    for m, cams in out.items():
        cam = torch.stack(cams, dim=1).detach()  # (B, K, h, w)
        if upsample:
            cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)
        result[m] = normalize_maps(cam)
    return result, logits.detach()


def normalize_maps(cam: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    flat = cam.flatten(start_dim=-2)
    lo = flat.min(dim=-1, keepdim=True).values
    hi = flat.max(dim=-1, keepdim=True).values
    norm = (flat - lo) / (hi - lo).clamp(min=eps)
    norm = torch.where((hi - lo) > eps, norm, torch.zeros_like(norm))
    return norm.view_as(cam)
