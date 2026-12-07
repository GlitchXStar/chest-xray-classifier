"""Image preprocessing and augmentation for chest X-rays.

Grayscale in, 3-channel ImageNet-normalised tensor out. Aspect ratio is kept with
letterbox padding. Training augmentation is deliberately mild and never flips the image
(heart position matters for cardiomegaly).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from torchvision.transforms import v2

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def letterbox(gray: np.ndarray, size: int) -> tuple[np.ndarray, dict]:
    """Resize the long side to `size` and pad to a square. Returns image and the mapping
    needed to move box coordinates from the source image into the output image."""
    h, w = gray.shape[:2]
    scale = size / max(h, w)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    resized = cv2.resize(gray, (nw, nh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    top, left = (size - nh) // 2, (size - nw) // 2
    out = np.zeros((size, size), dtype=resized.dtype)
    out[top:top + nh, left:left + nw] = resized
    return out, {"scale": scale, "pad_left": left, "pad_top": top, "orig_h": h, "orig_w": w}


def map_boxes(boxes: np.ndarray, meta: dict) -> np.ndarray:
    """Map (x1, y1, x2, y2) boxes from source pixels into letterboxed pixels."""
    b = np.asarray(boxes, dtype=float).reshape(-1, 4).copy()
    b[:, [0, 2]] = b[:, [0, 2]] * meta["scale"] + meta["pad_left"]
    b[:, [1, 3]] = b[:, [1, 3]] * meta["scale"] + meta["pad_top"]
    return b


class GrayTo3Channels(torch.nn.Module):
    """Clamp to [0, 1] and repeat the single channel 3 times. A module-level class (not a lambda)
    so DataLoader workers can pickle it on Windows, where workers are started with spawn."""

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return t.clamp(0, 1).expand(3, -1, -1).contiguous()


def build_transform(train: bool, cfg: dict | None = None, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """Operates on a float tensor (1, H, W) in [0, 1]; returns (3, H, W) normalised."""
    cfg = cfg or {}
    steps = []
    if train:
        steps += [
            v2.RandomAffine(
                degrees=cfg.get("rotation_deg", 7),
                translate=(cfg.get("translate", 0.05),) * 2,
                scale=(1 - cfg.get("scale", 0.1), 1 + cfg.get("scale", 0.1)),
                interpolation=v2.InterpolationMode.BILINEAR,
                fill=0.0,
            ),
            v2.ColorJitter(brightness=cfg.get("brightness", 0.1), contrast=cfg.get("contrast", 0.1)),
        ]
    steps += [
        GrayTo3Channels(),
        v2.Normalize(mean=mean, std=std),
    ]
    return v2.Compose(steps)


def to_tensor01(gray_uint8: np.ndarray) -> torch.Tensor:
    if gray_uint8.dtype == np.uint16:
        arr = gray_uint8.astype(np.float32) / 65535.0
    else:
        arr = gray_uint8.astype(np.float32) / 255.0
    return torch.from_numpy(arr)[None]
