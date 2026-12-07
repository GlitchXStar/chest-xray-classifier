"""Heatmap overlays for display."""
from __future__ import annotations

import cv2
import numpy as np


def to_uint8_gray(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 3:
        img = img.mean(axis=-1) if img.shape[-1] in (3, 4) else img[0]
    lo, hi = float(img.min()), float(img.max())
    img = (img - lo) / (hi - lo) if hi > lo else np.zeros_like(img)
    return (img * 255).astype(np.uint8)


def overlay_heatmap(image: np.ndarray, cam: np.ndarray, alpha: float = 0.4, colormap: int = cv2.COLORMAP_JET) -> np.ndarray:
    """Blend a [0, 1] map onto a grayscale image. Returns RGB uint8 at the image's size."""
    gray = to_uint8_gray(image)
    cam = np.clip(np.asarray(cam, dtype=np.float32), 0, 1)
    if cam.shape != gray.shape:
        cam = cv2.resize(cam, (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_LINEAR)
    heat = cv2.cvtColor(cv2.applyColorMap((cam * 255).astype(np.uint8), colormap), cv2.COLOR_BGR2RGB)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    return cv2.addWeighted(base, 1 - alpha, heat, alpha, 0)


def draw_boxes(rgb: np.ndarray, boxes: np.ndarray, color=(0, 255, 0), thickness: int = 2) -> np.ndarray:
    out = rgb.copy()
    for x1, y1, x2, y2 in np.asarray(boxes, dtype=float).reshape(-1, 4):
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
    return out
