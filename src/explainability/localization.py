"""Compare saliency maps with radiologist bounding boxes.

Boxes are (x1, y1, x2, y2) in pixel coordinates of the map. All metrics are computed on
images that are positive for the class and have at least one box.

Limitations: CAMs come from a coarse feature grid (e.g. 16x16 at 512 px), boxes are
rectangles that over-cover irregular findings, and overlap does not show that the model
used the right evidence for the right reason.
"""
from __future__ import annotations

import numpy as np


def boxes_to_mask(boxes: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    h, w = shape
    mask = np.zeros((h, w), dtype=bool)
    for x1, y1, x2, y2 in np.asarray(boxes, dtype=float).reshape(-1, 4):
        c1, r1 = max(int(np.floor(x1)), 0), max(int(np.floor(y1)), 0)
        c2, r2 = min(int(np.ceil(x2)), w), min(int(np.ceil(y2)), h)
        if c2 > c1 and r2 > r1:
            mask[r1:r2, c1:c2] = True
    return mask


def pointing_game_hit(cam: np.ndarray, boxes: np.ndarray, tolerance: int = 15) -> bool:
    """Hit if the map's maximum lies inside any box grown by `tolerance` pixels (Zhang et al. 2018)."""
    cam = np.asarray(cam)
    if not np.isfinite(cam).all() or cam.max() <= 0:
        return False
    r, c = np.unravel_index(np.argmax(cam), cam.shape)
    for x1, y1, x2, y2 in np.asarray(boxes, dtype=float).reshape(-1, 4):
        if x1 - tolerance <= c <= x2 + tolerance and y1 - tolerance <= r <= y2 + tolerance:
            return True
    return False


def energy_inside(cam: np.ndarray, boxes: np.ndarray) -> float:
    """Energy-based pointing game: share of total map mass inside the box union (Wang et al. 2020)."""
    cam = np.clip(np.asarray(cam, dtype=np.float64), 0, None)
    total = cam.sum()
    if total <= 0:
        return 0.0
    return float(cam[boxes_to_mask(boxes, cam.shape)].sum() / total)


def iou_at_top_fraction(cam: np.ndarray, boxes: np.ndarray, top_fraction: float = 0.2) -> float:
    """IoU between the box union and the top `top_fraction` of map pixels."""
    cam = np.asarray(cam, dtype=np.float64)
    gt = boxes_to_mask(boxes, cam.shape)
    if cam.max() <= 0:
        return 0.0
    thr = np.quantile(cam, 1 - top_fraction)
    pred = cam >= thr
    union = np.logical_or(pred, gt).sum()
    return float(np.logical_and(pred, gt).sum() / union) if union else 0.0


def center_prior(shape: tuple[int, int], sigma_frac: float = 0.25) -> np.ndarray:
    """Chance baseline: an image-centred Gaussian."""
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w]
    g = np.exp(-(((xx - (w - 1) / 2) / (sigma_frac * w)) ** 2 + ((yy - (h - 1) / 2) / (sigma_frac * h)) ** 2) / 2)
    return g / g.max()


def localization_scores(cam: np.ndarray, boxes: np.ndarray, tolerance: int = 15, top_fraction: float = 0.2) -> dict:
    return {
        "pointing_hit": float(pointing_game_hit(cam, boxes, tolerance)),
        "energy_inside": energy_inside(cam, boxes),
        "iou_top": iou_at_top_fraction(cam, boxes, top_fraction),
        "box_area_fraction": float(boxes_to_mask(boxes, np.asarray(cam).shape).mean()),
    }
