"""Per-class decision thresholds, chosen on VALIDATION data only."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import precision_recall_curve, roc_curve


def threshold_max_f1(y: np.ndarray, s: np.ndarray) -> float:
    prec, rec, thr = precision_recall_curve(y, s)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[int(np.nanargmax(f1))])


def threshold_youden(y: np.ndarray, s: np.ndarray) -> float:
    fpr, tpr, thr = roc_curve(y, s)
    j = tpr - fpr
    t = thr[int(np.argmax(j))]
    return float(min(t, 1.0))


def threshold_for_sensitivity(y: np.ndarray, s: np.ndarray, target: float = 0.9) -> float:
    """Highest threshold that still reaches the target sensitivity."""
    fpr, tpr, thr = roc_curve(y, s)
    ok = np.where(tpr >= target)[0]
    return float(min(thr[ok[0]], 1.0)) if len(ok) else float(s.min())


RULES = {"f1": threshold_max_f1, "youden": threshold_youden, "sens90": threshold_for_sensitivity}


def select_thresholds(y_true, y_score, rule: str = "f1") -> np.ndarray:
    y_true, y_score = np.asarray(y_true).astype(int), np.asarray(y_score)
    fn = RULES[rule]
    out = []
    for c in range(y_true.shape[1]):
        y, s = y_true[:, c], y_score[:, c]
        out.append(fn(y, s) if 0 < y.sum() < len(y) else 0.5)
    return np.asarray(out, dtype=float)
