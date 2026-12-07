"""Multi-label classification metrics with bootstrap confidence intervals.

y_true: (N, C) binary, y_score: (N, C) scores in [0, 1], thresholds: (C,).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score


def _safe(fn, y, s):
    return float(fn(y, s)) if 0 < y.sum() < len(y) else float("nan")


def binary_counts(y: np.ndarray, pred: np.ndarray) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def _ratio(a, b):
    return float(a / b) if b > 0 else float("nan")


def per_class_metrics(y_true, y_score, thresholds, class_names) -> list[dict]:
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    rows = []
    for c, name in enumerate(class_names):
        y, s = y_true[:, c].astype(int), y_score[:, c]
        pred = (s >= thresholds[c]).astype(int)
        k = binary_counts(y, pred)
        prec = _ratio(k["tp"], k["tp"] + k["fp"])
        rec = _ratio(k["tp"], k["tp"] + k["fn"])
        rows.append({
            "class": name,
            "n_pos": int(y.sum()),
            "n_neg": int((1 - y).sum()),
            "prevalence": float(y.mean()),
            "threshold": float(thresholds[c]),
            "auroc": _safe(roc_auc_score, y, s),
            "auprc": _safe(average_precision_score, y, s),
            "precision": prec,
            "recall": rec,
            "specificity": _ratio(k["tn"], k["tn"] + k["fp"]),
            "npv": _ratio(k["tn"], k["tn"] + k["fn"]),
            "f1": _ratio(2 * k["tp"], 2 * k["tp"] + k["fp"] + k["fn"]),
            **k,
        })
    return rows


def summary_metrics(y_true, y_score, thresholds) -> dict:
    y_true, y_score = np.asarray(y_true).astype(int), np.asarray(y_score)
    pred = (y_score >= np.asarray(thresholds)[None, :]).astype(int)
    C = y_true.shape[1]
    aurocs = [_safe(roc_auc_score, y_true[:, c], y_score[:, c]) for c in range(C)]
    auprcs = [_safe(average_precision_score, y_true[:, c], y_score[:, c]) for c in range(C)]
    f1s = []
    for c in range(C):
        k = binary_counts(y_true[:, c], pred[:, c])
        f1s.append(_ratio(2 * k["tp"], 2 * k["tp"] + k["fp"] + k["fn"]))
    k = binary_counts(y_true.ravel(), pred.ravel())
    return {
        "macro_auroc": float(np.nanmean(aurocs)),
        "macro_auprc": float(np.nanmean(auprcs)),
        "macro_f1": float(np.nanmean(f1s)),
        "micro_auroc": _safe(roc_auc_score, y_true.ravel(), y_score.ravel()),
        "micro_auprc": _safe(average_precision_score, y_true.ravel(), y_score.ravel()),
        "micro_f1": _ratio(2 * k["tp"], 2 * k["tp"] + k["fp"] + k["fn"]),
        "n_images": int(y_true.shape[0]),
    }


def bootstrap_ci(y_true, y_score, metric_fn, n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> dict:
    """Percentile bootstrap over images. metric_fn(y_true, y_score) -> float or dict of floats."""
    y_true, y_score = np.asarray(y_true), np.asarray(y_score)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    point = metric_fn(y_true, y_score)
    as_dict = isinstance(point, dict)
    samples: dict[str, list] = {}
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        v = metric_fn(y_true[idx], y_score[idx])
        for key, val in (v.items() if as_dict else [("value", v)]):
            samples.setdefault(key, []).append(val)
    out = {}
    for key, vals in samples.items():
        arr = np.asarray(vals, dtype=float)
        arr = arr[np.isfinite(arr)]
        lo, hi = (np.quantile(arr, [alpha / 2, 1 - alpha / 2]) if len(arr) else (np.nan, np.nan))
        p = point[key] if as_dict else point
        out[key] = {"point": float(p), "ci_low": float(lo), "ci_high": float(hi), "n_valid": int(len(arr))}
    return out


def paired_bootstrap_diff(y_true, score_a, score_b, metric_fn, n_boot: int = 1000, seed: int = 0) -> dict:
    """Bootstrap the difference metric(a) - metric(b) on the same resampled images."""
    y_true, score_a, score_b = map(np.asarray, (y_true, score_a, score_b))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    diffs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs.append(metric_fn(y_true[idx], score_a[idx]) - metric_fn(y_true[idx], score_b[idx]))
    diffs = np.asarray(diffs, dtype=float)
    diffs = diffs[np.isfinite(diffs)]
    return {
        "diff": float(metric_fn(y_true, score_a) - metric_fn(y_true, score_b)),
        "ci_low": float(np.quantile(diffs, 0.025)),
        "ci_high": float(np.quantile(diffs, 0.975)),
        "p_two_sided": float(min(1.0, 2 * min((diffs <= 0).mean(), (diffs >= 0).mean()))),
    }
