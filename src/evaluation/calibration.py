"""Calibration analysis: reliability curves, ECE, Brier score, per-class temperature scaling.

A calibrated model score is still not a clinically validated probability of disease: it is
calibrated only to this dataset's label distribution and labelling process.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def reliability_curve(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> dict:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=True), 0, n_bins - 1)
    conf, acc, count = [], [], []
    for b in range(n_bins):
        m = idx == b
        count.append(int(m.sum()))
        conf.append(float(p[m].mean()) if m.any() else float("nan"))
        acc.append(float(y[m].mean()) if m.any() else float("nan"))
    return {"bin_edges": edges.tolist(), "mean_predicted": conf, "fraction_positive": acc, "count": count}


def expected_calibration_error(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> float:
    curve = reliability_curve(y, p, n_bins)
    n = len(y)
    ece = 0.0
    for c, a, k in zip(curve["mean_predicted"], curve["fraction_positive"], curve["count"]):
        if k:
            ece += k / n * abs(a - c)
    return float(ece)


def brier_score(y: np.ndarray, p: np.ndarray) -> float:
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    return float(np.mean((p - y) ** 2))


class TemperatureScaler(nn.Module):
    """One temperature per class, fitted on validation logits by minimising BCE."""

    def __init__(self, num_classes: int):
        super().__init__()
        self.log_t = nn.Parameter(torch.zeros(num_classes))

    @property
    def temperatures(self) -> np.ndarray:
        return self.log_t.exp().detach().cpu().numpy()

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.log_t.exp()

    def fit(self, logits: np.ndarray, labels: np.ndarray, max_iter: int = 200) -> "TemperatureScaler":
        z = torch.as_tensor(logits, dtype=torch.float32)
        y = torch.as_tensor(labels, dtype=torch.float32)
        opt = torch.optim.LBFGS([self.log_t], lr=0.1, max_iter=max_iter)
        loss_fn = nn.BCEWithLogitsLoss()

        def closure():
            opt.zero_grad()
            loss = loss_fn(self(z), y)
            loss.backward()
            return loss

        opt.step(closure)
        return self

    def transform(self, logits: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            return torch.sigmoid(self(torch.as_tensor(logits, dtype=torch.float32))).numpy()


def calibration_report(y_true, probs, class_names, n_bins: int = 10) -> list[dict]:
    y_true, probs = np.asarray(y_true), np.asarray(probs)
    return [
        {
            "class": name,
            "ece": expected_calibration_error(y_true[:, c], probs[:, c], n_bins),
            "brier": brier_score(y_true[:, c], probs[:, c]),
            "curve": reliability_curve(y_true[:, c], probs[:, c], n_bins),
        }
        for c, name in enumerate(class_names)
    ]
