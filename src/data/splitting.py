"""Train/validation splitting and leakage checks."""
from __future__ import annotations

import numpy as np
import pandas as pd


def multilabel_stratified_split(labels: np.ndarray, val_fraction: float, seed: int = 42,
                                groups: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Greedy iterative stratification (Sechidis et al. 2011), optionally over groups.

    labels: (N, C) binary. groups: optional (N,) ids kept together (e.g. patient ids).
    Returns (train_idx, val_idx) as sorted index arrays.
    """
    labels = np.asarray(labels).astype(int)
    rng = np.random.default_rng(seed)
    if groups is None:
        groups = np.arange(len(labels))
    uniq, inv = np.unique(groups, return_inverse=True)
    g_labels = np.zeros((len(uniq), labels.shape[1]), dtype=int)
    np.add.at(g_labels, inv, labels)
    g_size = np.bincount(inv)

    fractions = np.array([1 - val_fraction, val_fraction])
    desired_label = fractions[:, None] * g_labels.sum(axis=0)[None, :]
    desired_size = fractions * g_size.sum()
    assign = -np.ones(len(uniq), dtype=int)
    order = rng.permutation(len(uniq))

    remaining = g_labels.copy()
    while (assign == -1).any():
        free = assign == -1
        label_left = remaining[free].sum(axis=0)
        if label_left.sum() == 0:
            # Groups with no positive labels: fill by size
            for g in order:
                if assign[g] == -1:
                    k = int(np.argmax(desired_size))
                    assign[g] = k
                    desired_size[k] -= g_size[g]
            break
        cands = np.where(label_left > 0, label_left, np.inf)
        lab = int(np.argmin(cands))  # rarest remaining label
        for g in order:
            if assign[g] != -1 or g_labels[g, lab] == 0:
                continue
            need = desired_label[:, lab]
            best = np.flatnonzero(need == need.max())
            if len(best) > 1:
                best = best[desired_size[best] == desired_size[best].max()]
            k = int(rng.choice(best))
            assign[g] = k
            desired_label[k] -= g_labels[g]
            desired_size[k] -= g_size[g]
            remaining[g] = 0
    val_groups = np.flatnonzero(assign == 1)
    val_mask = np.isin(inv, val_groups)
    return np.flatnonzero(~val_mask), np.flatnonzero(val_mask)


def check_no_overlap(**splits: pd.Series) -> dict:
    """Report pairwise overlaps of ids between named splits. All values should be 0."""
    names = list(splits)
    sets = {k: set(v) for k, v in splits.items()}
    return {f"{a}&{b}": len(sets[a] & sets[b]) for i, a in enumerate(names) for b in names[i + 1:]}
