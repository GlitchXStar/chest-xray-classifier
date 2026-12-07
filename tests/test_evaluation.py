import numpy as np
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from src.evaluation.calibration import (TemperatureScaler, brier_score, expected_calibration_error,
                                        reliability_curve)
from src.evaluation.metrics import bootstrap_ci, paired_bootstrap_diff, per_class_metrics, summary_metrics
from src.evaluation.thresholds import select_thresholds


def _data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    y = (rng.random((n, 3)) < [0.1, 0.04, 0.04]).astype(int)
    s = np.clip(0.3 * y + rng.random((n, 3)) * 0.7, 0, 1)
    return y, s


def test_metrics_match_sklearn():
    y, s = _data()
    thr = np.array([0.5, 0.6, 0.4])
    rows = per_class_metrics(y, s, thr, ["a", "b", "c"])
    for c, r in enumerate(rows):
        assert np.isclose(r["auroc"], roc_auc_score(y[:, c], s[:, c]))
        assert np.isclose(r["auprc"], average_precision_score(y[:, c], s[:, c]))
        assert np.isclose(r["f1"], f1_score(y[:, c], s[:, c] >= thr[c]))
        assert r["tp"] + r["fp"] + r["fn"] + r["tn"] == len(y)
    sm = summary_metrics(y, s, thr)
    assert np.isclose(sm["macro_auroc"], np.mean([r["auroc"] for r in rows]))
    assert np.isclose(sm["micro_auroc"], roc_auc_score(y.ravel(), s.ravel()))


def test_bootstrap_contains_point():
    y, s = _data()
    ci = bootstrap_ci(y, s, lambda a, b: roc_auc_score(a[:, 0], b[:, 0]), n_boot=200)
    v = ci["value"]
    assert v["ci_low"] <= v["point"] <= v["ci_high"]
    d = paired_bootstrap_diff(y, s, s, lambda a, b: roc_auc_score(a[:, 0], b[:, 0]), n_boot=100)
    assert d["diff"] == 0


def test_thresholds_are_valid():
    y, s = _data()
    for rule in ("f1", "youden", "sens90"):
        t = select_thresholds(y, s, rule)
        assert t.shape == (3,) and np.all((t >= 0) & (t <= 1))
    t90 = select_thresholds(y, s, "sens90")
    for c in range(3):
        assert (s[y[:, c] == 1, c] >= t90[c]).mean() >= 0.9


def test_temperature_scaling_improves_calibration():
    rng = np.random.default_rng(1)
    true_logit = rng.normal(-2, 1.5, size=(4000, 3))
    y = (rng.random(true_logit.shape) < 1 / (1 + np.exp(-true_logit))).astype(int)
    overconfident = true_logit * 3
    p_raw = 1 / (1 + np.exp(-overconfident))
    ts = TemperatureScaler(3).fit(overconfident, y)
    p_cal = ts.transform(overconfident)
    assert np.all(np.abs(ts.temperatures - 3) < 0.6)
    for c in range(3):
        assert expected_calibration_error(y[:, c], p_cal[:, c]) < expected_calibration_error(y[:, c], p_raw[:, c])
        assert brier_score(y[:, c], p_cal[:, c]) <= brier_score(y[:, c], p_raw[:, c]) + 1e-9
    curve = reliability_curve(y[:, 0], p_cal[:, 0])
    assert sum(curve["count"]) == 4000
