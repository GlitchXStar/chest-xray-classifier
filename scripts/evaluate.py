"""Evaluate a trained run: thresholds and temperature on VALIDATION, metrics once on TEST,
plots, calibration, error/subgroup analysis, Grad-CAM vs Grad-CAM++ localization.

    python scripts/evaluate.py --run-dir experiments/nih_demo_convnext_tiny

Writes everything to <run-dir>/eval/ and a Markdown report eval/report.md.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

from src.data.dataset import CXRDataset, read_gray  # noqa: E402
from src.data.transforms import letterbox, map_boxes  # noqa: E402
from src.evaluation.calibration import TemperatureScaler, calibration_report  # noqa: E402
from src.evaluation.metrics import bootstrap_ci, per_class_metrics, summary_metrics  # noqa: E402
from src.evaluation.thresholds import select_thresholds  # noqa: E402
from src.explainability.gradcam import compute_cams  # noqa: E402
from src.explainability.localization import center_prior, localization_scores  # noqa: E402
from src.explainability.overlay import draw_boxes, overlay_heatmap  # noqa: E402
from src.training.checkpoint import load_model_for_inference  # noqa: E402
from src.training.engine import predict  # noqa: E402
from src.utils.device import get_device  # noqa: E402


def image_root(cfg) -> Path:
    if cfg["data"].get("image_root"):
        return Path(cfg["data"]["image_root"])
    return Path(json.loads((ROOT / cfg["data"]["splits_dir"] / "stats.json").read_text())["image_dir"])


def fmt_ci(d):
    return f"{d['point']:.3f} ({d['ci_low']:.3f}–{d['ci_high']:.3f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--max-cam-images", type=int, default=400)
    args = ap.parse_args()
    run = Path(args.run_dir)
    out = run / "eval"
    out.mkdir(parents=True, exist_ok=True)
    device = get_device()
    model, state = load_model_for_inference(run / "checkpoints" / "best.pt", map_location=device)
    model.to(device)
    cfg = state["config"]
    classes = cfg["classes"]
    C = len(classes)
    splits, root, size = ROOT / cfg["data"]["splits_dir"], image_root(cfg), cfg["data"]["image_size"]
    kw = dict(classes=classes, image_size=size, mean=model.mean, std=model.std)
    nw = cfg["data"].get("num_workers", 4)

    def run_split(name):
        ds = CXRDataset(splits / f"{name}.csv", root, train=False, **kw)
        dl = DataLoader(ds, batch_size=64, shuffle=False, num_workers=nw)
        return ds, predict(model, dl, device, amp=True)

    val_ds, val = run_split("val")
    test_ds, test = run_split("test")
    yv, yt = (val["labels"] >= 0.5).astype(int), (test["labels"] >= 0.5).astype(int)

    # ---- choices made on validation only ----
    ts = TemperatureScaler(C).fit(val["logits"], yv)
    pv, pt = ts.transform(val["logits"]), ts.transform(test["logits"])
    thr = select_thresholds(yv, pv, "f1")
    thr_youden = select_thresholds(yv, pv, "youden")
    calib = {"classes": classes, "thresholds": thr.tolist(), "thresholds_youden": thr_youden.tolist(),
             "temperatures": ts.temperatures.tolist(), "image_size": size, "threshold_rule": "max F1 on validation",
             "checkpoint_epoch": state["epoch"], "model": cfg["model"]["name"]}
    (run / "inference.json").write_text(json.dumps(calib, indent=2))

    # ---- test metrics (run once) ----
    rows = per_class_metrics(yt, pt, thr, classes)
    summ = summary_metrics(yt, pt, thr)
    ci = {}
    for c, name in enumerate(classes):
        ci[name] = bootstrap_ci(yt, pt, lambda a, b, c=c: {
            "auroc": roc_auc_score(a[:, c], b[:, c]) if 0 < a[:, c].sum() < len(a) else np.nan,
            **{k: v for k, v in per_class_metrics(a[:, [c]], b[:, [c]], thr[[c]], [name])[0].items()
               if k in ("auprc", "recall", "specificity", "f1", "precision")}}, n_boot=args.n_boot)
    ci["macro"] = bootstrap_ci(yt, pt, lambda a, b: {k: summary_metrics(a, b, thr)[k] for k in
                                                     ("macro_auroc", "macro_auprc", "macro_f1", "micro_auroc")},
                               n_boot=args.n_boot)
    pd.DataFrame(rows).to_csv(out / "test_per_class.csv", index=False)
    cal_raw = calibration_report(yt, test["probs"], classes)
    cal = calibration_report(yt, pt, classes)
    json.dump({"summary": summ, "per_class": rows, "bootstrap_ci": ci,
               "calibration_raw": [{k: v for k, v in r.items() if k != "curve"} for r in cal_raw],
               "calibration_temperature_scaled": [{k: v for k, v in r.items() if k != "curve"} for r in cal],
               "val_summary": summary_metrics(yv, pv, thr)}, open(out / "test_metrics.json", "w"), indent=2)

    # ---- plots ----
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    for c, name in enumerate(classes):
        fpr, tpr, _ = roc_curve(yt[:, c], pt[:, c])
        ax[0].plot(fpr, tpr, label=f"{name} (AUROC {rows[c]['auroc']:.3f})")
        pr, rc, _ = precision_recall_curve(yt[:, c], pt[:, c])
        ax[1].plot(rc, pr, label=f"{name} (AUPRC {rows[c]['auprc']:.3f}, prev {rows[c]['prevalence']:.2f})")
    ax[0].plot([0, 1], [0, 1], "k--", lw=0.8)
    ax[0].set(xlabel="False positive rate", ylabel="Sensitivity", title="ROC (test)")
    ax[1].set(xlabel="Recall", ylabel="Precision", title="Precision–recall (test)")
    for a in ax:
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "roc_pr.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, C, figsize=(4 * C, 4))
    for c, name in enumerate(classes):
        for r, lab in ((cal_raw[c], "raw"), (cal[c], "temperature-scaled")):
            cv = r["curve"]
            ax[c].plot(cv["mean_predicted"], cv["fraction_positive"], "o-", label=f"{lab} (ECE {r['ece']:.3f})")
        ax[c].plot([0, 1], [0, 1], "k--", lw=0.8)
        ax[c].set(title=name, xlabel="Mean predicted score", ylabel="Observed fraction positive")
        ax[c].legend(fontsize=8)
    fig.suptitle("Reliability diagrams (test)")
    fig.tight_layout()
    fig.savefig(out / "calibration.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(1, C, figsize=(3.6 * C, 3.4))
    for c, r in enumerate(rows):
        m = np.array([[r["tn"], r["fp"]], [r["fn"], r["tp"]]])
        ax[c].imshow(m, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax[c].text(j, i, m[i, j], ha="center", va="center", fontsize=12)
        ax[c].set(title=f"{r['class']} (t={r['threshold']:.2f})", xticks=[0, 1], yticks=[0, 1],
                  xticklabels=["pred −", "pred +"], yticklabels=["true −", "true +"])
    fig.tight_layout()
    fig.savefig(out / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    hist = pd.read_csv(run / "history.csv")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(hist["epoch"], hist["train_loss"], "o-", label="train")
    ax[0].plot(hist["epoch"], hist["val_loss"], "o-", label="validation")
    ax[0].set(title="Loss", xlabel="Epoch")
    for name in classes:
        if f"val_auroc/{name}" in hist:
            ax[1].plot(hist["epoch"], hist[f"val_auroc/{name}"], "o-", label=name)
    ax[1].plot(hist["epoch"], hist["val_macro_auroc"], "k--", label="macro")
    ax[1].set(title="Validation AUROC", xlabel="Epoch")
    for a in ax:
        a.legend()
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "training_curves.png", dpi=150)
    plt.close(fig)

    # ---- error analysis and subgroups ----
    df = test_ds.df.copy()
    for c, name in enumerate(classes):
        df[f"score_{name}"] = pt[:, c]
    err = []
    for c, name in enumerate(classes):
        fp = df[(yt[:, c] == 0) & (pt[:, c] >= thr[c])].nlargest(15, f"score_{name}")
        fn = df[(yt[:, c] == 1) & (pt[:, c] < thr[c])].nsmallest(15, f"score_{name}")
        for kind, d in (("false_positive", fp), ("false_negative", fn)):
            for _, r in d.iterrows():
                err.append({"class": name, "type": kind, "image_id": r["image_id"], "score": r[f"score_{name}"],
                            "nih_labels": r.get("Finding Labels", "")})
    pd.DataFrame(err).to_csv(out / "error_cases.csv", index=False)
    try:
        sub = []
        groups = {"sex": df["sex"].astype(str)} if "sex" in df else {}
        if "age" in df:
            # NIH ages can be numbers or strings like "058Y"; keep the digits
            age = pd.to_numeric(df["age"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
            groups["age"] = pd.cut(age, [0, 40, 60, 200], labels=["<40", "40-59", "60+"], right=False)
        if "view" in df:
            groups["view"] = df["view"].astype(str)
        for gname, g in groups.items():
            for level in g.dropna().unique():
                m = (g == level).to_numpy()
                for c, name in enumerate(classes):
                    npos = int(yt[m, c].sum())
                    auc = roc_auc_score(yt[m, c], pt[m, c]) if 0 < npos < m.sum() else np.nan
                    sub.append({"group": gname, "level": str(level), "class": name, "n": int(m.sum()), "n_pos": npos,
                                "auroc": auc, "reliable": npos >= 30})
        pd.DataFrame(sub).to_csv(out / "subgroups.csv", index=False)
    except Exception as e:  # subgroup analysis is optional; never lose the main results
        print(f"WARNING: subgroup analysis skipped: {e}")

    # ---- localization: Grad-CAM vs Grad-CAM++ against NIH boxes ----
    loc_summary = None
    try:
        loc_rows, examples = [], []
        boxes_path = splits / "test_boxes.csv"
        if boxes_path.exists():
            boxes = pd.read_csv(boxes_path)
            boxes = boxes[boxes["label"].isin(classes)]
            id_to_row = {iid: i for i, iid in enumerate(test_ds.df["image_id"])}
            for (iid, label), g in list(boxes.groupby(["image_id", "label"]))[: args.max_cam_images]:
                i = id_to_row[iid]
                c = classes.index(label)
                raw = read_gray(root / test_ds.df.loc[i, "path"])
                img, meta = letterbox(raw, size)
                b = map_boxes(g[["x1", "y1", "x2", "y2"]].to_numpy(), meta)
                x = test_ds[i][0][None].to(device)
                cams, _ = compute_cams(model, x, class_indices=[c])
                row = {"image_id": iid, "class": label, "score": float(pt[i, c]), "predicted_positive": bool(pt[i, c] >= thr[c])}
                for meth in ("gradcam", "gradcampp"):
                    cam = cams[meth][0, 0].cpu().numpy()
                    for k, v in localization_scores(cam, b).items():
                        row[f"{meth}_{k}"] = v
                    if len(examples) < 6 * 2 and meth == "gradcam":
                        examples.append((img, cams["gradcam"][0, 0].cpu().numpy(), cams["gradcampp"][0, 0].cpu().numpy(), b, label, pt[i, c]))
                for k, v in localization_scores(center_prior(img.shape), b).items():
                    row[f"center_prior_{k}"] = v
                loc_rows.append(row)
            loc = pd.DataFrame(loc_rows)
            loc.to_csv(out / "localization_per_image.csv", index=False)
            metrics = ["pointing_hit", "energy_inside", "iou_top"]
            loc_summary = loc.groupby("class")[[f"{m}_{k}" for m in ("gradcam", "gradcampp", "center_prior") for k in metrics]
                                               + ["gradcam_box_area_fraction"]].mean()
            loc_summary["n_images"] = loc.groupby("class").size()
            loc_summary.to_csv(out / "localization_summary.csv")
            n = min(len(examples), 6)
            if n:
                fig, ax = plt.subplots(n, 3, figsize=(9, 3 * n))
                ax = np.atleast_2d(ax)
                for r, (img, g1, g2, b, label, sc) in enumerate(examples[:n]):
                    ax[r, 0].imshow(draw_boxes(np.stack([img] * 3, -1), b))
                    ax[r, 0].set_title(f"{label} (score {sc:.2f})", fontsize=9)
                    ax[r, 1].imshow(draw_boxes(overlay_heatmap(img, g1), b))
                    ax[r, 1].set_title("Grad-CAM", fontsize=9)
                    ax[r, 2].imshow(draw_boxes(overlay_heatmap(img, g2), b))
                    ax[r, 2].set_title("Grad-CAM++", fontsize=9)
                    for a in ax[r]:
                        a.axis("off")
                fig.tight_layout()
                fig.savefig(out / "gradcam_examples.png", dpi=130)
                plt.close(fig)
        else:
            loc_summary = None
    except Exception as e:  # localization is reported separately; keep the main results
        print(f"WARNING: localization analysis skipped: {e}")
        loc_summary = None

    # ---- report ----
    stats = json.loads((splits / "stats.json").read_text()) if (splits / "stats.json").exists() else {}
    L = [f"# Evaluation report: {cfg['model']['name']} ({cfg['model'].get('weights', '')})", "",
         "Research prototype. Scores are model outputs calibrated on validation data, not clinically validated probabilities of disease.", "",
         "## Setup", "",
         f"- Classes: {', '.join(classes)}; image size {size}px; best epoch {state['epoch']} by {state.get('metric')}",
         f"- Thresholds (max F1) and per-class temperatures chosen on validation only: "
         + ", ".join(f"{n} t={t:.3f}, T={T:.2f}" for n, t, T in zip(classes, thr, ts.temperatures)),
         f"- Test images: {summ['n_images']} (patient-disjoint from train/val)."]
    if stats:
        L.append(f"- Subset sizes: " + ", ".join(f"{k} {v['images']} images / {v['patients']} patients" for k, v in stats["splits"].items()))
        L.append("- The subset is enriched with positive cases, so prevalence (and therefore precision/AUPRC) is higher than in routine practice.")
    L += ["", "## Test results (95% bootstrap CI)", "",
          "| Class | n+ | Prev. | AUROC | AUPRC | Sensitivity | Specificity | Precision | F1 |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        cc = ci[r["class"]]
        L.append(f"| {r['class']} | {r['n_pos']} | {r['prevalence']:.2f} | {fmt_ci(cc['auroc'])} | {fmt_ci(cc['auprc'])} | "
                 f"{fmt_ci(cc['recall'])} | {r['specificity']:.3f} | {r['precision']:.3f} | {fmt_ci(cc['f1'])} |")
    m = ci["macro"]
    L += ["", f"Macro AUROC {fmt_ci(m['macro_auroc'])}; macro AUPRC {fmt_ci(m['macro_auprc'])}; "
              f"macro F1 {fmt_ci(m['macro_f1'])}; micro AUROC {fmt_ci(m['micro_auroc'])}.", "",
          "## Calibration (test, ECE / Brier)", "", "| Class | Raw ECE | Scaled ECE | Raw Brier | Scaled Brier |", "|---|---|---|---|---|"]
    for a, b in zip(cal_raw, cal):
        L.append(f"| {a['class']} | {a['ece']:.3f} | {b['ece']:.3f} | {a['brier']:.3f} | {b['brier']:.3f} |")
    if loc_summary is not None:
        L += ["", "## Localization against NIH bounding boxes (test)", "",
              "| Class | n | Pointing game: Grad-CAM / Grad-CAM++ / centre prior | Energy in box: Grad-CAM / ++ / prior | Box area share |",
              "|---|---|---|---|---|"]
        for cls, r in loc_summary.iterrows():
            L.append(f"| {cls} | {int(r['n_images'])} | {r['gradcam_pointing_hit']:.2f} / {r['gradcampp_pointing_hit']:.2f} / {r['center_prior_pointing_hit']:.2f} | "
                     f"{r['gradcam_energy_inside']:.2f} / {r['gradcampp_energy_inside']:.2f} / {r['center_prior_energy_inside']:.2f} | {r['gradcam_box_area_fraction']:.2f} |")
        L += ["", "Energy in box should be compared with the box's share of the image (what a uniform map would score). "
                  "CAMs come from a 7×7 feature grid at 224 px, so they are coarse; overlap with a box does not show that the model reasoned correctly."]
    L += ["", "## Files", "", "roc_pr.png, calibration.png, confusion_matrices.png, training_curves.png, gradcam_examples.png, "
          "test_per_class.csv, test_metrics.json, error_cases.csv, subgroups.csv, localization_*.csv"]
    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
