"""Build a small, patient-level NIH ChestX-ray14 subset for the 3-class demo.

Classes: Cardiomegaly, Effusion, Pneumothorax (the three with NIH bounding boxes among
the planned findings). Images that have NIH bounding boxes are forced into the TEST split
(their patients too) so localization can be evaluated on unseen patients.

The subset is enriched with positive images, so class prevalence is higher than in
the full dataset; precision/PPV on it does not reflect real-world prevalence.

Usage:
    python scripts/prepare_nih_subset.py --nih-dir "D:\\NIH Chest Xray Dataset"
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.splitting import check_no_overlap  # noqa: E402

CLASSES = ["Cardiomegaly", "Effusion", "Pneumothorax"]


def find_one(root: Path, patterns: list[str]) -> Path:
    for pat in patterns:
        hits = sorted(root.rglob(pat))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"None of {patterns} found under {root}")


def find_image_dir(root: Path, sample_name: str) -> Path:
    hits = list(root.rglob(sample_name))
    if not hits:
        raise FileNotFoundError(f"Could not find image {sample_name} under {root}")
    return hits[0].parent


def sample_split(df: pd.DataFrame, n_total: int, pos_fraction: float, rng) -> pd.DataFrame:
    """Keep up to n_total images: positives (any class) first, rarest class prioritised."""
    pos = df[df[CLASSES].any(axis=1)]
    neg = df[~df[CLASSES].any(axis=1)]
    n_pos = min(len(pos), int(round(n_total * pos_fraction)))
    # prioritise rarer classes so each class keeps enough positives
    rarity = pos[CLASSES].to_numpy() @ (1.0 / np.maximum(df[CLASSES].sum().to_numpy(), 1))
    p = rarity / rarity.sum()
    pos_idx = rng.choice(pos.index.to_numpy(), size=n_pos, replace=False, p=p)
    n_neg = min(len(neg), n_total - n_pos)
    neg_idx = rng.choice(neg.index.to_numpy(), size=n_neg, replace=False)
    return df.loc[np.concatenate([pos_idx, neg_idx])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nih-dir", required=True)
    ap.add_argument("--out-dir", default="data/splits/nih_demo")
    ap.add_argument("--n-train", type=int, default=10000)
    ap.add_argument("--n-val", type=int, default=2000)
    ap.add_argument("--n-test", type=int, default=2000)
    ap.add_argument("--pos-fraction", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    root = Path(args.nih_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    entry_csv = find_one(root, ["Data_Entry_2017*.csv"])
    bbox_csv = find_one(root, ["BBox_List_2017*.csv"])
    df = pd.read_csv(entry_csv)
    image_dir = find_image_dir(root, df["Image Index"].iloc[0])
    print(f"Labels: {entry_csv}\nBoxes:  {bbox_csv}\nImages: {image_dir}")

    labels = df["Finding Labels"].str.split("|")
    for c in CLASSES:
        df[c] = labels.apply(lambda ls, c=c: int(c in ls))
    df = df.rename(columns={"Image Index": "image_id", "Patient ID": "patient_id", "Patient Age": "age",
                            "Patient Gender": "sex", "View Position": "view"})
    df["path"] = df["image_id"]
    exists = df["path"].map(lambda p: (image_dir / p).exists())
    print(f"Images found on disk: {exists.sum():,} / {len(df):,}")
    df = df[exists].reset_index(drop=True)

    # --- boxes (NIH coordinates are on the original 1024 x 1024 images) ---
    bb = pd.read_csv(bbox_csv)
    bb = bb.iloc[:, :6]
    bb.columns = ["image_id", "label", "x", "y", "w", "h"]
    bb["label"] = bb["label"].replace({"Infiltrate": "Infiltration"})
    bb = bb[bb["label"].isin(CLASSES) & bb["image_id"].isin(set(df["image_id"]))].copy()
    from PIL import Image
    with Image.open(image_dir / df["path"].iloc[0]) as im:
        img_size = im.size[0]
    s = img_size / 1024.0
    bb["x1"], bb["y1"] = bb["x"] * s, bb["y"] * s
    bb["x2"], bb["y2"] = (bb["x"] + bb["w"]) * s, (bb["y"] + bb["h"]) * s

    # --- patient-level split; patients with boxed images go to test ---
    box_patients = set(df.loc[df["image_id"].isin(set(bb["image_id"])), "patient_id"])
    others = np.array(sorted(set(df["patient_id"]) - box_patients))
    rng.shuffle(others)
    n = len(others)
    train_p = set(others[: int(0.70 * n)])
    val_p = set(others[int(0.70 * n): int(0.85 * n)])
    test_p = set(others[int(0.85 * n):]) | box_patients
    split = {"train": df[df["patient_id"].isin(train_p)], "val": df[df["patient_id"].isin(val_p)],
             "test": df[df["patient_id"].isin(test_p)]}

    boxed = split["test"][split["test"]["image_id"].isin(set(bb["image_id"]))]
    sub = {
        "train": sample_split(split["train"], args.n_train, args.pos_fraction, rng),
        "val": sample_split(split["val"], args.n_val, args.pos_fraction, rng),
        "test": pd.concat([boxed, sample_split(split["test"].drop(boxed.index), args.n_test, args.pos_fraction, rng)]),
    }
    cols = ["image_id", "path", *CLASSES, "patient_id", "age", "sex", "view", "Finding Labels"]
    stats = {"image_dir": str(image_dir), "image_size": img_size, "classes": CLASSES, "seed": args.seed,
             "pos_fraction_target": args.pos_fraction, "splits": {}}
    for name, d in sub.items():
        d = d.sample(frac=1, random_state=args.seed)[cols]
        d.to_csv(out / f"{name}.csv", index=False)
        stats["splits"][name] = {
            "images": int(len(d)), "patients": int(d["patient_id"].nunique()),
            "positives": {c: int(d[c].sum()) for c in CLASSES},
            "prevalence": {c: round(float(d[c].mean()), 4) for c in CLASSES},
            "no_target_finding": int((~d[CLASSES].any(axis=1)).sum()),
            "view_PA": int((d["view"] == "PA").sum()), "sex_F": int((d["sex"] == "F").sum()),
        }
    test_boxes = bb[bb["image_id"].isin(set(sub["test"]["image_id"]))][["image_id", "label", "x1", "y1", "x2", "y2"]]
    test_boxes.to_csv(out / "test_boxes.csv", index=False)
    stats["test_boxes"] = test_boxes["label"].value_counts().to_dict()
    stats["patient_overlap"] = check_no_overlap(**{k: v["patient_id"] for k, v in sub.items()})
    stats["full_dataset_positives"] = {c: int(df[c].sum()) for c in CLASSES}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    assert all(v == 0 for v in stats["patient_overlap"].values()), "Patient leakage between splits!"
    print(f"\nWrote manifests to {out}. Image root: {image_dir}")


if __name__ == "__main__":
    main()
