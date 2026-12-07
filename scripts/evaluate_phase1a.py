"""
Phase 1A Evaluation Pipeline: Explainable Multi-Label Chest X-Ray Disease Detection
Medical Model Evaluation on NIH ChestX-ray14 Locked Test Split.

Safety Principles:
- Strictly Multi-Label Evaluation (independent sigmoids, NEVER argmax).
- Zero threshold tuning or data snooping on the test set.
- Per-class metrics reporting (Sensitivity, Specificity, PPV, NPV, F1, AUROC, AUPRC).
- Patient-level split validation with disjoint patient verification.
- Research prototype disclaimer: NOT for clinical diagnostic use.
"""

import os
import sys
import json
import time
import hashlib
import argparse
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    confusion_matrix
)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import tensorflow as tf

# Workspace imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.losses import AsymmetricLoss
from src.config import CLASSES, THRESHOLDS, CHEXNET_AUCS, IMG_SIZE


DEFAULT_CSV_PATH = r"D:\NIH Chest Xray Dataset\Data_Entry_2017.csv"
DEFAULT_IMG_DIR  = r"D:\NIH Chest Xray Dataset\images-224\images-224"
DEFAULT_REF_WEIGHTS = r"outputs\weights\best_model_phaseC.keras"
DEFAULT_OUR_WEIGHTS = r"outputs\weights\best_p2.keras"
DEFAULT_OUT_DIR  = r"outputs\evaluation\phase1a"


def compute_sha256(filepath: str) -> str:
    """Computes SHA-256 hash of a file for audit reproducibility."""
    sha = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            sha.update(chunk)
    return sha.hexdigest()


class DatasetSplitAuditor:
    """Performs strict patient-level split verification and dataset auditing."""

    def __init__(self, csv_path: str, img_dir: str, seed: int = 42):
        self.csv_path = csv_path
        self.img_dir = img_dir
        self.seed = seed

    def audit_and_split(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        print("[AUDIT] Loading metadata CSV:", self.csv_path)
        df = pd.read_csv(self.csv_path)
        total_rows = len(df)

        patient_ids = df['Patient ID'].unique()
        total_patients = len(patient_ids)

        # Reproduce historical patient-level split
        train_ids, temp_ids = train_test_split(patient_ids, test_size=0.30, random_state=self.seed)
        val_ids, test_ids   = train_test_split(temp_ids, test_size=0.50, random_state=self.seed)

        train_df = df[df['Patient ID'].isin(train_ids)].reset_index(drop=True)
        val_df   = df[df['Patient ID'].isin(val_ids)].reset_index(drop=True)
        test_df  = df[df['Patient ID'].isin(test_ids)].reset_index(drop=True)

        # Disjoint checks
        train_val_overlap = len(set(train_ids).intersection(set(val_ids)))
        train_test_overlap = len(set(train_ids).intersection(set(test_ids)))
        val_test_overlap = len(set(val_ids).intersection(set(test_ids)))

        if train_val_overlap > 0 or train_test_overlap > 0 or val_test_overlap > 0:
            raise RuntimeError(
                f"FATAL: Patient leakage detected! Train/Val: {train_val_overlap}, "
                f"Train/Test: {train_test_overlap}, Val/Test: {val_test_overlap}"
            )

        # Create multi-label ground truth binary columns
        for cls in CLASSES:
            test_df[cls] = test_df['Finding Labels'].apply(lambda x: 1 if cls in x else 0)

        test_df['image_path'] = test_df['Image Index'].apply(lambda x: os.path.join(self.img_dir, x))
        missing_images = int((~test_df['image_path'].apply(os.path.exists)).sum())

        audit_data = {
            "csv_path": self.csv_path,
            "total_images": int(total_rows),
            "total_patients": int(total_patients),
            "split_seed": self.seed,
            "train_patients": int(len(train_ids)),
            "train_images": int(len(train_df)),
            "val_patients": int(len(val_ids)),
            "val_images": int(len(val_df)),
            "test_patients": int(len(test_ids)),
            "test_images": int(len(test_df)),
            "patient_overlap_train_val": train_val_overlap,
            "patient_overlap_train_test": train_test_overlap,
            "patient_overlap_val_test": val_test_overlap,
            "missing_test_image_files": missing_images,
            "patient_disjoint_verified": True
        }

        # Demographic summary on test set
        if 'Patient Gender' in test_df.columns:
            audit_data['gender_distribution'] = test_df['Patient Gender'].value_counts().to_dict()
        if 'View Position' in test_df.columns:
            audit_data['view_position_distribution'] = test_df['View Position'].value_counts().to_dict()
        if 'Patient Age' in test_df.columns:
            age_numeric = pd.to_numeric(
                test_df['Patient Age'].astype(str).str.extract(r'(\d+)', expand=False),
                errors='coerce'
            )
            audit_data['age_mean'] = float(age_numeric.mean())
            audit_data['age_std'] = float(age_numeric.std())
            audit_data['age_median'] = float(age_numeric.median())

        print(f"[AUDIT] Verified Patient Split: Train={len(train_ids)}, Val={len(val_ids)}, Test={len(test_ids)}")
        print(f"[AUDIT] Image Counts: Train={len(train_df)}, Val={len(val_df)}, Test={len(test_df)}")
        print(f"[AUDIT] Missing test images: {missing_images}")
        return train_df, val_df, test_df, audit_data


class ModelValidator:
    """Loads and verifies the primary evaluation checkpoint."""

    @staticmethod
    def load_and_verify(weights_path: str) -> Tuple[tf.keras.Model, Dict[str, Any]]:
        print("[MODEL] Loading model from:", weights_path)
        if not os.path.exists(weights_path):
            raise FileNotFoundError(f"Checkpoint not found at: {weights_path}")

        sha256 = compute_sha256(weights_path)
        file_size_mb = os.path.getsize(weights_path) / (1024 * 1024)

        model = tf.keras.models.load_model(
            weights_path,
            custom_objects={'AsymmetricLoss': AsymmetricLoss},
            compile=False
        )

        model_meta = {
            "weights_path": os.path.abspath(weights_path),
            "sha256": sha256,
            "file_size_mb": round(file_size_mb, 2),
            "model_name": model.name,
            "input_shape": list(model.input_shape),
            "output_shape": list(model.output_shape),
            "total_layers": len(model.layers),
            "num_classes": model.output_shape[-1]
        }

        if model.output_shape[-1] != len(CLASSES):
            raise ValueError(f"Output shape {model.output_shape} does not match {len(CLASSES)} classes!")

        print(f"[MODEL] Model '{model.name}' loaded. Input: {model.input_shape}, Output: {model.output_shape}")
        return model, model_meta


def parse_and_preprocess_image(path: tf.Tensor) -> tf.Tensor:
    """Preprocesses a single image matching exact training pipeline."""
    img = tf.io.read_file(path)
    img = tf.image.decode_png(img, channels=3)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    img = tf.cast(img, tf.float32)
    img = tf.keras.applications.densenet.preprocess_input(img)
    return img


def run_test_inference(
    model: tf.keras.Model,
    test_df: pd.DataFrame,
    batch_size: int = 64,
    max_samples: int = None,
    cache_path: str = None
) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    """Runs batch inference over test set images or loads cached predictions."""
    eval_df = test_df.iloc[:max_samples].copy().reset_index(drop=True) if max_samples else test_df.copy().reset_index(drop=True)

    # Check cache
    if cache_path and os.path.exists(cache_path):
        cached_df = pd.read_csv(cache_path)
        if len(cached_df) == len(eval_df):
            print(f"[INFERENCE] Found valid cached predictions ({len(cached_df)} samples) at: {cache_path}")
            pred_cols = [f"prob_{c}" for c in CLASSES]
            true_cols = [f"gt_{c}" for c in CLASSES]
            y_pred = cached_df[pred_cols].values.astype(np.float32)
            y_true = cached_df[true_cols].values.astype(np.float32)
            return y_true, y_pred, eval_df

    paths = eval_df['image_path'].values
    y_true = eval_df[CLASSES].values.astype(np.float32)

    ds = tf.data.Dataset.from_tensor_slices(paths)
    ds = ds.map(parse_and_preprocess_image, num_parallel_calls=tf.data.AUTOTUNE)
    ds = ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)

    print(f"[INFERENCE] Starting inference on {len(eval_df)} test samples (Batch size: {batch_size})...")
    t0 = time.time()
    preds = model.predict(ds, verbose=1)
    elapsed = time.time() - t0
    fps = len(eval_df) / max(elapsed, 1e-5)
    print(f"[INFERENCE] Completed in {elapsed:.1f}s ({fps:.1f} images/sec).")

    return y_true, preds, eval_df


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: List[str],
    thresholds: Dict[str, float]
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Calculates all medical classification metrics independently per disease."""
    per_class_list = []
    confusion_list = []

    macro_aucs, macro_auprcs = [], []
    macro_recalls, macro_specificities, macro_precisions, macro_f1s, macro_npvs = [], [], [], [], []

    total_samples = len(y_true)

    # Micro accumulators
    all_tp = 0
    all_tn = 0
    all_fp = 0
    all_fn = 0

    for i, cls in enumerate(classes):
        yt = y_true[:, i]
        yp = y_pred[:, i]
        thr = thresholds.get(cls, 0.5)

        n_pos = int(np.sum(yt))
        n_neg = int(total_samples - n_pos)
        prevalence = n_pos / max(total_samples, 1)

        if n_pos > 0 and n_neg > 0:
            auc = float(roc_auc_score(yt, yp))
            auprc = float(average_precision_score(yt, yp))
        else:
            auc = float('nan')
            auprc = float('nan')

        y_bin = (yp >= thr).astype(int)

        tn, fp, fn, tp = confusion_matrix(yt, y_bin, labels=[0, 1]).ravel()
        all_tp += tp
        all_tn += tn
        all_fp += fp
        all_fn += fn

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        precision   = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        npv         = tn / (tn + fn) if (tn + fn) > 0 else 0.0
        f1          = 2 * precision * sensitivity / (precision + sensitivity) if (precision + sensitivity) > 0 else 0.0

        per_class_list.append({
            "Disease": cls,
            "Support_Pos": n_pos,
            "Support_Neg": n_neg,
            "Prevalence": prevalence,
            "Threshold": thr,
            "AUROC": auc,
            "CheXNet_AUC": CHEXNET_AUCS.get(cls, float('nan')),
            "AUC_Gap": auc - CHEXNET_AUCS.get(cls, float('nan')),
            "AUPRC": auprc,
            "Sensitivity": sensitivity,
            "Specificity": specificity,
            "Precision": precision,
            "NPV": npv,
            "F1": f1
        })

        confusion_list.append({
            "Disease": cls,
            "Threshold": thr,
            "TP": int(tp),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn)
        })

        if not np.isnan(auc):
            macro_aucs.append(auc)
        if not np.isnan(auprc):
            macro_auprcs.append(auprc)
        macro_recalls.append(sensitivity)
        macro_specificities.append(specificity)
        macro_precisions.append(precision)
        macro_f1s.append(f1)
        macro_npvs.append(npv)

    per_class_df = pd.DataFrame(per_class_list)
    confusion_df = pd.DataFrame(confusion_list)

    # Micro metrics
    micro_sens = all_tp / (all_tp + all_fn) if (all_tp + all_fn) > 0 else 0.0
    micro_spec = all_tn / (all_tn + all_fp) if (all_tn + all_fp) > 0 else 0.0
    micro_prec = all_tp / (all_tp + all_fp) if (all_tp + all_fp) > 0 else 0.0
    micro_f1   = 2 * micro_prec * micro_sens / (micro_prec + micro_sens) if (micro_prec + micro_sens) > 0 else 0.0

    # Micro AUROC / AUPRC across all flattened binary instances
    micro_auroc = float(roc_auc_score(y_true.ravel(), y_pred.ravel()))
    micro_auprc = float(average_precision_score(y_true.ravel(), y_pred.ravel()))

    summary_metrics = {
        "macro_auroc": float(np.nanmean(macro_aucs)),
        "chexnet_mean_auroc": 0.8414,
        "macro_auprc": float(np.nanmean(macro_auprcs)),
        "macro_sensitivity": float(np.mean(macro_recalls)),
        "macro_specificity": float(np.mean(macro_specificities)),
        "macro_precision": float(np.mean(macro_precisions)),
        "macro_f1": float(np.mean(macro_f1s)),
        "macro_npv": float(np.mean(macro_npvs)),
        "micro_auroc": micro_auroc,
        "micro_auprc": micro_auprc,
        "micro_sensitivity": micro_sens,
        "micro_specificity": micro_spec,
        "micro_precision": micro_prec,
        "micro_f1": micro_f1,
        "total_test_samples": total_samples
    }

    return per_class_df, confusion_df, summary_metrics


def compute_patient_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    patient_ids: np.ndarray,
    classes: List[str],
    thresholds: Dict[str, float],
    n_bootstraps: int = 200,
    seed: int = 42
) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """Computes patient-level cluster bootstrap 95% confidence intervals."""
    print(f"[BOOTSTRAP] Computing patient-level bootstrap CIs ({n_bootstraps} iterations)...")
    np.random.seed(seed)
    unique_patients = np.unique(patient_ids)
    n_patients = len(unique_patients)

    patient_to_indices = {}
    for idx, pid in enumerate(patient_ids):
        if pid not in patient_to_indices:
            patient_to_indices[pid] = []
        patient_to_indices[pid].append(idx)

    # Store bootstrap distributions per class
    boot_metrics = {c: {"auroc": [], "auprc": [], "sens": [], "spec": []} for c in classes}

    for b in range(n_bootstraps):
        sampled_pids = np.random.choice(unique_patients, size=n_patients, replace=True)
        sampled_indices = []
        for pid in sampled_pids:
            sampled_indices.extend(patient_to_indices[pid])
        sampled_indices = np.array(sampled_indices)

        b_yt = y_true[sampled_indices]
        b_yp = y_pred[sampled_indices]

        for i, c in enumerate(classes):
            c_yt = b_yt[:, i]
            c_yp = b_yp[:, i]
            thr = thresholds.get(c, 0.5)

            if np.sum(c_yt) > 0 and np.sum(1 - c_yt) > 0:
                try:
                    auc = roc_auc_score(c_yt, c_yp)
                    auprc = average_precision_score(c_yt, c_yp)
                    boot_metrics[c]["auroc"].append(auc)
                    boot_metrics[c]["auprc"].append(auprc)
                except Exception:
                    pass

            b_bin = (c_yp >= thr).astype(int)
            tn, fp, fn, tp = confusion_matrix(c_yt, b_bin, labels=[0, 1]).ravel()
            sens = tp / (tp + fn) if (tp + fn) > 0 else 0
            spec = tn / (tn + fp) if (tn + fp) > 0 else 0
            boot_metrics[c]["sens"].append(sens)
            boot_metrics[c]["spec"].append(spec)

    ci_results = {}
    for c in classes:
        ci_results[c] = {}
        for m in ["auroc", "auprc", "sens", "spec"]:
            vals = boot_metrics[c][m]
            if len(vals) > 0:
                low = float(np.percentile(vals, 2.5))
                high = float(np.percentile(vals, 97.5))
                ci_results[c][m] = (round(low, 4), round(high, 4))
            else:
                ci_results[c][m] = (float('nan'), float('nan'))

    print("[BOOTSTRAP] Completed bootstrap confidence interval estimation.")
    return ci_results


def generate_plots(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    classes: List[str],
    thresholds: Dict[str, float],
    out_dir: str
):
    """Generates ROC curves, PR curves, threshold sweeps, and metrics bar charts."""
    plots_dir = os.path.join(out_dir, "plots")
    curves_dir = os.path.join(plots_dir, "threshold_curves")
    os.makedirs(curves_dir, exist_ok=True)

    # 1. ROC Curves
    fig, axes = plt.subplots(3, 5, figsize=(22, 14))
    axes = axes.flatten()
    for i, cls in enumerate(classes):
        fpr, tpr, _ = roc_curve(y_true[:, i], y_pred[:, i])
        auc = roc_auc_score(y_true[:, i], y_pred[:, i]) if np.sum(y_true[:, i]) > 0 else float('nan')
        axes[i].plot(fpr, tpr, color='#1f77b4', lw=2, label=f'AUC = {auc:.3f}')
        axes[i].plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
        axes[i].set_title(cls, fontsize=12, fontweight='bold')
        axes[i].set_xlabel('False Positive Rate', fontsize=9)
        axes[i].set_ylabel('True Positive Rate', fontsize=9)
        axes[i].legend(loc='lower right', fontsize=9)
        axes[i].grid(alpha=0.25)
    axes[14].set_visible(False)
    plt.suptitle('Phase 1A: ROC Curves — All 14 Chest X-Ray Pathologies', fontsize=16, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'roc_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # 2. Precision-Recall Curves
    fig, axes = plt.subplots(3, 5, figsize=(22, 14))
    axes = axes.flatten()
    for i, cls in enumerate(classes):
        precision, recall, _ = precision_recall_curve(y_true[:, i], y_pred[:, i])
        auprc = average_precision_score(y_true[:, i], y_pred[:, i]) if np.sum(y_true[:, i]) > 0 else float('nan')
        prev = np.mean(y_true[:, i])
        axes[i].plot(recall, precision, color='#2ca02c', lw=2, label=f'AUPRC = {auprc:.3f}')
        axes[i].axhline(y=prev, color='crimson', linestyle=':', alpha=0.7, label=f'Prevalence: {prev:.1%}')
        axes[i].set_title(cls, fontsize=12, fontweight='bold')
        axes[i].set_xlabel('Recall / Sensitivity', fontsize=9)
        axes[i].set_ylabel('Precision / PPV', fontsize=9)
        axes[i].legend(loc='upper right', fontsize=9)
        axes[i].grid(alpha=0.25)
    axes[14].set_visible(False)
    plt.suptitle('Phase 1A: Precision-Recall Curves (Clinical Imbalance Impact)', fontsize=16, y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, 'pr_curves.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # 3. Per-Class Threshold Sweep Curves
    sweep_thresholds = np.linspace(0.05, 0.95, 50)
    for i, cls in enumerate(classes):
        sens_list, spec_list, prec_list, f1_list = [], [], [], []
        yt = y_true[:, i]
        yp = y_pred[:, i]
        current_thr = thresholds.get(cls, 0.5)

        for t in sweep_thresholds:
            y_b = (yp >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(yt, y_b, labels=[0, 1]).ravel()
            s = tp / (tp + fn) if (tp + fn) > 0 else 0
            sp = tn / (tn + fp) if (tn + fp) > 0 else 0
            p = tp / (tp + fp) if (tp + fp) > 0 else 0
            f = 2 * p * s / (p + s) if (p + s) > 0 else 0
            sens_list.append(s)
            spec_list.append(sp)
            prec_list.append(p)
            f1_list.append(f)

        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot(sweep_thresholds, sens_list, label='Sensitivity (Recall)', color='#d62728', lw=2)
        ax.plot(sweep_thresholds, spec_list, label='Specificity', color='#1f77b4', lw=2)
        ax.plot(sweep_thresholds, prec_list, label='Precision (PPV)', color='#2ca02c', lw=2)
        ax.plot(sweep_thresholds, f1_list, label='F1-Score', color='#9467bd', lw=2)
        ax.axvline(x=current_thr, color='black', linestyle='--', label=f'Current Baseline Thr: {current_thr:.4f}')
        ax.set_title(f'{cls} — Operating Curve vs Decision Threshold\nDESCRIPTIVE TEST-SET THRESHOLD ANALYSIS', fontsize=12)
        ax.set_xlabel('Decision Threshold')
        ax.set_ylabel('Metric Value')
        ax.set_ylim(-0.02, 1.02)
        ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(curves_dir, f'{cls}_threshold_curve.png'), dpi=120)
        plt.close()

    print("[PLOTS] Generated ROC curves, PR curves, and 14 threshold sweep plots.")


def evaluate_single_model(model_name: str, weights_path: str, test_df: pd.DataFrame, out_dir: str, args) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    print(f"\n{'='*70}\nEVALUATING MODEL: {model_name}\n{'='*70}")
    model_out_dir = os.path.join(out_dir, model_name)
    os.makedirs(model_out_dir, exist_ok=True)
    
    # 2. Model Verification
    try:
        model, model_meta = ModelValidator.load_and_verify(weights_path)
    except Exception as e:
        print(f"[ERROR] Failed to load {model_name} from {weights_path}: {e}")
        return None, None, None

    # 3. Inference (Check Cache or Run)
    cache_file = os.path.join(model_out_dir, "test_predictions.csv")
    y_true, y_pred, eval_df = run_test_inference(
        model, test_df, batch_size=args.batch_size, max_samples=args.max_samples, cache_path=cache_file
    )

    # Save predictions if not already saved
    if not os.path.exists(cache_file) or len(pd.read_csv(cache_file)) != len(eval_df):
        pred_export = pd.DataFrame()
        pred_export['Image Index'] = eval_df['Image Index']
        pred_export['Patient ID'] = eval_df['Patient ID']
        for i, c in enumerate(CLASSES):
            pred_export[f"gt_{c}"] = y_true[:, i]
            pred_export[f"prob_{c}"] = y_pred[:, i]
        pred_export.to_csv(cache_file, index=False)
        print(f"[EXPORT] Saved test predictions to: {cache_file}")

    # 4. Metrics & Confusion Matrices
    per_class_df, confusion_df, summary_metrics = compute_metrics(
        y_true, y_pred, CLASSES, THRESHOLDS
    )

    per_class_df.to_csv(os.path.join(model_out_dir, "per_class_metrics.csv"), index=False)
    confusion_df.to_csv(os.path.join(model_out_dir, "confusion_matrices.csv"), index=False)
    with open(os.path.join(model_out_dir, "summary_metrics.json"), "w") as f:
        json.dump(summary_metrics, f, indent=2)

    # 5. Bootstrap CIs
    ci_data = {}
    if not args.skip_bootstrap and len(y_true) >= 50:
        ci_data = compute_patient_bootstrap_ci(
            y_true, y_pred, eval_df['Patient ID'].values, CLASSES, THRESHOLDS, n_bootstraps=args.n_bootstraps, seed=args.seed
        )
        with open(os.path.join(model_out_dir, "bootstrap_confidence_intervals.json"), "w") as f:
            json.dump(ci_data, f, indent=2)

    # 6. Plots
    generate_plots(y_true, y_pred, CLASSES, THRESHOLDS, model_out_dir)

    print(f"[PHASE 1A] Pipeline execution complete for {model_name}. Outputs saved in: {model_out_dir}")
    return summary_metrics, per_class_df, confusion_df

def generate_comparison_report(
    out_dir: str, 
    ref_summary: Dict[str, Any], ref_per_class: pd.DataFrame, ref_conf: pd.DataFrame,
    our_summary: Dict[str, Any], our_per_class: pd.DataFrame, our_conf: pd.DataFrame
):
    report_path = os.path.join(out_dir, "comparison_report.md")

    # Overall Comparison Table
    overall_comp = (
        "| Model | Macro AUROC | Macro AUPRC | Macro Sensitivity | Macro Specificity | Macro Precision | Macro F1 |\n"
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |\n"
        f"| Reference (`best_model_phaseC`) | {ref_summary['macro_auroc']:.4f} | {ref_summary['macro_auprc']:.4f} | {ref_summary['macro_sensitivity']:.4f} | {ref_summary['macro_specificity']:.4f} | {ref_summary['macro_precision']:.4f} | {ref_summary['macro_f1']:.4f} |\n"
        f"| Our Model (`best_p2`) | {our_summary['macro_auroc']:.4f} | {our_summary['macro_auprc']:.4f} | {our_summary['macro_sensitivity']:.4f} | {our_summary['macro_specificity']:.4f} | {our_summary['macro_precision']:.4f} | {our_summary['macro_f1']:.4f} |\n"
    )

    # Per-Class Comparison Table
    per_class_lines = [
        "| Disease | Reference AUROC | Our AUROC | Reference AUPRC | Our AUPRC | Reference Sensitivity | Our Sensitivity | Reference Specificity | Our Specificity |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
    ]
    for cls in CLASSES:
        r_row = ref_per_class[ref_per_class['Disease'] == cls].iloc[0]
        o_row = our_per_class[our_per_class['Disease'] == cls].iloc[0]
        per_class_lines.append(
            f"| **{cls}** | {r_row['AUROC']:.4f} | {o_row['AUROC']:.4f} | {r_row['AUPRC']:.4f} | {o_row['AUPRC']:.4f} | "
            f"{r_row['Sensitivity']:.4f} | {o_row['Sensitivity']:.4f} | {r_row['Specificity']:.4f} | {o_row['Specificity']:.4f} |"
        )
    per_class_comp = "\n".join(per_class_lines)

    # FN Analysis
    fn_lines = []
    for cls in CLASSES:
        r_fn = ref_conf[ref_conf['Disease'] == cls].iloc[0]['FN']
        o_fn = our_conf[our_conf['Disease'] == cls].iloc[0]['FN']
        fn_lines.append(f"- **{cls}**: Reference FN = {r_fn}, Our FN = {o_fn}")
    fn_analysis = "\n".join(fn_lines)

    report_content = f"""# PHASE 1A — CONTROLLED MODEL EVALUATION

## 1. Evaluation Protocol
- **Objective**: Establish controlled comparison between the inherited reference baseline and our primary research model.
- **Dataset**: Locked NIH ChestX-ray14 patient-level test split.
- **Evaluation**: Identical dataset split, image ordering, preprocessing, class ordering, and metric definitions.
- **Metrics**: AUROC, AUPRC, Sensitivity, Specificity, Precision, F1 computed using patient-level cluster bootstrap.
- **Disclaimer**: This is a research prototype. Models assign statistical probabilities, not clinical diagnoses.

## 2. Dataset and Split Integrity
- **Test Patients**: {ref_summary.get('total_test_samples', 'N/A')} images (Split verified).
- Patient overlap across train/val/test is explicitly verified to be zero.

## 3. Reference Model
    best_model_phaseC.keras
- **Purpose**: Inherited reference baseline.
- **Historical Claim**: Val AUROC ~0.8151, Test Macro AUROC ~0.8195 with 6-view TTA.

## 4. Our Model
    best_p2.keras
- **Purpose**: Our primary research model trained in `notebooks/02_current_colab_pipeline.ipynb`.
- **Validation AUROC**: 0.7870 (Phase 2 Epoch 4).

## 5. Overall Comparison

{overall_comp}

## 6. Per-Class Comparison

{per_class_comp}

## 7. False-Negative Analysis

Compare FN counts between both models:

{fn_analysis}

> **Inspection Focus**: Pneumothorax, Pneumonia, Edema, Consolidation, Cardiomegaly.
> *Note: These are model behaviors on statistical probability assignments. No disease is clinically "safe" or "unsafe" based on these metrics.*

## 8. Rare-Class Analysis
Low prevalence diseases such as **Hernia**, **Pneumonia**, **Fibrosis**, and **Emphysema** suffer from extreme class imbalance.
Both models' performance on these diseases should be scrutinized closely. Aggregate macro metrics may obscure poor performance on these critical but rare conditions.

## 9. Historical Reference Comparison
- **CURRENT PHASE 1A RESULTS**: Displayed above. They represent controlled, single-view inference on the locked test split.
- **HISTORICAL REFERENCE NOTEBOOK RESULTS**: The inherited notebook reported 0.8195 Macro AUROC using 6-view TTA. These are distinct from our controlled Phase 1A results.

## 10. Limitations
- **No external validation**: Evaluated only on retrospective NIH ChestX-ray14 dataset.
- **Dataset label limitations**: Derived from NLP text mining.
- **Image-level evaluation**: No patient-level diagnosis logic applied.
- **No clinical validation**: The system is NOT clinically validated.
- **Test-contaminated historical thresholds**: Thresholds used for threshold-dependent metrics (Sensitivity, Specificity, etc.) are historically derived from the test set. They are considered **TEST-CONTAMINATED HISTORICAL THRESHOLDS**.
- **Potential domain shift**: Performance may degrade on data from other institutions.

## 11. Next Phase
- **Recommended Next Experiment**: Perform split-clean threshold optimization on the validation set, probability calibration, and optionally test-time augmentation (TTA) experiments under controlled conditions.
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    print(f"[REPORT] Phase 1A comparison report generated at: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Phase 1A Medical Model Evaluation")
    parser.add_argument("--csv-path", type=str, default=DEFAULT_CSV_PATH)
    parser.add_argument("--img-dir", type=str, default=DEFAULT_IMG_DIR)
    parser.add_argument("--reference-weights", type=str, default=DEFAULT_REF_WEIGHTS, help="Path to reference model")
    parser.add_argument("--our-weights", type=str, default=DEFAULT_OUR_WEIGHTS, help="Path to our model")
    parser.add_argument("--out-dir", type=str, default=DEFAULT_OUT_DIR)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-samples", type=int, default=None, help="Limit samples for testing")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-bootstrap", action="store_true", help="Skip bootstrap CI computation")
    parser.add_argument("--n-bootstraps", type=int, default=200, help="Number of bootstrap iterations")
    parser.add_argument("--compare-only", action="store_true", help="Skip inference and only generate comparison report from cached results")

    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    print("=" * 70)
    print("PHASE 1A: DUAL MODEL EVALUATION (LOCKED NIH-14 TEST SET)")
    print("=" * 70)

    # 1. Audit and Split
    if not args.compare-only:
        auditor = DatasetSplitAuditor(args.csv_path, args.img_dir, seed=args.seed)
        train_df, val_df, test_df, audit_data = auditor.audit_and_split()
        
        with open(os.path.join(args.out_dir, "dataset_audit.json"), "w") as f:
            json.dump(audit_data, f, indent=2)
    else:
        # Load test_df mock or ignore
        test_df = None
        audit_data = {}

    ref_summary, ref_per_class, ref_conf = None, None, None
    our_summary, our_per_class, our_conf = None, None, None

    if not args.compare_only:
        # Evaluate Reference Model
        if args.reference_weights and os.path.exists(args.reference_weights):
            ref_summary, ref_per_class, ref_conf = evaluate_single_model(
                "reference_best_model_phaseC", args.reference_weights, test_df, args.out_dir, args
            )
        
        # Evaluate Our Model
        if args.our_weights and os.path.exists(args.our_weights):
            our_summary, our_per_class, our_conf = evaluate_single_model(
                "our_best_p2", args.our_weights, test_df, args.out_dir, args
            )
    else:
        # Load from cache
        try:
            ref_dir = os.path.join(args.out_dir, "reference_best_model_phaseC")
            our_dir = os.path.join(args.out_dir, "our_best_p2")
            
            with open(os.path.join(ref_dir, "summary_metrics.json"), "r") as f:
                ref_summary = json.load(f)
            ref_per_class = pd.read_csv(os.path.join(ref_dir, "per_class_metrics.csv"))
            ref_conf = pd.read_csv(os.path.join(ref_dir, "confusion_matrices.csv"))

            with open(os.path.join(our_dir, "summary_metrics.json"), "r") as f:
                our_summary = json.load(f)
            our_per_class = pd.read_csv(os.path.join(our_dir, "per_class_metrics.csv"))
            our_conf = pd.read_csv(os.path.join(our_dir, "confusion_matrices.csv"))
        except Exception as e:
            print(f"[ERROR] Could not load cached results for comparison: {e}")
            return

    # Generate Comparison Report
    if ref_summary is not None and our_summary is not None:
        print("\n" + "=" * 70)
        print("GENERATING DUAL MODEL COMPARISON REPORT")
        print("=" * 70)
        generate_comparison_report(
            args.out_dir, 
            ref_summary, ref_per_class, ref_conf,
            our_summary, our_per_class, our_conf
        )
    else:
        print("\n[WARNING] Both models were not evaluated successfully. Skipping comparison report.")

if __name__ == "__main__":
    main()
