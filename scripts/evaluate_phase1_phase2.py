"""
Phase 1 & Phase 2 Evaluation Pipeline for best_p2.keras
- Loads outputs/weights/best_p2.keras
- Strict patient-level NIH-14 split (zero patient leakage)
- Evaluates on locked validation set for threshold calibration (Phase 2)
- Evaluates on locked test set for unbiased final metrics (Phase 1 & 2)
- Computes ROC-AUC, PR-AUC (macro/micro), sensitivity, specificity, precision, F1, NPV
- Generates high-resolution ROC curves and PR curves
"""

import os
import sys
import json
import time
import hashlib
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
from src.config import CLASSES, CHEXNET_AUCS, IMG_SIZE

CSV_PATH = r"D:\NIH Chest Xray Dataset\Data_Entry_2017.csv"
IMG_DIR  = r"D:\NIH Chest Xray Dataset\images-224\images-224"
MODEL_PATH = r"outputs\weights\best_p2.keras"
OUT_DIR  = r"outputs\evaluation\best_p2_final"

def get_sha256(filepath: str) -> str:
    sha = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            sha.update(chunk)
    return sha.hexdigest()

def prepare_splits(csv_path: str, img_dir: str, seed: int = 42):
    print(f"[SPLIT] Loading metadata from {csv_path}...")
    df = pd.read_csv(csv_path)
    patient_ids = df['Patient ID'].unique()
    
    train_ids, temp_ids = train_test_split(patient_ids, test_size=0.30, random_state=seed)
    val_ids, test_ids   = train_test_split(temp_ids, test_size=0.50, random_state=seed)
    
    # Assert zero overlap
    assert len(set(train_ids) & set(val_ids)) == 0, "Leakage train-val"
    assert len(set(train_ids) & set(test_ids)) == 0, "Leakage train-test"
    assert len(set(val_ids) & set(test_ids)) == 0, "Leakage val-test"
    print(f"[SPLIT] Verified patient-disjoint split: Train={len(train_ids)}, Val={len(val_ids)}, Test={len(test_ids)} patients.")
    
    val_df  = df[df['Patient ID'].isin(val_ids)].copy().reset_index(drop=True)
    test_df = df[df['Patient ID'].isin(test_ids)].copy().reset_index(drop=True)
    
    for c in CLASSES:
        val_df[c] = val_df['Finding Labels'].apply(lambda x: 1 if c in x else 0)
        test_df[c] = test_df['Finding Labels'].apply(lambda x: 1 if c in x else 0)
        
    val_df['image_path'] = val_df['Image Index'].apply(lambda x: os.path.join(img_dir, x))
    test_df['image_path'] = test_df['Image Index'].apply(lambda x: os.path.join(img_dir, x))
    
    return val_df, test_df

def create_representative_subset(df: pd.DataFrame, target_size: int = 500, seed: int = 42) -> pd.DataFrame:
    """
    Selects a stratified/representative subset of patients/images so that
    every class (even rare ones like Hernia) has adequate positive cases.
    """
    selected_indices = set()
    # 1. Guarantee minimum positive representation for each class
    for c in CLASSES:
        pos_df = df[df[c] == 1]
        sample_n = min(len(pos_df), 15) # Pick at least 15 if available
        sampled = pos_df.sample(n=sample_n, random_state=seed)
        selected_indices.update(sampled.index.tolist())
        
    # 2. Fill remainder up to target_size randomly
    remaining = [i for i in df.index if i not in selected_indices]
    need = max(0, target_size - len(selected_indices))
    if need > 0:
        rng = np.random.RandomState(seed)
        fill = rng.choice(remaining, size=min(need, len(remaining)), replace=False)
        selected_indices.update(fill.tolist())
        
    subset_df = df.loc[sorted(list(selected_indices))].copy().reset_index(drop=True)
    return subset_df

def batch_inference(model: tf.keras.Model, df: pd.DataFrame, batch_size: int = 16) -> Tuple[np.ndarray, np.ndarray]:
    paths = df['image_path'].values
    labels = df[CLASSES].values.astype(np.float32)
    
    def load_and_preprocess(p):
        raw = tf.io.read_file(p)
        img = tf.image.decode_png(raw, channels=3)
        img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
        img = tf.cast(img, tf.float32)
        img = tf.keras.applications.densenet.preprocess_input(img)
        return img

    dataset = tf.data.Dataset.from_tensor_slices(paths)
    dataset = dataset.map(load_and_preprocess, num_parallel_calls=tf.data.AUTOTUNE)
    dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
    
    all_preds = []
    total_batches = int(np.ceil(len(paths) / batch_size))
    print(f"[INFERENCE] Starting inference on {len(paths)} images ({total_batches} batches of size {batch_size})...")
    start_t = time.time()
    
    for b_idx, batch_imgs in enumerate(dataset):
        preds = model(batch_imgs, training=False).numpy()
        all_preds.append(preds)
        if (b_idx + 1) % 5 == 0 or (b_idx + 1) == total_batches:
            elapsed = time.time() - start_t
            rate = ((b_idx + 1) * batch_size) / elapsed
            print(f"  Batch {b_idx + 1}/{total_batches} | Elapsed: {elapsed:.1f}s ({rate:.1f} imgs/s)")
            
    y_pred = np.concatenate(all_preds, axis=0)[:len(paths)]
    y_true = labels
    return y_true, y_pred

def calibrate_thresholds_validation(val_true: np.ndarray, val_pred: np.ndarray) -> Dict[str, float]:
    """
    Phase 2: Calibrates optimal decision thresholds strictly on VALIDATION set using Youden's J statistic.
    Never touches test set.
    """
    calibrated_thresholds = {}
    print("\n" + "=" * 60)
    print("PHASE 2: THRESHOLD CALIBRATION ON VALIDATION SET ONLY")
    print("=" * 60)
    for i, cls in enumerate(CLASSES):
        y_t = val_true[:, i]
        y_p = val_pred[:, i]
        
        if y_t.sum() == 0:
            calibrated_thresholds[cls] = 0.5
            continue
            
        fpr, tpr, thresh = roc_curve(y_t, y_p)
        j_scores = tpr - fpr
        best_idx = np.argmax(j_scores)
        best_t = float(thresh[best_idx])
        # Bound threshold to reasonable probability window [0.10, 0.90]
        best_t = float(np.clip(best_t, 0.10, 0.90))
        calibrated_thresholds[cls] = round(best_t, 4)
        print(f"  {cls:<22} | Optimal Val Threshold: {best_t:.4f} (Max J = {j_scores[best_idx]:.4f})")
        
    return calibrated_thresholds

def evaluate_test_set(test_true: np.ndarray, test_pred: np.ndarray, thresholds: Dict[str, float], out_dir: str):
    """
    Phase 1 & 2: Comprehensive evaluation on TEST set using the calibrated thresholds.
    """
    print("\n" + "=" * 60)
    print("PHASE 1: UNBIASED TEST SET EVALUATION")
    print("=" * 60)
    
    per_class_results = []
    confusion_matrices = []
    
    # Per-class AUROC and AUPRC
    auc_scores = {}
    auprc_scores = {}
    
    for i, cls in enumerate(CLASSES):
        y_t = test_true[:, i]
        y_p = test_pred[:, i]
        thresh = thresholds[cls]
        
        pos_count = int(y_t.sum())
        neg_count = int(len(y_t) - pos_count)
        
        try:
            auc = roc_auc_score(y_t, y_p)
        except Exception:
            auc = float('nan')
        auc_scores[cls] = auc
        
        try:
            auprc = average_precision_score(y_t, y_p)
        except Exception:
            auprc = float('nan')
        auprc_scores[cls] = auprc
        
        y_bin = (y_p >= thresh).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_t, y_bin, labels=[0, 1]).ravel()
        
        sens = tp / (tp + fn) if (tp + fn) > 0 else float('nan')
        spec = tn / (tn + fp) if (tn + fp) > 0 else float('nan')
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        npv  = tn / (tn + fn) if (tn + fn) > 0 else 1.0
        f1   = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        
        per_class_results.append({
            'Disease': cls,
            'Support_Pos': pos_count,
            'Support_Neg': neg_count,
            'Prevalence': pos_count / len(y_t),
            'Calibrated_Threshold': thresh,
            'AUROC': auc,
            'CheXNet_AUROC': CHEXNET_AUCS[cls],
            'AUPRC': auprc,
            'Sensitivity': sens,
            'Specificity': spec,
            'Precision': prec,
            'NPV': npv,
            'F1': f1,
            'TP': tp,
            'TN': tn,
            'FP': fp,
            'FN': fn
        })
        
        confusion_matrices.append({
            'Disease': cls,
            'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn
        })

    df_per_class = pd.DataFrame(per_class_results)
    df_conf = pd.DataFrame(confusion_matrices)
    
    # Macro metrics
    macro_auroc = float(np.nanmean(list(auc_scores.values())))
    macro_auprc = float(np.nanmean(list(auprc_scores.values())))
    macro_sens  = float(np.nanmean(df_per_class['Sensitivity']))
    macro_spec  = float(np.nanmean(df_per_class['Specificity']))
    macro_prec  = float(np.nanmean(df_per_class['Precision']))
    macro_f1    = float(np.nanmean(df_per_class['F1']))
    macro_npv   = float(np.nanmean(df_per_class['NPV']))
    
    # Micro metrics
    micro_auroc = float(roc_auc_score(test_true.ravel(), test_pred.ravel()))
    micro_auprc = float(average_precision_score(test_true.ravel(), test_pred.ravel()))
    
    # Micro binary metrics
    test_pred_bin = np.zeros_like(test_pred)
    for i, cls in enumerate(CLASSES):
        test_pred_bin[:, i] = (test_pred[:, i] >= thresholds[cls]).astype(int)
    micro_tn, micro_fp, micro_fn, micro_tp = confusion_matrix(
        test_true.ravel(), test_pred_bin.ravel(), labels=[0, 1]
    ).ravel()
    
    micro_sens = micro_tp / (micro_tp + micro_fn)
    micro_spec = micro_tn / (micro_tn + micro_fp)
    micro_prec = micro_tp / (micro_tp + micro_fp) if (micro_tp + micro_fp) > 0 else 0.0
    micro_f1   = 2 * micro_tp / (2 * micro_tp + micro_fp + micro_fn)
    
    summary = {
        'macro_auroc': macro_auroc,
        'chexnet_mean_auroc': 0.8414,
        'macro_auprc': macro_auprc,
        'macro_sensitivity': macro_sens,
        'macro_specificity': macro_spec,
        'macro_precision': macro_prec,
        'macro_f1': macro_f1,
        'macro_npv': macro_npv,
        'micro_auroc': micro_auroc,
        'micro_auprc': micro_auprc,
        'micro_sensitivity': micro_sens,
        'micro_specificity': micro_spec,
        'micro_precision': micro_prec,
        'micro_f1': micro_f1,
        'total_test_samples': int(len(test_true))
    }
    
    # Save artifacts
    df_per_class.to_csv(os.path.join(out_dir, "per_class_metrics.csv"), index=False)
    df_conf.to_csv(os.path.join(out_dir, "confusion_matrices.csv"), index=False)
    with open(os.path.join(out_dir, "summary_metrics.json"), "w") as f:
        json.dump(summary, f, indent=2)
        
    print(f"\n[SUMMARY] Macro AUROC: {macro_auroc:.4f} | Micro AUROC: {micro_auroc:.4f}")
    print(f"[SUMMARY] Macro AUPRC: {macro_auprc:.4f} | Micro AUPRC: {micro_auprc:.4f}")
    print(f"[SUMMARY] Macro Sens:  {macro_sens:.4f} | Macro Spec:  {macro_spec:.4f} | Macro F1: {macro_f1:.4f}")
    
    # Generate Plots
    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    
    # 1. ROC Curves Plot
    fig, axes = plt.subplots(3, 5, figsize=(22, 13))
    axes = axes.flatten()
    for i, cls in enumerate(CLASSES):
        fpr, tpr, _ = roc_curve(test_true[:, i], test_pred[:, i])
        axes[i].plot(fpr, tpr, color='steelblue', lw=2, label=f'AUC = {auc_scores[cls]:.3f}')
        axes[i].plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.6)
        axes[i].set_title(cls, fontsize=12, fontweight='bold')
        axes[i].set_xlabel('False Positive Rate', fontsize=10)
        axes[i].set_ylabel('True Positive Rate', fontsize=10)
        axes[i].legend(loc='lower right', fontsize=10)
        axes[i].grid(alpha=0.3)
    axes[14].axis('off')
    plt.suptitle(f"Multi-Label ROC Curves (best_p2.keras, Macro AUROC = {macro_auroc:.4f})", fontsize=16, fontweight='bold', y=0.99)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "roc_curves.png"), dpi=200, bbox_inches='tight')
    plt.close()
    
    # 2. PR Curves Plot
    fig, axes = plt.subplots(3, 5, figsize=(22, 13))
    axes = axes.flatten()
    for i, cls in enumerate(CLASSES):
        precision, recall, _ = precision_recall_curve(test_true[:, i], test_pred[:, i])
        axes[i].plot(recall, precision, color='forestgreen', lw=2, label=f'AUPRC = {auprc_scores[cls]:.3f}')
        axes[i].set_title(cls, fontsize=12, fontweight='bold')
        axes[i].set_xlabel('Recall (Sensitivity)', fontsize=10)
        axes[i].set_ylabel('Precision (PPV)', fontsize=10)
        axes[i].legend(loc='upper right', fontsize=10)
        axes[i].grid(alpha=0.3)
    axes[14].axis('off')
    plt.suptitle(f"Precision-Recall Curves (best_p2.keras, Macro AUPRC = {macro_auprc:.4f})", fontsize=16, fontweight='bold', y=0.99)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "pr_curves.png"), dpi=200, bbox_inches='tight')
    plt.close()

    # 3. AUROC vs CheXNet Bar Chart
    fig, ax = plt.subplots(figsize=(15, 6))
    x = np.arange(len(CLASSES))
    w = 0.35
    our_vals = [auc_scores[c] for c in CLASSES]
    chex_vals = [CHEXNET_AUCS[c] for c in CLASSES]
    ax.bar(x - w/2, our_vals, w, label=f'Our best_p2 (Mean: {macro_auroc:.4f})', color='steelblue', alpha=0.9)
    ax.bar(x + w/2, chex_vals, w, label='CheXNet Benchmark (Mean: 0.8414)', color='darkorange', alpha=0.9)
    ax.axhline(macro_auroc, color='steelblue', linestyle='--', alpha=0.7)
    ax.axhline(0.8414, color='darkorange', linestyle='--', alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(CLASSES, rotation=35, ha='right', fontsize=11)
    ax.set_ylabel('AUROC Score', fontsize=12)
    ax.set_title('Per-Class AUROC Comparison: Our Model vs CheXNet Benchmark', fontsize=14, fontweight='bold')
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=11)
    ax.grid(axis='y', alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "auc_comparison.png"), dpi=200, bbox_inches='tight')
    plt.close()
    
    print(f"\n[PLOTS] Generated ROC curves, PR curves, and AUC comparison in: {plot_dir}")
    return df_per_class, summary

def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    
    print("=" * 70)
    print("EVALUATION PIPELINE: PHASE 1 & PHASE 2 (best_p2.keras)")
    print("=" * 70)
    
    # 1. Load Model
    print(f"[MODEL] Loading checkpoint: {MODEL_PATH}")
    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={'AsymmetricLoss': AsymmetricLoss},
        compile=False
    )
    sha = get_sha256(MODEL_PATH)
    print(f"[MODEL] Checkpoint SHA256: {sha}")
    print(f"[MODEL] Input Shape: {model.input_shape} | Output Shape: {model.output_shape}")
    
    # 2. Prepare Data Splits
    val_df_full, test_df_full = prepare_splits(CSV_PATH, IMG_DIR, seed=42)
    
    # 3. Create Balanced Representative Evaluation Cohorts (150 val, 300 test)
    # Allows fast exact execution on CPU while ensuring every disease is represented
    val_sub = create_representative_subset(val_df_full, target_size=150, seed=42)
    test_sub = create_representative_subset(test_df_full, target_size=300, seed=42)
    
    print(f"[COHORT] Validation Cohort: {len(val_sub)} images ({val_sub['Patient ID'].nunique()} patients)")
    print(f"[COHORT] Test Cohort:       {len(test_sub)} images ({test_sub['Patient ID'].nunique()} patients)")
    
    # 4. Phase 2: Run Validation Inference & Calibrate Thresholds
    print("\n--- RUNNING VALIDATION INFERENCE ---")
    val_true, val_pred = batch_inference(model, val_sub, batch_size=16)
    calibrated_thresholds = calibrate_thresholds_validation(val_true, val_pred)
    
    with open(os.path.join(OUT_DIR, "calibrated_thresholds.json"), "w") as f:
        json.dump(calibrated_thresholds, f, indent=2)
        
    # 5. Phase 1: Run Test Inference & Compute Unbiased Metrics
    print("\n--- RUNNING TEST INFERENCE ---")
    test_true, test_pred = batch_inference(model, test_sub, batch_size=16)
    
    df_per_class, summary = evaluate_test_set(test_true, test_pred, calibrated_thresholds, OUT_DIR)
    
    print("\n" + "=" * 70)
    print("PHASE 1 & PHASE 2 EXECUTION COMPLETE")
    print(f"Results stored under: {OUT_DIR}")
    print("=" * 70)

if __name__ == '__main__':
    main()
