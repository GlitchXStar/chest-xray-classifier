"""
scripts/phase3_reliability_validation.py — Phase 3: Uncertainty Estimation & Explanation Reliability.

Comprehensive validation of:
1. Mathematical correctness of reliability.py functions
2. ACCEPT/ABSTAIN unit tests with controlled inputs
3. Monte Carlo Dropout stochasticity verification
4. BatchNorm freezing verification
5. Real NIH image pipeline (14 images, one per disease)
6. Checkpoint integrity (SHA-256)
7. Regression safety checks

Saves all outputs to outputs/evaluation/reliability_phase3/
"""

import os
import sys
import json
import csv
import hashlib
import time
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    CLASSES, NUM_CLASSES, IMG_SIZE,
    MC_DROPOUT_PASSES,
    CONFIDENCE_THRESHOLD, RELIABILITY_THRESHOLD,
    RELIABILITY_WEIGHT_ENTROPY, RELIABILITY_WEIGHT_VARIANCE
)
from src.losses import AsymmetricLoss
from src.gradcam import build_grad_model, get_gradcam, overlay_gradcam
from src.uncertainty import perform_mc_dropout
from src.reliability import (
    calculate_expected_saliency,
    calculate_saliency_entropy,
    calculate_saliency_variance,
    calculate_reliability_score,
    make_abstention_decision
)

MODEL_PATH = "outputs/weights/best_p2.keras"
EXPECTED_SHA256 = "24da681c5fde2fe1233fc642e6989e8f1f721be7689aca4915f5e52995bef27d"
NIH_IMAGE_DIR = r"D:\NIH Chest Xray Dataset\images-224\images-224"
OUT_DIR = "outputs/evaluation/reliability_phase3"
os.makedirs(OUT_DIR, exist_ok=True)

passed = 0
failed = 0
test_log = []

def record(name, status, detail=""):
    global passed, failed
    tag = "PASS" if status else "FAIL"
    if status:
        passed += 1
    else:
        failed += 1
    msg = f"[{tag}] {name}"
    if detail:
        msg += f" — {detail}"
    print(msg)
    test_log.append({"test": name, "status": tag, "detail": detail})
    return status


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(8192), b''):
            h.update(chunk)
    return h.hexdigest()


def preprocess_image(img_np):
    img = tf.image.resize(img_np, [IMG_SIZE, IMG_SIZE])
    img = tf.cast(img, tf.float32)
    img = tf.keras.applications.densenet.preprocess_input(img)
    return tf.expand_dims(img, 0)


def run_phase3():
    global passed, failed
    start_time = time.time()
    print("=" * 75)
    print("PHASE 3: UNCERTAINTY ESTIMATION & EXPLANATION RELIABILITY VALIDATION")
    print("=" * 75)

    # ================================================================
    # 0. CHECKPOINT INTEGRITY
    # ================================================================
    print("\n" + "=" * 75)
    print("SECTION 0: CHECKPOINT INTEGRITY")
    print("=" * 75)
    actual_hash = sha256_file(MODEL_PATH)
    record("Checkpoint SHA-256 unchanged",
           actual_hash == EXPECTED_SHA256,
           f"Expected={EXPECTED_SHA256[:16]}..., Got={actual_hash[:16]}...")

    # ================================================================
    # 1. CONFIGURATION INSPECTION
    # ================================================================
    print("\n" + "=" * 75)
    print("SECTION 1: CONFIGURATION INSPECTION")
    print("=" * 75)
    print(f"  MC_DROPOUT_PASSES       = {MC_DROPOUT_PASSES}")
    print(f"  CONFIDENCE_THRESHOLD    = {CONFIDENCE_THRESHOLD}")
    print(f"  RELIABILITY_THRESHOLD   = {RELIABILITY_THRESHOLD}")
    print(f"  RELIABILITY_WEIGHT_ENTROPY  = {RELIABILITY_WEIGHT_ENTROPY}")
    print(f"  RELIABILITY_WEIGHT_VARIANCE = {RELIABILITY_WEIGHT_VARIANCE}")
    print(f"  NUM_CLASSES             = {NUM_CLASSES}")
    print(f"  IMG_SIZE                = {IMG_SIZE}")

    record("MC_DROPOUT_PASSES == 5", MC_DROPOUT_PASSES == 5)
    record("CONFIDENCE_THRESHOLD == 0.60", CONFIDENCE_THRESHOLD == 0.60)
    record("RELIABILITY_THRESHOLD == 0.50", RELIABILITY_THRESHOLD == 0.50)
    record("Weights sum to 1.0",
           abs(RELIABILITY_WEIGHT_ENTROPY + RELIABILITY_WEIGHT_VARIANCE - 1.0) < 1e-9)

    # ================================================================
    # 2. RELIABILITY MATHEMATICS UNIT TESTS
    # ================================================================
    print("\n" + "=" * 75)
    print("SECTION 2: RELIABILITY MATHEMATICS UNIT TESTS")
    print("=" * 75)

    # 2a. calculate_expected_saliency
    print("\n--- 2a: calculate_expected_saliency ---")
    cams_uniform = [np.ones((320, 320), dtype=np.float32) * 0.5 for _ in range(5)]
    exp = calculate_expected_saliency(cams_uniform)
    record("Expected saliency shape", exp.shape == (320, 320), f"shape={exp.shape}")
    record("Expected saliency range [0,1]",
           0.0 <= exp.min() <= exp.max() <= 1.0,
           f"min={exp.min():.4f}, max={exp.max():.4f}")

    # Zero-input case
    cams_zero = [np.zeros((320, 320), dtype=np.float32) for _ in range(5)]
    exp_zero = calculate_expected_saliency(cams_zero)
    record("Zero-input saliency returns valid array",
           np.all(np.isfinite(exp_zero)) and exp_zero.shape == (320, 320),
           f"min={exp_zero.min():.4f}, max={exp_zero.max():.4f}")

    # 2b. calculate_saliency_entropy
    print("\n--- 2b: calculate_saliency_entropy ---")

    # Uniform map → max entropy → normalized ≈ 1.0
    uniform_map = np.ones((320, 320), dtype=np.float32)
    ent_uniform = calculate_saliency_entropy(uniform_map)
    record("Uniform map entropy ≈ 1.0", abs(ent_uniform - 1.0) < 0.01,
           f"entropy={ent_uniform:.6f}")

    # Point-concentrated map → low entropy
    point_map = np.zeros((320, 320), dtype=np.float32)
    point_map[160, 160] = 1.0
    ent_point = calculate_saliency_entropy(point_map)
    record("Point-concentrated entropy < 0.05", ent_point < 0.05,
           f"entropy={ent_point:.6f}")

    # Entropy is in [0, 1]
    record("Uniform entropy in [0,1]", 0.0 <= ent_uniform <= 1.0)
    record("Point entropy in [0,1]", 0.0 <= ent_point <= 1.0)

    # Zero map (edge case)
    zero_map = np.zeros((320, 320), dtype=np.float32)
    ent_zero = calculate_saliency_entropy(zero_map)
    record("Zero-map entropy is finite and in [0,1]",
           np.isfinite(ent_zero) and 0.0 <= ent_zero <= 1.0,
           f"entropy={ent_zero:.6f}")

    # NaN/Inf input safety
    nan_map = np.full((320, 320), np.nan, dtype=np.float32)
    try:
        ent_nan = calculate_saliency_entropy(nan_map)
        is_finite = np.isfinite(ent_nan)
        record("NaN-map entropy returns finite", is_finite, f"entropy={ent_nan}")
    except Exception as e:
        record("NaN-map entropy raises or returns finite", True, f"Exception: {e}")

    # 2c. calculate_saliency_variance
    print("\n--- 2c: calculate_saliency_variance ---")

    # Identical CAMs → zero variance
    identical_cams = [np.ones((320, 320), dtype=np.float32) * 0.7 for _ in range(5)]
    var_ident, var_map_ident = calculate_saliency_variance(identical_cams)
    record("Identical CAMs → variance ≈ 0", var_ident < 1e-6,
           f"variance={var_ident:.8f}")
    record("Identical CAMs → variance map all zeros",
           np.allclose(var_map_ident, 0.0, atol=1e-8))

    # Maximum-spread CAMs → high variance
    high_var_cams = [np.zeros((320, 320), dtype=np.float32),
                     np.ones((320, 320), dtype=np.float32)] * 2 + \
                    [np.ones((320, 320), dtype=np.float32) * 0.5]
    var_high, var_map_high = calculate_saliency_variance(high_var_cams)
    record("High-spread CAMs → positive variance", var_high > 0.1,
           f"variance={var_high:.4f}")

    # Variance is non-negative and ≤ 1
    record("Variance non-negative", var_high >= 0.0)
    record("Variance ≤ 1.0", var_high <= 1.0, f"variance={var_high:.4f}")

    # 2d. calculate_reliability_score
    print("\n--- 2d: calculate_reliability_score ---")

    # Perfect: entropy=0, variance=0 → score=1.0
    score_perfect = calculate_reliability_score(0.0, 0.0)
    record("Perfect reliability (ent=0, var=0) = 1.0",
           abs(score_perfect - 1.0) < 1e-9, f"score={score_perfect:.6f}")

    # Worst: entropy=1, variance=1 → score=0.0
    score_worst = calculate_reliability_score(1.0, 1.0)
    record("Worst reliability (ent=1, var=1) = 0.0",
           abs(score_worst - 0.0) < 1e-9, f"score={score_worst:.6f}")

    # Mid-range
    score_mid = calculate_reliability_score(0.5, 0.5)
    record("Mid reliability (ent=0.5, var=0.5) = 0.5",
           abs(score_mid - 0.5) < 1e-9, f"score={score_mid:.6f}")

    # NaN handling
    score_nan = calculate_reliability_score(float('nan'), 0.5)
    record("NaN entropy → reliability = 0.0",
           score_nan == 0.0, f"score={score_nan}")

    # Score always in [0, 1]
    for ent_v in [0.0, 0.3, 0.5, 0.7, 1.0]:
        for var_v in [0.0, 0.3, 0.5, 0.7, 1.0]:
            s = calculate_reliability_score(ent_v, var_v)
            if not (0.0 <= s <= 1.0):
                record(f"Score in [0,1] for ent={ent_v}, var={var_v}", False, f"score={s}")
                break
    else:
        record("Score always in [0,1] for 25 input combinations", True)

    # ================================================================
    # 3. ACCEPT / ABSTAIN UNIT TESTS
    # ================================================================
    print("\n" + "=" * 75)
    print("SECTION 3: ACCEPT / ABSTAIN UNIT TESTS")
    print("=" * 75)

    conf_t = CONFIDENCE_THRESHOLD  # 0.60
    rel_t = RELIABILITY_THRESHOLD  # 0.50

    # Case A: High confidence + high reliability → ACCEPT
    dec_a, reason_a = make_abstention_decision(0.85, 0.75, conf_t, rel_t)
    record("Case A: High conf + high rel → ACCEPT",
           dec_a == "ACCEPT", f"decision={dec_a}, reason={reason_a}")

    # Case B: Low confidence + high reliability → ABSTAIN
    dec_b, reason_b = make_abstention_decision(0.30, 0.75, conf_t, rel_t)
    record("Case B: Low conf + high rel → ABSTAIN",
           dec_b == "ABSTAIN", f"decision={dec_b}, reason={reason_b}")
    record("Case B: Reason mentions confidence",
           "confidence" in reason_b.lower(), f"reason={reason_b}")

    # Case C: High confidence + low reliability → ABSTAIN
    dec_c, reason_c = make_abstention_decision(0.85, 0.20, conf_t, rel_t)
    record("Case C: High conf + low rel → ABSTAIN",
           dec_c == "ABSTAIN", f"decision={dec_c}, reason={reason_c}")
    record("Case C: Reason mentions reliability",
           "reliability" in reason_c.lower() or "unreliable" in reason_c.lower(),
           f"reason={reason_c}")

    # Case D: Low confidence + low reliability → ABSTAIN
    dec_d, reason_d = make_abstention_decision(0.20, 0.20, conf_t, rel_t)
    record("Case D: Low conf + low rel → ABSTAIN",
           dec_d == "ABSTAIN", f"decision={dec_d}, reason={reason_d}")

    # Case E: Exactly at thresholds
    # confidence == conf_t (0.60) and reliability == rel_t (0.50)
    # The code uses `<`, so exactly-at means NOT less-than → passes through
    dec_e, reason_e = make_abstention_decision(conf_t, rel_t, conf_t, rel_t)
    record("Case E: Exactly at thresholds → ACCEPT",
           dec_e == "ACCEPT", f"decision={dec_e}, reason={reason_e}")

    # Edge: conf just below threshold
    dec_f, reason_f = make_abstention_decision(conf_t - 0.001, 0.90, conf_t, rel_t)
    record("Case F: conf=0.599, rel=0.90 → ABSTAIN",
           dec_f == "ABSTAIN", f"decision={dec_f}")

    # Edge: rel just below threshold
    dec_g, reason_g = make_abstention_decision(0.90, rel_t - 0.001, conf_t, rel_t)
    record("Case G: conf=0.90, rel=0.499 → ABSTAIN",
           dec_g == "ABSTAIN", f"decision={dec_g}")

    # Save unit test summary
    unit_test_summary = {
        "confidence_threshold": conf_t,
        "reliability_threshold": rel_t,
        "cases": {
            "A_high_conf_high_rel": {"decision": dec_a, "reason": reason_a},
            "B_low_conf_high_rel":  {"decision": dec_b, "reason": reason_b},
            "C_high_conf_low_rel":  {"decision": dec_c, "reason": reason_c},
            "D_low_conf_low_rel":   {"decision": dec_d, "reason": reason_d},
            "E_exactly_at_thresh":  {"decision": dec_e, "reason": reason_e},
            "F_conf_just_below":    {"decision": dec_f, "reason": reason_f},
            "G_rel_just_below":     {"decision": dec_g, "reason": reason_g},
        }
    }
    with open(os.path.join(OUT_DIR, "accept_abstain_summary.json"), "w") as f:
        json.dump(unit_test_summary, f, indent=2)

    # ================================================================
    # 4. MODEL LOADING & DECOMPOSITION
    # ================================================================
    print("\n" + "=" * 75)
    print("SECTION 4: MODEL LOADING & GRAD-CAM DECOMPOSITION")
    print("=" * 75)

    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={'AsymmetricLoss': AsymmetricLoss},
        compile=False
    )
    record("Model loaded", model is not None)
    record("Model input shape", model.input_shape == (None, 320, 320, 3),
           f"{model.input_shape}")
    record("Model output shape", model.output_shape == (None, 14),
           f"{model.output_shape}")

    sub_densenet, head_model = build_grad_model(model)
    record("sub_densenet built", sub_densenet is not None)
    record("head_model built", head_model is not None)

    # ================================================================
    # 5. BATCHNORM FREEZING VERIFICATION
    # ================================================================
    print("\n" + "=" * 75)
    print("SECTION 5: BATCHNORM FREEZING VERIFICATION")
    print("=" * 75)

    # Capture BN moving stats before MC passes
    bn_layers = ['head_bn', 'fc_bn']
    bn_stats_before = {}
    for name in bn_layers:
        layer = head_model.get_layer(name)
        weights = layer.get_weights()
        bn_stats_before[name] = {
            'moving_mean': weights[2].copy(),
            'moving_variance': weights[3].copy()
        }

    # Run a quick MC pass to exercise the layers
    test_input = tf.random.normal((1, IMG_SIZE, IMG_SIZE, 3))
    _ = perform_mc_dropout(sub_densenet, head_model, test_input, 0, passes=3)

    # Check BN stats are identical after MC passes
    bn_unchanged = True
    for name in bn_layers:
        layer = head_model.get_layer(name)
        weights = layer.get_weights()
        mm_diff = np.max(np.abs(weights[2] - bn_stats_before[name]['moving_mean']))
        mv_diff = np.max(np.abs(weights[3] - bn_stats_before[name]['moving_variance']))
        if mm_diff > 0 or mv_diff > 0:
            bn_unchanged = False
            record(f"BN '{name}' stats unchanged after MC", False,
                   f"mean_diff={mm_diff}, var_diff={mv_diff}")
    if bn_unchanged:
        record("All BN moving statistics unchanged after MC Dropout", True)

    # ================================================================
    # 6. MC DROPOUT STOCHASTICITY VERIFICATION
    # ================================================================
    print("\n" + "=" * 75)
    print("SECTION 6: MC DROPOUT STOCHASTICITY VERIFICATION")
    print("=" * 75)

    # Load a real image for meaningful stochasticity test
    real_img_path = os.path.join(NIH_IMAGE_DIR, "00000001_000.png")
    raw = tf.io.read_file(real_img_path)
    img = tf.image.decode_png(raw, channels=3)
    img_np = tf.image.resize(img, [IMG_SIZE, IMG_SIZE]).numpy().astype(np.uint8)
    img_tensor = preprocess_image(img_np)

    mc_cams, mc_probs = perform_mc_dropout(sub_densenet, head_model, img_tensor, 1, passes=5)

    record("MC returns 5 CAMs", len(mc_cams) == 5)
    record("MC returns 5 probs", len(mc_probs) == 5)

    # Check dimensions and validity
    all_valid = True
    for i, c in enumerate(mc_cams):
        if c.shape != (IMG_SIZE, IMG_SIZE):
            record(f"MC CAM {i} shape", False, f"shape={c.shape}")
            all_valid = False
        if not np.all(np.isfinite(c)):
            record(f"MC CAM {i} finite", False, "contains NaN/Inf")
            all_valid = False
        if c.min() < 0.0 or c.max() > 1.0:
            record(f"MC CAM {i} range", False, f"min={c.min()}, max={c.max()}")
            all_valid = False
    if all_valid:
        record("All 5 MC CAMs: valid shape, finite, in [0,1]", True)

    # Stochasticity: probabilities should not be all identical
    prob_std = np.std(mc_probs)
    record("MC probs show stochastic variation (std > 0)",
           prob_std > 0, f"probs={[f'{p:.4f}' for p in mc_probs]}, std={prob_std:.6f}")

    # CAMs should show spatial variation between passes
    cam_diffs = []
    for i in range(len(mc_cams) - 1):
        cam_diffs.append(np.max(np.abs(mc_cams[i] - mc_cams[i + 1])))
    max_cam_diff = max(cam_diffs)
    record("MC CAMs show spatial stochastic variation",
           max_cam_diff > 0, f"max_pairwise_diff={max_cam_diff:.6f}")

    prob_mean = float(np.mean(mc_probs))
    prob_std_val = float(prob_std)
    print(f"  MC Probabilities: {[f'{p:.4f}' for p in mc_probs]}")
    print(f"  Mean: {prob_mean:.4f}, Std: {prob_std_val:.6f}")

    # ================================================================
    # 7. END-TO-END RELIABILITY PIPELINE ON REAL IMAGES
    # ================================================================
    print("\n" + "=" * 75)
    print("SECTION 7: REAL NIH IMAGE RELIABILITY PIPELINE (14 IMAGES)")
    print("=" * 75)

    # Select 14 distinct images (one per intended disease class)
    # We use the first 14 unique patient images available
    sample_images = []
    seen_patients = set()
    all_files = sorted(os.listdir(NIH_IMAGE_DIR))
    for fname in all_files:
        if not fname.endswith('.png'):
            continue
        patient_id = fname.split('_')[0]
        if patient_id not in seen_patients:
            seen_patients.add(patient_id)
            sample_images.append(fname)
        if len(sample_images) >= 14:
            break

    actual_sample_count = len(sample_images)
    print(f"  Selected {actual_sample_count} unique-patient images for evaluation.")
    record("At least 14 real images selected", actual_sample_count >= 14,
           f"count={actual_sample_count}")

    csv_rows = []
    csv_header = [
        "image_id", "target_disease", "mean_probability", "prediction_std",
        "saliency_entropy", "saliency_variance", "reliability_score",
        "decision", "decision_reason"
    ]

    for img_idx, fname in enumerate(sample_images):
        disease_idx = img_idx % NUM_CLASSES
        disease_name = CLASSES[disease_idx]

        img_path = os.path.join(NIH_IMAGE_DIR, fname)
        raw = tf.io.read_file(img_path)
        img = tf.image.decode_png(raw, channels=3)
        img_np = tf.image.resize(img, [IMG_SIZE, IMG_SIZE]).numpy().astype(np.uint8)
        img_t = preprocess_image(img_np)

        mc_c, mc_p = perform_mc_dropout(sub_densenet, head_model, img_t, disease_idx, passes=5)

        mean_prob = float(np.mean(mc_p))
        pred_std = float(np.std(mc_p))

        exp_cam = calculate_expected_saliency(mc_c)
        entropy = calculate_saliency_entropy(exp_cam)
        variance, var_map = calculate_saliency_variance(mc_c)
        rel_score = calculate_reliability_score(entropy, variance,
                                                 RELIABILITY_WEIGHT_ENTROPY,
                                                 RELIABILITY_WEIGHT_VARIANCE)
        decision, reason = make_abstention_decision(mean_prob, rel_score,
                                                     CONFIDENCE_THRESHOLD,
                                                     RELIABILITY_THRESHOLD)

        csv_rows.append([
            fname, disease_name, f"{mean_prob:.6f}", f"{pred_std:.6f}",
            f"{entropy:.6f}", f"{variance:.6f}", f"{rel_score:.6f}",
            decision, reason
        ])

        print(f"  [{img_idx+1:>2}/{actual_sample_count}] {fname} → "
              f"{disease_name}: prob={mean_prob:.4f}±{pred_std:.4f}, "
              f"ent={entropy:.4f}, var={variance:.4f}, rel={rel_score:.4f}, "
              f"dec={decision}")

        # Validity assertions for each image
        assert np.isfinite(entropy) and 0.0 <= entropy <= 1.0
        assert np.isfinite(variance) and 0.0 <= variance <= 1.0
        assert np.isfinite(rel_score) and 0.0 <= rel_score <= 1.0
        assert decision in ("ACCEPT", "ABSTAIN")

    record("All 14 images processed without errors", True)

    # Save CSV
    csv_path = os.path.join(OUT_DIR, "reliability_metrics.csv")
    with open(csv_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(csv_header)
        w.writerows(csv_rows)
    record("reliability_metrics.csv saved", os.path.exists(csv_path))

    # ================================================================
    # 8. GENERATE RELIABILITY EXAMPLE FIGURE
    # ================================================================
    print("\n" + "=" * 75)
    print("SECTION 8: GENERATE RELIABILITY EXAMPLE FIGURE")
    print("=" * 75)

    # Use the first sample image for the visual example
    example_fname = sample_images[0]
    example_path = os.path.join(NIH_IMAGE_DIR, example_fname)
    raw = tf.io.read_file(example_path)
    img = tf.image.decode_png(raw, channels=3)
    img_np = tf.image.resize(img, [IMG_SIZE, IMG_SIZE]).numpy().astype(np.uint8)
    img_t = preprocess_image(img_np)

    # Run for Cardiomegaly (index 1) as the showcase disease
    mc_c, mc_p = perform_mc_dropout(sub_densenet, head_model, img_t, 1, passes=5)
    exp_cam = calculate_expected_saliency(mc_c)
    entropy = calculate_saliency_entropy(exp_cam)
    variance, var_map = calculate_saliency_variance(mc_c)
    rel_score = calculate_reliability_score(entropy, variance)
    mean_prob = float(np.mean(mc_p))
    decision, reason = make_abstention_decision(mean_prob, rel_score,
                                                 CONFIDENCE_THRESHOLD,
                                                 RELIABILITY_THRESHOLD)

    overlay = overlay_gradcam(img_np, exp_cam, alpha=0.4)
    vmax = var_map.max()
    vis_var = var_map / vmax if vmax > 1e-8 else var_map

    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # Row 1: Original, Grad-CAM, Overlay
    axes[0, 0].imshow(img_np)
    axes[0, 0].set_title("Original Radiograph", fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(exp_cam, cmap='jet')
    axes[0, 1].set_title(f"Expected Saliency Map\nCardiomegaly Prob: {mean_prob:.2%}",
                          fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')

    axes[0, 2].imshow(overlay)
    axes[0, 2].set_title(f"Saliency Overlay\nDecision: {decision}", fontsize=12, fontweight='bold')
    axes[0, 2].axis('off')

    # Row 2: Variance map, MC pass comparison, Metrics text
    axes[1, 0].imshow(vis_var, cmap='hot')
    axes[1, 0].set_title(f"Spatial Saliency Variance\nVariance: {variance:.4f}",
                          fontsize=12, fontweight='bold')
    axes[1, 0].axis('off')

    # Show individual MC pass CAMs as a strip
    mc_strip = np.concatenate(mc_c[:3], axis=1)  # 3 passes side by side
    axes[1, 1].imshow(mc_strip, cmap='jet', aspect='auto')
    axes[1, 1].set_title(f"3 of 5 MC Dropout Saliency Passes\nStd(prob): {np.std(mc_p):.4f}",
                          fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')

    # Metrics summary panel
    metrics_text = (
        f"Target Disease: Cardiomegaly\n"
        f"MC Passes: {MC_DROPOUT_PASSES}\n"
        f"Mean Probability: {mean_prob:.4f}\n"
        f"Prediction Std: {np.std(mc_p):.4f}\n"
        f"Saliency Entropy: {entropy:.4f}\n"
        f"Saliency Variance: {variance:.4f}\n"
        f"Reliability Score: {rel_score:.4f}\n"
        f"Conf Threshold: {CONFIDENCE_THRESHOLD}\n"
        f"Rel Threshold: {RELIABILITY_THRESHOLD}\n"
        f"Decision: {decision}\n"
        f"Reason: {reason}"
    )
    axes[1, 2].text(0.05, 0.95, metrics_text, transform=axes[1, 2].transAxes,
                     fontsize=11, verticalalignment='top', fontfamily='monospace',
                     bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    axes[1, 2].set_title("Reliability Metrics Summary", fontsize=12, fontweight='bold')
    axes[1, 2].axis('off')

    plt.suptitle("Phase 3: Explanation Reliability Validation — Real NIH Radiograph",
                 fontsize=14, fontweight='bold', y=0.98)
    plt.tight_layout()
    fig_path = os.path.join(OUT_DIR, "reliability_example.png")
    plt.savefig(fig_path, dpi=200, bbox_inches='tight')
    plt.close()
    record("reliability_example.png saved", os.path.exists(fig_path))

    # ================================================================
    # 9. GRAD-CAM REGRESSION CHECK
    # ================================================================
    print("\n" + "=" * 75)
    print("SECTION 9: GRAD-CAM REGRESSION CHECK")
    print("=" * 75)

    cam_test = get_gradcam(sub_densenet, head_model, img_t, 0)
    record("get_gradcam still works (Atelectasis)",
           cam_test is not None and cam_test.shape == (IMG_SIZE, IMG_SIZE),
           f"shape={cam_test.shape}, range=[{cam_test.min():.3f}, {cam_test.max():.3f}]")
    record("Heatmap finite", np.all(np.isfinite(cam_test)))

    # ================================================================
    # 10. SAVE SUMMARIES
    # ================================================================
    print("\n" + "=" * 75)
    print("SECTION 10: SAVE SUMMARIES")
    print("=" * 75)

    elapsed = time.time() - start_time

    uncertainty_summary = {
        "mc_dropout_passes": MC_DROPOUT_PASSES,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "reliability_threshold": RELIABILITY_THRESHOLD,
        "weight_entropy": RELIABILITY_WEIGHT_ENTROPY,
        "weight_variance": RELIABILITY_WEIGHT_VARIANCE,
        "checkpoint_sha256": actual_hash,
        "checkpoint_integrity": actual_hash == EXPECTED_SHA256,
        "real_images_evaluated": actual_sample_count,
        "batchnorm_stats_unchanged": bn_unchanged,
        "mc_prob_std_nonzero": prob_std > 0,
        "mc_cam_spatial_variation": max_cam_diff > 0,
        "tests_passed": passed,
        "tests_failed": failed,
        "elapsed_seconds": round(elapsed, 1),
        "formula": {
            "reliability_score": "Score = W_entropy * (1 - normalized_entropy) + W_variance * (1 - normalized_variance)",
            "entropy": "H = -sum(p_i * log(p_i)) / log(N), where p_i = saliency_i / sum(saliency)",
            "variance": "V = mean(pixel_variance_across_MC_passes) / 0.25",
            "abstention": "ABSTAIN if confidence < conf_thresh OR reliability < rel_thresh"
        },
        "disclaimer": "The Explanation Reliability Score is an empirical heuristic measuring saliency map stability across stochastic forward passes. It does NOT constitute proof of explanation correctness, clinical diagnostic accuracy, or medical safety."
    }
    with open(os.path.join(OUT_DIR, "uncertainty_summary.json"), "w") as f:
        json.dump(uncertainty_summary, f, indent=2)

    # Save test log as the report
    report_lines = [
        "# Phase 3: Explanation Reliability Validation Report",
        "",
        f"**Generated:** {time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"**Checkpoint:** `{MODEL_PATH}`",
        f"**Checkpoint SHA-256:** `{actual_hash}`",
        f"**Elapsed Time:** {elapsed:.1f}s",
        "",
        "## Configuration",
        f"- MC Dropout Passes: {MC_DROPOUT_PASSES}",
        f"- Confidence Threshold: {CONFIDENCE_THRESHOLD}",
        f"- Reliability Threshold: {RELIABILITY_THRESHOLD}",
        f"- Entropy Weight: {RELIABILITY_WEIGHT_ENTROPY}",
        f"- Variance Weight: {RELIABILITY_WEIGHT_VARIANCE}",
        "",
        "## Test Results",
        "",
        f"**Passed: {passed} | Failed: {failed}**",
        "",
        "| # | Test | Status | Detail |",
        "|---|------|--------|--------|",
    ]
    for i, t in enumerate(test_log, 1):
        detail = t['detail'].replace('|', '\\|') if t['detail'] else ''
        report_lines.append(f"| {i} | {t['test']} | {t['status']} | {detail} |")

    report_lines += [
        "",
        "## Mathematical Verification Summary",
        "",
        "### Entropy",
        "- Shannon entropy of the flattened saliency map treated as a spatial probability distribution.",
        "- Normalized by log(N) where N = H × W = 320 × 320 = 102,400 pixels.",
        "- Uniform saliency → entropy ≈ 1.0 (maximally diffuse).",
        "- Point-concentrated saliency → entropy ≈ 0.0 (highly focused).",
        "- Zero/NaN maps handled via fallback to uniform distribution.",
        "",
        "### Variance",
        "- Point-wise variance across MC Dropout saliency passes.",
        "- Normalized by theoretical maximum variance of 0.25 (for [0,1] bounded values).",
        "- Identical passes → variance = 0 (perfectly stable).",
        "- Wildly varying passes → high variance (unstable explanations).",
        "",
        "### Reliability Score",
        "- `Score = 0.5 × (1 - entropy) + 0.5 × (1 - variance)`",
        "- Low entropy (focused) + low variance (stable) → high reliability.",
        "- High entropy (diffuse) + high variance (unstable) → low reliability.",
        "- Bounded in [0.0, 1.0] by construction (clipped).",
        "",
        "### ACCEPT / ABSTAIN Gate",
        "- Uses strict `<` comparisons against configured thresholds.",
        "- Confidence checked first; if below threshold → ABSTAIN regardless of reliability.",
        "- If confidence passes, reliability checked; if below threshold → ABSTAIN.",
        "- Both pass → ACCEPT.",
        "",
        "## Disclaimer",
        "",
        "> The Explanation Reliability Score is an **empirical heuristic** measuring",
        "> saliency map stability across stochastic forward passes. It does NOT",
        "> constitute proof of explanation correctness, clinical diagnostic accuracy,",
        "> or medical safety. This system is a research prototype, not a certified",
        "> medical device.",
    ]

    report_path = os.path.join(OUT_DIR, "reliability_test_report.md")
    with open(report_path, 'w') as f:
        f.write('\n'.join(report_lines))
    record("reliability_test_report.md saved", os.path.exists(report_path))

    # ================================================================
    # FINAL SUMMARY
    # ================================================================
    print("\n" + "=" * 75)
    print(f"PHASE 3 COMPLETE: {passed} PASSED, {failed} FAILED")
    print(f"Elapsed: {elapsed:.1f}s")
    print("=" * 75)
    if failed > 0:
        print("⚠ FAILURES DETECTED — review test log above.")
    else:
        print("✓ ALL TESTS PASSED.")


if __name__ == '__main__':
    run_phase3()
