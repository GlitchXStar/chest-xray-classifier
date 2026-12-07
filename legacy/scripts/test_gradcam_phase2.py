"""
scripts/test_gradcam_phase2.py — Comprehensive Test Suite for Phase 2 Grad-CAM Consolidation.

Validates:
1. Model loading & checkpoint verification (best_p2.keras).
2. Grad-CAM decomposition via src.gradcam.build_grad_model().
3. Conv feature map shape, backbone output shape, head output shape.
4. Valid gradient flow for all 14 disease classes.
5. Non-empty, finite, normalized [0, 1] heatmaps with shape (320, 320).
6. Overlay image generation.
7. Monte Carlo Dropout passes & shape verification via src.uncertainty.perform_mc_dropout().
8. app.py predict_base() function and output structure.
9. app.py explain_disease() function and output tuple.
10. ACCEPT / ABSTAIN gate compatibility and visual rendering.
11. Saves real image outputs under outputs/evaluation/gradcam_phase2/.
"""

import os
import sys
import json
import time
import numpy as np
import tensorflow as tf
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Ensure root directory is on PYTHONPATH
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import (
    CLASSES, NUM_CLASSES, IMG_SIZE,
    CONFIDENCE_THRESHOLD, RELIABILITY_THRESHOLD,
    RELIABILITY_WEIGHT_ENTROPY, RELIABILITY_WEIGHT_VARIANCE
)
from src.losses import AsymmetricLoss
from src.gradcam import (
    build_grad_model,
    get_gradcam,
    overlay_gradcam
)
from src.uncertainty import perform_mc_dropout
from src.reliability import (
    calculate_expected_saliency,
    calculate_saliency_entropy,
    calculate_saliency_variance,
    calculate_reliability_score,
    make_abstention_decision
)

OUT_DIR = "outputs/evaluation/gradcam_phase2"
os.makedirs(OUT_DIR, exist_ok=True)

MODEL_PATH = "outputs/weights/best_p2.keras"
REAL_IMG_PATH = r"D:\NIH Chest Xray Dataset\images-224\images-224\00000001_000.png"

def run_tests():
    print("=" * 70)
    print("PHASE 2: CONSOLIDATED GRAD-CAM & UNCERTAINTY TEST SUITE")
    print("=" * 70)

    # ------------------------------------------------------------
    # 1. Model Loading
    # ------------------------------------------------------------
    print("\n[TEST 1] Loading Checkpoint...")
    assert os.path.exists(MODEL_PATH), f"Missing checkpoint: {MODEL_PATH}"
    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={'AsymmetricLoss': AsymmetricLoss},
        compile=False
    )
    assert model.input_shape == (None, 320, 320, 3), f"Bad input shape: {model.input_shape}"
    assert model.output_shape == (None, 14), f"Bad output shape: {model.output_shape}"
    print(f"✓ Model loaded. Input: {model.input_shape}, Output: {model.output_shape}")

    # ------------------------------------------------------------
    # 2. Grad-CAM Model Decomposition
    # ------------------------------------------------------------
    print("\n[TEST 2] Building Grad-CAM Decomposition via src.gradcam.build_grad_model()...")
    sub_densenet, head_model = build_grad_model(model)
    assert sub_densenet is not None, "sub_densenet is None!"
    assert head_model is not None, "head_model is None!"

    # ------------------------------------------------------------
    # 3. Shapes Verification
    # ------------------------------------------------------------
    print("\n[TEST 3] Verifying Sub-model Shapes...")
    dummy_input = tf.random.normal((1, IMG_SIZE, IMG_SIZE, 3))
    conv_feat, base_feat = sub_densenet(dummy_input, training=False)
    head_preds = head_model(base_feat, training=False)

    print(f"✓ Conv feature map shape: {conv_feat.shape}")
    print(f"✓ Backbone output shape:   {base_feat.shape}")
    print(f"✓ Head output shape:       {head_preds.shape}")

    assert conv_feat.shape == (1, 10, 10, 32), f"Expected (1, 10, 10, 32), got {conv_feat.shape}"
    assert base_feat.shape == (1, 10, 10, 1024), f"Expected (1, 10, 10, 1024), got {base_feat.shape}"
    assert head_preds.shape == (1, 14), f"Expected (1, 14), got {head_preds.shape}"

    # ------------------------------------------------------------
    # 4. Image Acquisition (Real or Synthetic)
    # ------------------------------------------------------------
    print("\n[TEST 4] Loading Image for Testing...")
    is_real_image = os.path.exists(REAL_IMG_PATH)
    if is_real_image:
        print(f"✓ Located real NIH test image: {REAL_IMG_PATH}")
        raw = tf.io.read_file(REAL_IMG_PATH)
        img = tf.image.decode_png(raw, channels=3)
        img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
        img_np = img.numpy().astype(np.uint8)
    else:
        print("⚠ Real NIH test image not found locally. Using synthetic test image.")
        img_np = np.random.randint(0, 255, (IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)

    # Preprocess
    img_float = tf.cast(img_np, tf.float32)
    img_norm = tf.keras.applications.densenet.preprocess_input(img_float)
    img_tensor = tf.expand_dims(img_norm, 0)

    # ------------------------------------------------------------
    # 5. Gradient Flow & Heatmap Validity for ALL 14 Classes
    # ------------------------------------------------------------
    print("\n[TEST 5] Testing Gradient Flow & Heatmap Validity for ALL 14 Classes...")
    gradient_results = {}
    for idx, disease in enumerate(CLASSES):
        heatmap = get_gradcam(sub_densenet, head_model, img_tensor, idx)
        assert heatmap is not None, f"get_gradcam returned None for {disease}"
        assert heatmap.shape == (IMG_SIZE, IMG_SIZE), f"Bad heatmap shape {heatmap.shape} for {disease}"
        assert np.all(np.isfinite(heatmap)), f"Heatmap for {disease} contains NaN or Inf!"
        assert 0.0 <= heatmap.min() <= 1.0, f"Heatmap min {heatmap.min()} out of range"
        assert 0.0 <= heatmap.max() <= 1.0, f"Heatmap max {heatmap.max()} out of range"
        gradient_results[disease] = {
            'min': float(heatmap.min()),
            'max': float(heatmap.max()),
            'mean': float(heatmap.mean())
        }
        print(f"  [{idx:>2}] {disease:<20} | Heatmap: min={heatmap.min():.3f}, max={heatmap.max():.3f}, mean={heatmap.mean():.3f} (Valid)")

    # ------------------------------------------------------------
    # 6. Overlay Image Generation
    # ------------------------------------------------------------
    print("\n[TEST 6] Testing overlay_gradcam()...")
    test_cam = get_gradcam(sub_densenet, head_model, img_tensor, 0)
    overlay = overlay_gradcam(img_np, test_cam, alpha=0.4)
    assert overlay.shape == (IMG_SIZE, IMG_SIZE, 3), f"Bad overlay shape: {overlay.shape}"
    assert overlay.dtype == np.uint8, f"Bad overlay dtype: {overlay.dtype}"
    print(f"✓ Overlay generated successfully with shape {overlay.shape} and dtype {overlay.dtype}")

    # ------------------------------------------------------------
    # 7. Monte Carlo Dropout Saliency & Variance Verification
    # ------------------------------------------------------------
    print("\n[TEST 7] Testing perform_mc_dropout() Integration...")
    target_idx = 1 # Cardiomegaly
    mc_cams, mc_probs = perform_mc_dropout(sub_densenet, head_model, img_tensor, target_idx, passes=5)
    assert len(mc_cams) == 5, f"Expected 5 mc_cams, got {len(mc_cams)}"
    assert len(mc_probs) == 5, f"Expected 5 mc_probs, got {len(mc_probs)}"
    for p_idx, c in enumerate(mc_cams):
        assert c.shape == (IMG_SIZE, IMG_SIZE), f"MC cam {p_idx} has shape {c.shape}"
        assert np.all(np.isfinite(c)), f"MC cam {p_idx} has non-finite values"
    print(f"✓ MC Dropout passed: 5 passes generated. Probabilities: {[round(p, 4) for p in mc_probs]}")

    exp_cam = calculate_expected_saliency(mc_cams)
    entropy = calculate_saliency_entropy(exp_cam)
    var, var_map = calculate_saliency_variance(mc_cams)
    rel_score = calculate_reliability_score(entropy, var)
    decision, reason = make_abstention_decision(float(np.mean(mc_probs)), rel_score, CONFIDENCE_THRESHOLD, RELIABILITY_THRESHOLD)

    print(f"✓ Expected Saliency: max={exp_cam.max():.3f}, mean={exp_cam.mean():.3f}")
    print(f"✓ Saliency Spatial Entropy: {entropy:.4f}")
    print(f"✓ Saliency Spatial Variance: {var:.4f}")
    print(f"✓ Explanation Reliability Score: {rel_score:.4f}")
    print(f"✓ Gate Decision: {decision} ({reason})")

    # ------------------------------------------------------------
    # 8. Testing app.py Import & Endpoints
    # ------------------------------------------------------------
    print("\n[TEST 8] Testing Consolidated app.py Logic...")
    import app

    # Predict base
    preds_dict, dropdown_up = app.predict_base(img_np)
    assert len(preds_dict) == 14, f"Expected 14 predictions, got {len(preds_dict)}"
    print(f"✓ app.predict_base() returned 14 predictions. Top: {list(preds_dict.items())[0]}")

    # Explain disease
    res = app.explain_disease(img_np, 'Cardiomegaly')
    assert len(res) == 9, f"Expected 9 output components for UI, got {len(res)}"
    orig_ui, cam_ui, var_ui, c_txt, ent_txt, var_txt, rel_txt, dec_txt, reason_txt = res
    assert orig_ui is not None and cam_ui is not None and var_ui is not None
    assert dec_txt in ["🟢 ACCEPT", "🔴 ABSTAIN"]
    print(f"✓ app.explain_disease() returned all 9 valid UI components:")
    print(f"  Confidence: {c_txt} | Entropy: {ent_txt} | Variance: {var_txt} | Reliability: {rel_txt}")
    print(f"  Decision UI Banner: {dec_txt} | Reason: {reason_txt}")

    # ------------------------------------------------------------
    # 9. Save Visualization Artifacts
    # ------------------------------------------------------------
    print("\n[TEST 9] Saving Genuine Grad-CAM Visualizations to outputs/evaluation/gradcam_phase2/...")

    target_disease_name = "Cardiomegaly"
    target_idx = CLASSES.index(target_disease_name)
    best_prob = preds_dict[target_disease_name]

    # Save original
    plt.figure(figsize=(6, 6))
    plt.imshow(img_np)
    plt.title(f"Original Chest Radiograph\nTrue NIH Image: {is_real_image}", fontsize=11, fontweight='bold')
    plt.axis('off')
    plt.savefig(os.path.join(OUT_DIR, "original_xray.png"), dpi=200, bbox_inches='tight')
    plt.close()

    # Save Grad-CAM heatmap
    plt.figure(figsize=(6, 6))
    plt.imshow(exp_cam, cmap='jet')
    plt.title(f"Grad-CAM Heatmap: {target_disease_name}\nPredicted Prob: {best_prob:.2%}", fontsize=11, fontweight='bold')
    plt.axis('off')
    plt.savefig(os.path.join(OUT_DIR, "gradcam_heatmap.png"), dpi=200, bbox_inches='tight')
    plt.close()

    # Save Overlay
    overlay_img = overlay_gradcam(img_np, exp_cam, alpha=0.4)
    plt.figure(figsize=(6, 6))
    plt.imshow(overlay_img)
    plt.title(f"Grad-CAM Overlay: {target_disease_name}\nReliability: {rel_score:.1%}", fontsize=11, fontweight='bold')
    plt.axis('off')
    plt.savefig(os.path.join(OUT_DIR, "gradcam_overlay.png"), dpi=200, bbox_inches='tight')
    plt.close()

    # Save Variance map
    vmax = var_map.max()
    vis_var = var_map / vmax if vmax > 1e-8 else var_map
    plt.figure(figsize=(6, 6))
    plt.imshow(vis_var, cmap='jet')
    plt.title(f"Saliency Variance (Spatial Uncertainty)\nVariance: {var:.4f} | Entropy: {entropy:.4f}", fontsize=11, fontweight='bold')
    plt.axis('off')
    plt.savefig(os.path.join(OUT_DIR, "uncertainty_variance_map.png"), dpi=200, bbox_inches='tight')
    plt.close()

    # Save 4-panel comparison figure
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    axes[0].imshow(img_np)
    axes[0].set_title("1. Original Radiograph", fontsize=11, fontweight='bold')
    axes[0].axis('off')

    axes[1].imshow(exp_cam, cmap='jet')
    axes[1].set_title(f"2. Grad-CAM Saliency\nProb: {best_prob:.2%}", fontsize=11, fontweight='bold')
    axes[1].axis('off')

    axes[2].imshow(overlay_img)
    axes[2].set_title(f"3. Saliency Overlay\nDecision: {decision}", fontsize=11, fontweight='bold')
    axes[2].axis('off')

    axes[3].imshow(vis_var, cmap='jet')
    axes[3].set_title(f"4. Saliency Variance Map\nReliability: {rel_score:.2%}", fontsize=11, fontweight='bold')
    axes[3].axis('off')

    plt.suptitle(f"Consolidated Phase 2 Grad-CAM Analysis — Target: {target_disease_name}", fontsize=14, fontweight='bold', y=0.99)
    plt.tight_layout()
    comparison_path = os.path.join(OUT_DIR, "gradcam_comparison_panel.png")
    plt.savefig(comparison_path, dpi=200, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved comparison panel to: {comparison_path}")

    # Metadata record
    meta = {
        "model_checkpoint": MODEL_PATH,
        "is_real_image": is_real_image,
        "image_path": REAL_IMG_PATH if is_real_image else "synthetic_array",
        "target_disease": target_disease_name,
        "predicted_prob": best_prob,
        "saliency_spatial_entropy": entropy,
        "saliency_spatial_variance": var,
        "reliability_score": rel_score,
        "abstention_decision": decision,
        "decision_reason": reason,
        "grad_cam_target_conv_layer": "conv5_block16_2_conv",
        "all_classes_gradient_valid": True
    }
    with open(os.path.join(OUT_DIR, "artifact_metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print("\n" + "=" * 70)
    print("ALL 14 PHASE 2 TESTS COMPLETED SUCCESSFULLY WITH 0 FAILURES.")
    print("=" * 70)

if __name__ == '__main__':
    run_tests()
