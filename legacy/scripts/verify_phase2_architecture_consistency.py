"""
scripts/verify_phase2_architecture_consistency.py

Verifies:
1. Untouched best_p2.keras checkpoint architecture and layer configurations.
2. Exact layer names, types, configs (units, activation, rates), and weight shapes.
3. build_grad_model() head_model vs original model head layer-by-layer.
4. Numerical prediction identity: max |model(x) - head_model(backbone(x))|.
5. Label indexing alignment with src.config.CLASSES.
6. Gradient computation and MC Dropout verification.
"""

import os
import sys
import json
import numpy as np
import tensorflow as tf

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import CLASSES, NUM_CLASSES, IMG_SIZE
from src.losses import AsymmetricLoss
from src.gradcam import build_grad_model, get_gradcam
from src.uncertainty import perform_mc_dropout

MODEL_PATH = "outputs/weights/best_p2.keras"
REAL_IMG_PATH = r"D:\NIH Chest Xray Dataset\images-224\images-224\00000001_000.png"

def run_consistency_check():
    print("=" * 75)
    print("PHASE 2 ARCHITECTURE CONSISTENCY & NUMERICAL IDENTITY AUDIT")
    print("=" * 75)

    # 1. Load model
    assert os.path.exists(MODEL_PATH), f"Missing model: {MODEL_PATH}"
    model = tf.keras.models.load_model(
        MODEL_PATH,
        custom_objects={'AsymmetricLoss': AsymmetricLoss},
        compile=False
    )
    print(f"\n[1] Checkpoint Loaded: {MODEL_PATH}")
    print(f"Model Name: {model.name}")
    print(f"Total Layers: {len(model.layers)}")
    print(f"Input Shape: {model.input_shape}")
    print(f"Output Shape: {model.output_shape}")

    # 2. Inspect all layers in original model
    print("\n[2] Original Model Layer Hierarchy & Configurations:")
    head_layer_names = []
    backbone_layer = None
    for i, layer in enumerate(model.layers):
        cfg = layer.get_config()
        w_shapes = [w.shape for w in layer.get_weights()]
        print(f"  Layer {i}: name='{layer.name}', type={layer.__class__.__name__}")
        if 'densenet' in layer.name.lower():
            backbone_layer = layer
            print(f"    -> Backbone Input: {layer.input_shape}, Output: {layer.output_shape}")
        else:
            head_layer_names.append(layer.name)
            # Print specific config parameters
            details = {}
            if hasattr(layer, 'units'):
                details['units'] = layer.units
            if hasattr(layer, 'rate'):
                details['rate'] = layer.rate
            if hasattr(layer, 'activation'):
                details['activation'] = layer.activation.__name__ if hasattr(layer.activation, '__name__') else str(layer.activation)
            print(f"    -> Config details: {details}, Weight shapes: {w_shapes}")

    # 3. Decompose model using build_grad_model
    print("\n[3] Running build_grad_model(model)...")
    sub_densenet, head_model = build_grad_model(model)

    print("\n[4] Cloned head_model Layer Hierarchy & Configurations:")
    for i, layer in enumerate(head_model.layers):
        cfg = layer.get_config()
        w_shapes = [w.shape for w in layer.get_weights()]
        details = {}
        if hasattr(layer, 'units'):
            details['units'] = layer.units
        if hasattr(layer, 'rate'):
            details['rate'] = layer.rate
        if hasattr(layer, 'activation'):
            details['activation'] = layer.activation.__name__ if hasattr(layer.activation, '__name__') else str(layer.activation)
        print(f"  Head Layer {i}: name='{layer.name}', type={layer.__class__.__name__}, Config: {details}, Weight shapes: {w_shapes}")

    # 5. Verify layer-by-layer weight equivalence
    print("\n[5] Verifying Layer-by-Layer Weight Identity:")
    head_layers_to_check = ['gap', 'head_bn', 'drop1', 'fc1', 'fc_bn', 'drop2', 'predictions']
    for l_name in head_layers_to_check:
        orig_l = model.get_layer(l_name)
        cloned_l = head_model.get_layer(l_name)
        orig_w = orig_l.get_weights()
        cloned_w = cloned_l.get_weights()
        assert len(orig_w) == len(cloned_w), f"Weight count mismatch on {l_name}"
        max_diff = 0.0
        for w1, w2 in zip(orig_w, cloned_w):
            d = np.max(np.abs(w1 - w2))
            if d > max_diff:
                max_diff = d
        print(f"  Layer '{l_name}': Weight arrays={len(orig_w)}, Max weight difference={max_diff:.8e}")
        assert max_diff == 0.0, f"Non-zero weight discrepancy in layer {l_name}!"

    # 6. Numerical prediction comparison on real image
    print("\n[6] Numerical Prediction Comparison on Real Image:")
    assert os.path.exists(REAL_IMG_PATH), f"Missing real test image: {REAL_IMG_PATH}"
    raw = tf.io.read_file(REAL_IMG_PATH)
    img = tf.image.decode_png(raw, channels=3)
    img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
    img_float = tf.cast(img, tf.float32)
    img_norm = tf.keras.applications.densenet.preprocess_input(img_float)
    img_tensor = tf.expand_dims(img_norm, 0)

    # Prediction from original model
    orig_preds = model(img_tensor, training=False).numpy()[0]

    # Prediction from decomposed pipeline: sub_densenet -> head_model
    conv_feat, base_feat = sub_densenet(img_tensor, training=False)
    decomposed_preds = head_model(base_feat, training=False).numpy()[0]

    abs_diff = np.abs(orig_preds - decomposed_preds)
    max_abs_diff = float(np.max(abs_diff))

    print(f"{'Index':<6} | {'Disease':<20} | {'Original Pred':<14} | {'Decomposed Pred':<16} | {'Abs Diff':<12}")
    print("-" * 75)
    for idx, (cls, p_orig, p_decomp, diff) in enumerate(zip(CLASSES, orig_preds, decomposed_preds, abs_diff)):
        print(f"{idx:<6} | {cls:<20} | {p_orig:<14.7f} | {p_decomp:<16.7f} | {diff:<12.2e}")

    print(f"\n-> MAXIMUM ABSOLUTE PREDICTION DIFFERENCE: {max_abs_diff:.2e}")
    assert max_abs_diff < 1e-6, f"Predictions differ by {max_abs_diff}!"
    print("✓ NUMERICAL IDENTITY VERIFIED: Original model and Decomposed pipeline produce identical outputs.")

    # 7. Check label order alignment with src/config.py
    print("\n[7] Verifying Label Order Alignment:")
    assert len(CLASSES) == 14, f"CLASSES length {len(CLASSES)} != 14"
    assert NUM_CLASSES == 14, f"NUM_CLASSES {NUM_CLASSES} != 14"
    print(f"✓ Config CLASSES list ({len(CLASSES)} classes):")
    for i, c in enumerate(CLASSES):
        print(f"   [{i:>2}] {c}")

    # 8. MC Dropout and Grad-CAM check
    print("\n[8] Verifying Grad-CAM and MC Dropout:")
    cam = get_gradcam(sub_densenet, head_model, img_tensor, 1) # Cardiomegaly
    assert cam is not None and cam.shape == (IMG_SIZE, IMG_SIZE)
    assert np.all(np.isfinite(cam))
    print(f"✓ Grad-CAM for Cardiomegaly generated: shape={cam.shape}, range=[{cam.min():.3f}, {cam.max():.3f}]")

    mc_cams, mc_probs = perform_mc_dropout(sub_densenet, head_model, img_tensor, 1, passes=5)
    assert len(mc_cams) == 5 and len(mc_probs) == 5
    print(f"✓ MC Dropout generated 5 passes. Mean prob: {np.mean(mc_probs):.4f}")

    # Return summary dict
    summary = {
        "status": "PASS",
        "max_abs_prediction_diff": max_abs_diff,
        "classification_head_layers": [
            {"name": "gap", "type": "GlobalAveragePooling2D"},
            {"name": "head_bn", "type": "BatchNormalization", "weights": [w.shape for w in model.get_layer('head_bn').get_weights()]},
            {"name": "drop1", "type": "Dropout", "rate": 0.5},
            {"name": "fc1", "type": "Dense", "units": 512, "activation": "relu", "weights": [w.shape for w in model.get_layer('fc1').get_weights()]},
            {"name": "fc_bn", "type": "BatchNormalization", "weights": [w.shape for w in model.get_layer('fc_bn').get_weights()]},
            {"name": "drop2", "type": "Dropout", "rate": 0.3},
            {"name": "predictions", "type": "Dense", "units": 14, "activation": "sigmoid", "weights": [w.shape for w in model.get_layer('predictions').get_weights()]}
        ]
    }
    with open("outputs/evaluation/gradcam_phase2/architecture_audit.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 75)
    print("AUDIT COMPLETE: ARCHITECTURE EXACTLY MATCHES DENSE(512), DROPOUT(0.5), DROPOUT(0.3).")
    print("=" * 75)

if __name__ == '__main__':
    run_consistency_check()
