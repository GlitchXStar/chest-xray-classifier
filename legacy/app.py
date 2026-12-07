"""
app.py — Interactive Explainable Multi-Label Chest X-Ray Diagnosis System.

Integrates:
- Pre-trained CheXNet DenseNet-121 model (best_p2.keras).
- Unified Grad-CAM model builder and overlay functions from src.gradcam.
- Bayesian Saliency Entropy and Variance from src.uncertainty and src.reliability.
- Dual-mode clinical interface: Fast Multi-Label Screening + Saliency Explanation & Abstention Audit.
"""

import os
import sys
from pathlib import Path
import gradio as gr
import tensorflow as tf
import numpy as np
import cv2

# Project root path resolution
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    CLASSES, THRESHOLDS, IMG_SIZE, NUM_CLASSES,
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

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
tf.config.set_visible_devices([], 'GPU')

MODEL_PATH = ROOT_DIR / 'outputs' / 'weights' / 'best_p2.keras'

print(f"[SYSTEM] Loading CheXNet DenseNet-121 model from: {MODEL_PATH}")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model checkpoint not found at: {MODEL_PATH}")

try:
    model = tf.keras.models.load_model(
        str(MODEL_PATH),
        custom_objects={'AsymmetricLoss': AsymmetricLoss},
        compile=False
    )
    print(f"✓ Successfully loaded model: {MODEL_PATH.name}")
    print(f"✓ Input shape:  {model.input_shape}")
    print(f"✓ Output shape: {model.output_shape}")
    assert model.input_shape == (None, 320, 320, 3), f"Unexpected input shape: {model.input_shape}"
    assert model.output_shape == (None, NUM_CLASSES), f"Unexpected output shape: {model.output_shape}"
except Exception as e:
    raise RuntimeError(f"Fatal error loading model checkpoint from {MODEL_PATH}: {e}")

# ============================================================
# UNIFIED GRAD-CAM SETUP (FROM src.gradcam)
# ============================================================
print("[SYSTEM] Building Grad-CAM model decomposition via src.gradcam...")
try:
    sub_densenet, head_model = build_grad_model(model)
    print("✓ Grad-CAM sub-models built successfully.")
except Exception as e:
    raise RuntimeError(f"Fatal error building Grad-CAM decomposition: {e}")


# ============================================================
# ROBUST INFERENCE & PREPROCESSING LOGIC
# ============================================================

def preprocess_image(image):
    """
    Safely preprocesses an input image (RGB, BGR, Grayscale, RGBA)
    into a normalized 320x320x3 tensor suitable for DenseNet-121.
    """
    if image is None:
        return None

    # Ensure numpy array
    if not isinstance(image, np.ndarray):
        image = np.array(image)

    # Handle grayscale (2D array H, W)
    if len(image.shape) == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    elif len(image.shape) == 3:
        # Handle 1-channel (H, W, 1)
        if image.shape[-1] == 1:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        # Handle RGBA (H, W, 4)
        elif image.shape[-1] == 4:
            image = image[:, :, :3]

    # Convert to float32 and resize
    img = tf.image.resize(image, [IMG_SIZE, IMG_SIZE])
    img = tf.cast(img, tf.float32)
    img = tf.keras.applications.densenet.preprocess_input(img)
    return tf.expand_dims(img, 0)


def predict_base(image):
    """
    Step 1: Fast Multi-Label Screening.
    Returns sorted disease probabilities and updates the Step 2 dropdown.
    """
    print("\n[REQUEST] POST /api/predict (Step 1: Fast Screening)")
    if image is None:
        return {"Please upload a valid chest radiograph": 0.0}, gr.update(choices=CLASSES, value=CLASSES[0])

    try:
        img_tensor = preprocess_image(image)
        if img_tensor is None:
            return {"Error: Invalid image format": 0.0}, gr.update(choices=CLASSES, value=CLASSES[0])

        preds = model(img_tensor, training=False).numpy()[0]

        results = {}
        for i, cls in enumerate(CLASSES):
            prob = float(preds[i])
            results[cls] = prob

        # Sort descending by predicted probability
        results = dict(sorted(results.items(), key=lambda x: x[1], reverse=True))
        ordered_classes = list(results.keys())

        print(f"[PREDICTION] Generated 14 predictions. Top: {ordered_classes[0]} ({results[ordered_classes[0]]:.2%})")
        return results, gr.update(choices=ordered_classes, value=ordered_classes[0])

    except Exception as e:
        print(f"[ERROR] Inference error in predict_base: {e}")
        return {f"Error: {str(e)}": 0.0}, gr.update(choices=CLASSES, value=CLASSES[0])


def colorize_map(heatmap):
    """Applies JET colormap and converts to RGB uint8."""
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * np.clip(heatmap, 0.0, 1.0)), cv2.COLORMAP_JET)
    return cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)


def explain_disease(image, disease_name):
    """
    Step 2: Explain & Evaluate Explanation Reliability.
    Computes Bayesian MC Dropout Saliency, Entropy, Variance, and ACCEPT/ABSTAIN decision.
    """
    print(f"\n[REQUEST] POST /api/analyze (Step 2: Saliency Audit) - Target: {disease_name}")
    if image is None or not disease_name:
        return (
            None, None, None,
            "N/A", "N/A", "N/A", "N/A",
            "🔴 ABSTAIN", "No image or target disease selected."
        )

    if sub_densenet is None or head_model is None:
        return (
            None, None, None,
            "N/A", "N/A", "N/A", "N/A",
            "🔴 ABSTAIN", "Grad-CAM model components missing."
        )

    if disease_name not in CLASSES:
        return (
            None, None, None,
            "N/A", "N/A", "N/A", "N/A",
            "🔴 ABSTAIN", f"Invalid target disease '{disease_name}'."
        )

    try:
        class_idx = CLASSES.index(disease_name)
        img_tensor = preprocess_image(image)

        # Standardize display image as RGB uint8 (320, 320, 3)
        if isinstance(image, np.ndarray):
            disp = image
            if len(disp.shape) == 2:
                disp = cv2.cvtColor(disp, cv2.COLOR_GRAY2RGB)
            elif len(disp.shape) == 3 and disp.shape[-1] == 4:
                disp = disp[:, :, :3]
            elif len(disp.shape) == 3 and disp.shape[-1] == 1:
                disp = cv2.cvtColor(disp, cv2.COLOR_GRAY2RGB)
        else:
            disp = np.array(image)

        img_display = tf.image.resize(disp, [IMG_SIZE, IMG_SIZE]).numpy().astype(np.uint8)

        # Execute Bayesian MC Dropout Saliency Passes
        mc_cams, mc_probs = perform_mc_dropout(sub_densenet, head_model, img_tensor, class_idx)

        # Expected probability across stochastic passes
        expected_prob = float(np.mean(mc_probs))

        # Expected Saliency map & uncertainty metrics
        expected_cam = calculate_expected_saliency(mc_cams)
        entropy = calculate_saliency_entropy(expected_cam)
        variance, var_map = calculate_saliency_variance(mc_cams)

        reliability = calculate_reliability_score(
            entropy, variance,
            w_entropy=RELIABILITY_WEIGHT_ENTROPY,
            w_variance=RELIABILITY_WEIGHT_VARIANCE
        )

        decision, reason = make_abstention_decision(
            expected_prob, reliability,
            CONFIDENCE_THRESHOLD, RELIABILITY_THRESHOLD
        )

        # Saliency Overlays
        overlay_cam = overlay_gradcam(img_display, expected_cam, alpha=0.4)

        vmax = var_map.max()
        vis_var_map = var_map / vmax if vmax > 1e-8 else var_map
        overlay_var = cv2.addWeighted(img_display, 0.6, colorize_map(vis_var_map), 0.4, 0)

        res_conf = f"{expected_prob:.2%}"
        res_ent = f"{entropy:.4f}"
        res_var = f"{variance:.4f}"
        res_rel = f"{reliability:.2%}"
        dec_visual = "🟢 ACCEPT" if decision == "ACCEPT" else "🔴 ABSTAIN"

        print(f"[RELIABILITY] Conf={res_conf}, Entropy={res_ent}, Variance={res_var}, Reliability={res_rel}")
        print(f"[DECISION] {dec_visual} — {reason}")

        return (
            img_display,
            overlay_cam,
            overlay_var,
            res_conf, res_ent, res_var, res_rel,
            dec_visual, reason
        )

    except Exception as e:
        print(f"[ERROR] Exception during explain_disease: {e}")
        return (
            None, None, None,
            "Error", "Error", "Error", "Error",
            "🔴 ABSTAIN", f"Execution error: {str(e)}"
        )


# ============================================================
# GRADIO USER INTERFACE
# ============================================================

custom_css = """
.container { max-width: 1200px; margin: auto; }
.banner-accept { background-color: #d4edda; color: #155724; padding: 10px; border-radius: 5px; font-weight: bold; }
.banner-abstain { background-color: #f8d7da; color: #721c24; padding: 10px; border-radius: 5px; font-weight: bold; }
"""

with gr.Blocks(title="Explainable Multi-Label Chest X-Ray Diagnosis System", css=custom_css) as demo:
    gr.Markdown("# 🫁 Explainable Multi-Label Chest X-Ray Disease Detection System")
    gr.Markdown(
        "**Clinical Research Prototype:** Combining CheXNet DenseNet-121 Multi-Label Detection "
        "with Bayesian Monte Carlo Dropout, Spatial Saliency Entropy, and Explanation-Aware Abstention Gates."
    )

    with gr.Tabs():
        with gr.TabItem("Clinical Diagnostic Screening"):
            gr.Markdown("### Step 1: Fast Multi-Label Pathology Screening")
            with gr.Row():
                with gr.Column(scale=1):
                    image_input = gr.Image(label="Upload Patient Chest Radiograph (PA/AP view)", type="numpy")
                    analyze_btn = gr.Button("🔍 1. Run Fast Screening", variant="primary")
                with gr.Column(scale=1):
                    label_output = gr.Label(label="Pathology Predictions (Multi-Label Probabilities)", num_top_classes=14)

            gr.Markdown("---")
            gr.Markdown("### Step 2: Spatial Saliency Explanation & Reliability Audit")
            with gr.Row():
                with gr.Column(scale=1):
                    disease_dropdown = gr.Dropdown(
                        choices=CLASSES,
                        value=CLASSES[0],
                        label="Select Target Pathology for Saliency & Reliability Audit"
                    )
                    explain_btn = gr.Button("🔬 2. Audit Explanation Reliability", variant="secondary")

            with gr.Row():
                orig_img_out = gr.Image(label="1. Original Radiograph (320x320)")
                expected_cam_out = gr.Image(label="2. Expected Grad-CAM Saliency Overlay")
                uncertainty_map_out = gr.Image(label="3. Spatial Saliency Variance Map (Uncertainty)")

            with gr.Row():
                conf_out = gr.Textbox(label="Prediction Confidence (E[p])")
                rel_out = gr.Textbox(label="Explanation Reliability Score")
                entropy_out = gr.Textbox(label="Saliency Spatial Entropy (H_norm)")
                var_out = gr.Textbox(label="Saliency Spatial Variance (V_norm)")

            with gr.Row():
                decision_out = gr.Textbox(label="Clinical Gate Decision", scale=1)
                reason_out = gr.Textbox(label="Decision Reason & Clinical Rationale", scale=2)

            analyze_btn.click(
                fn=predict_base,
                inputs=image_input,
                outputs=[label_output, disease_dropdown]
            )

            explain_btn.click(
                fn=explain_disease,
                inputs=[image_input, disease_dropdown],
                outputs=[
                    orig_img_out, expected_cam_out, uncertainty_map_out,
                    conf_out, entropy_out, var_out, rel_out,
                    decision_out, reason_out
                ]
            )

        with gr.TabItem("System Architecture & Metrics"):
            gr.Markdown(
                """
                ### System Architecture Specifications
                - **Backbone Architecture:** DenseNet-121 pre-trained on CheXNet weights
                - **Input Resolution:** 320 × 320 × 3 (Normalized via ImageNet/DenseNet standards)
                - **Classification Head:** GlobalAveragePooling2D $\\rightarrow$ BN $\\rightarrow$ Dropout(0.5) $\\rightarrow$ Dense(512, ReLU) $\\rightarrow$ BN $\\rightarrow$ Dropout(0.3) $\\rightarrow$ Dense(14, Sigmoid)
                - **Explainability Engine:** Grad-CAM from final convolutional block (`conv5_block16_2_conv`)
                - **Bayesian Uncertainty:** 5 Monte Carlo Dropout forward passes with frozen BatchNorm running statistics
                - **Reliability Metric:** $R = 0.5(1 - H_{\\text{norm}}) + 0.5(1 - V_{\\text{norm}})$
                - **Clinical Gate:** Abstains if Confidence $< 0.60$ OR Explanation Reliability $< 0.50$
                """
            )

    gr.Markdown("---")
    gr.Markdown(
        "⚠️ **Clinical Research Disclaimer:** *This software is an academic research prototype and is NOT a certified medical device. "
        "Outputs, probability estimates, saliency maps, and reliability scores are for research and evaluation purposes only and must "
        "not be used for primary medical diagnosis, clinical decision-making, patient triage, or treatment planning.*"
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7865, share=False)
