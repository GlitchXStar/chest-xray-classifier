"""
Generates high-resolution sample Grad-CAM overlays and uncertainty maps
for presentation and documentation.
"""
import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.config import CLASSES, IMG_SIZE, CONFIDENCE_THRESHOLD, RELIABILITY_THRESHOLD
from src.losses import AsymmetricLoss
from src.uncertainty import perform_mc_dropout
from src.reliability import (
    calculate_expected_saliency,
    calculate_saliency_entropy,
    calculate_saliency_variance,
    calculate_reliability_score,
    make_abstention_decision
)

OUT_DIR = "outputs/evaluation/best_p2_final/plots"
os.makedirs(OUT_DIR, exist_ok=True)

model_path = "outputs/weights/best_p2.keras"
model = tf.keras.models.load_model(model_path, custom_objects={'AsymmetricLoss': AsymmetricLoss}, compile=False)

# Build sub-densenet and head
densenet = model.get_layer("densenet121")
dn_out = densenet.output[0] if isinstance(densenet.output, list) else densenet.output
feat_shape = dn_out.shape[1:]

head_input = tf.keras.Input(shape=feat_shape, name='head_input')
x = tf.keras.layers.GlobalAveragePooling2D(name='gap')(head_input)
x = tf.keras.layers.BatchNormalization(name='head_bn')(x)
x = tf.keras.layers.Dropout(0.5, name='drop1')(x)
x = tf.keras.layers.Dense(512, activation='relu', name='fc1')(x)
x = tf.keras.layers.BatchNormalization(name='fc_bn')(x)
x = tf.keras.layers.Dropout(0.3, name='drop2')(x)
preds = tf.keras.layers.Dense(14, activation='sigmoid', name='predictions')(x)

head_model = tf.keras.Model(inputs=head_input, outputs=preds)
for l in head_model.layers:
    if l.name in ['gap', 'head_bn', 'drop1', 'fc1', 'fc_bn', 'drop2', 'predictions']:
        l.set_weights(model.get_layer(l.name).get_weights())

# Target test sample
test_img_path = r"D:\NIH Chest Xray Dataset\images-224\images-224\00000001_000.png"
raw = tf.io.read_file(test_img_path)
img = tf.image.decode_png(raw, channels=3)
img = tf.image.resize(img, [IMG_SIZE, IMG_SIZE])
img_disp = img.numpy().astype(np.uint8)

img_norm = tf.keras.applications.densenet.preprocess_input(tf.cast(img, tf.float32))
img_tensor = tf.expand_dims(img_norm, 0)

target_diseases = ['Cardiomegaly', 'Effusion', 'Infiltration']

fig, axes = plt.subplots(len(target_diseases), 3, figsize=(15, 5 * len(target_diseases)))

for row, d_name in enumerate(target_diseases):
    idx = CLASSES.index(d_name)
    mc_cams, mc_probs = perform_mc_dropout(densenet, head_model, img_tensor, idx, passes=5)
    
    exp_cam = calculate_expected_saliency(mc_cams)
    var, var_map = calculate_saliency_variance(mc_cams)
    entropy = calculate_saliency_entropy(exp_cam)
    rel = calculate_reliability_score(entropy, var)
    prob = float(np.mean(mc_probs))
    decision, reason = make_abstention_decision(prob, rel, CONFIDENCE_THRESHOLD, RELIABILITY_THRESHOLD)
    
    # Colorize
    cam_color = cv2.applyColorMap(np.uint8(255 * exp_cam), cv2.COLORMAP_JET)
    cam_color = cv2.cvtColor(cam_color, cv2.COLOR_BGR2RGB)
    overlay_cam = cv2.addWeighted(img_disp, 0.6, cam_color, 0.4, 0)
    
    vmax = var_map.max()
    vis_var = var_map / vmax if vmax > 1e-8 else var_map
    var_color = cv2.applyColorMap(np.uint8(255 * vis_var), cv2.COLORMAP_JET)
    var_color = cv2.cvtColor(var_color, cv2.COLOR_BGR2RGB)
    overlay_var = cv2.addWeighted(img_disp, 0.6, var_color, 0.4, 0)
    
    axes[row, 0].imshow(img_disp)
    axes[row, 0].set_title(f"Original Radiograph\nTarget: {d_name}", fontsize=12, fontweight='bold')
    axes[row, 0].axis('off')
    
    axes[row, 1].imshow(overlay_cam)
    axes[row, 1].set_title(f"Expected Grad-CAM Saliency\nMean Prob: {prob:.2%} | Decision: {decision}", fontsize=12, fontweight='bold')
    axes[row, 1].axis('off')
    
    axes[row, 2].imshow(overlay_var)
    axes[row, 2].set_title(f"Spatial Variance Map (Uncertainty)\nEntropy: {entropy:.3f} | Reliability: {rel:.1%}", fontsize=12, fontweight='bold')
    axes[row, 2].axis('off')

plt.suptitle("Bayesian Grad-CAM Explainability & Saliency Reliability Assessment", fontsize=16, fontweight='bold', y=0.99)
plt.tight_layout()
save_path = os.path.join(OUT_DIR, "gradcam_explainability_sample.png")
plt.savefig(save_path, dpi=200, bbox_inches='tight')
plt.close()
print(f"Generated Grad-CAM explainability sample figure: {save_path}")
