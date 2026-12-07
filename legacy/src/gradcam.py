"""
src/gradcam.py — Single Source of Truth for Grad-CAM in DenseNet-121 CheXNet Pipeline.

Provides:
- build_grad_model(model): Decomposes wrapper model into feature-extractor sub_densenet
  and classification head_model.
- get_gradcam(sub_densenet, head_model, img_tensor, class_idx): Computes standard Grad-CAM
  saliency heatmap with gradient checks, ReLU, and [0, 1] normalization.
- overlay_gradcam(image, heatmap, alpha=0.4): Blends radiograph with jet-colored heatmap.
"""

import tensorflow as tf
import numpy as np
import cv2
from typing import Tuple, Optional

from src.config import IMG_SIZE, NUM_CLASSES


# ============================================================
# GRAD-CAM MODEL BUILDER
# ============================================================

def build_grad_model(model: tf.keras.Model) -> Tuple[Optional[tf.keras.Model], Optional[tf.keras.Model]]:
    """
    Decomposes the trained wrapper model into:
    1. sub_densenet: tf.keras.Model returning [last_conv_features, densenet_output]
    2. head_model: tf.keras.Model mapping densenet_output -> predictions using trained weights.

    Returns:
        (sub_densenet, head_model) or (None, None) if layers are missing.
    """
    # 1. Locate nested DenseNet-121 backbone
    densenet = None
    for layer in model.layers:
        if 'densenet' in layer.name.lower():
            densenet = layer
            break

    if densenet is None:
        raise ValueError("[GradCAM] FATAL: No DenseNet backbone found inside model layers.")

    # 2. Locate the final convolutional layer inside DenseNet
    last_conv_name = None
    for layer in reversed(densenet.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv_name = layer.name
            break

    if last_conv_name is None:
        raise ValueError("[GradCAM] FATAL: No Conv2D layer found inside DenseNet backbone.")

    print(f"[GradCAM] Located backbone '{densenet.name}' and target conv layer '{last_conv_name}'.")

    try:
        last_conv_layer = densenet.get_layer(last_conv_name)
        # sub_densenet returns both convolutional feature maps and final pooled features
        sub_densenet = tf.keras.Model(
            inputs=densenet.input,
            outputs=[last_conv_layer.output, densenet.output],
            name="sub_densenet_features"
        )

        # 3. Construct classification head matching trained architecture
        feat_shape = densenet.output_shape[1:]
        head_input = tf.keras.Input(shape=feat_shape, dtype=densenet.output.dtype, name='head_input')

        # Dynamically replicate all layers from trained classification head
        expected_head_layers = ['gap', 'head_bn', 'drop1', 'fc1', 'fc_bn', 'drop2', 'predictions']
        x = head_input
        for l_name in expected_head_layers:
            source_layer = model.get_layer(l_name)
            cloned_layer = source_layer.__class__.from_config(source_layer.get_config())
            x = cloned_layer(x)

        head_model = tf.keras.Model(inputs=head_input, outputs=x, name="standalone_head_model")

        # Copy trained weights
        for l_name in expected_head_layers:
            source_layer = model.get_layer(l_name)
            target_layer = head_model.get_layer(l_name)
            target_layer.set_weights(source_layer.get_weights())

        print(f"[GradCAM] Successfully built feature extractor and head model with cloned trained weights.")
        return sub_densenet, head_model

    except Exception as e:
        print(f"[GradCAM] Error building Grad-CAM models: {e}")
        raise RuntimeError(f"Could not construct Grad-CAM decomposition: {e}")


# ============================================================
# GRAD-CAM COMPUTATION
# ============================================================

def get_gradcam(
    sub_densenet: tf.keras.Model,
    head_model: tf.keras.Model,
    img_tensor: tf.Tensor,
    class_idx: int
) -> np.ndarray:
    """
    Computes standard Grad-CAM heatmap for a target disease class.

    Args:
        sub_densenet: Feature extractor returning [conv_features, base_features].
        head_model: Standalone classification head.
        img_tensor: Tensor of shape (1, H, W, 3) preprocessed.
        class_idx: Target disease index in [0, NUM_CLASSES - 1].

    Returns:
        heatmap: np.ndarray of shape (IMG_SIZE, IMG_SIZE) in range [0.0, 1.0].
    """
    if sub_densenet is None or head_model is None:
        raise ValueError("sub_densenet and head_model must not be None.")

    if not (0 <= class_idx < NUM_CLASSES):
        raise ValueError(f"Invalid class_idx {class_idx}. Must be in [0, {NUM_CLASSES - 1}].")

    if len(img_tensor.shape) != 4 or img_tensor.shape[0] != 1 or img_tensor.shape[-1] != 3:
        raise ValueError(f"img_tensor must have shape (1, H, W, 3), got {img_tensor.shape}.")

    # Forward pass and gradient tape
    with tf.GradientTape() as tape:
        conv_features, base_features = sub_densenet(img_tensor, training=False)
        tape.watch(conv_features)
        predictions = head_model(base_features, training=False)
        loss = predictions[:, class_idx]

    # Compute gradients of class score with respect to convolutional feature maps
    grads = tape.gradient(loss, conv_features)

    if grads is None:
        raise RuntimeError(
            f"[GradCAM] Gradients are None for class index {class_idx}. "
            "Graph disconnection detected between classification head and target conv layer."
        )

    # Global average pooling of gradients: weights alpha_k
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_np = conv_features[0].numpy()
    pooled_np = pooled_grads.numpy()

    # Linear combination of feature maps weighted by alpha_k
    cam = np.dot(conv_np, pooled_np)

    # Apply ReLU (only features that contribute positively to the class)
    cam = np.maximum(cam, 0)

    # Numerical validity checks
    if np.all(np.isnan(cam)) or np.all(np.isinf(cam)):
        raise FloatingPointError("[GradCAM] Computed CAM contains only NaN or Inf values.")

    cam = np.nan_to_num(cam, nan=0.0, posinf=0.0, neginf=0.0)

    max_val = np.max(cam)
    if max_val > 1e-8:
        cam = cam / max_val
    else:
        # Zero activation across target feature maps (e.g. disease completely unexpressed)
        cam = np.zeros_like(cam, dtype=np.float32)

    # Resize heatmap to match original input image resolution
    cam_resized = tf.image.resize(
        cam[..., np.newaxis],
        [IMG_SIZE, IMG_SIZE]
    ).numpy().squeeze()

    # Final clipping to guaranteed [0.0, 1.0] range
    cam_resized = np.clip(cam_resized, 0.0, 1.0).astype(np.float32)
    return cam_resized


# ============================================================
# OVERLAY
# ============================================================

def overlay_gradcam(image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """
    Blends the original radiograph with a colorized Grad-CAM heatmap.

    Args:
        image: Original radiograph image as np.ndarray (H, W, 3), uint8.
        heatmap: Normalized Grad-CAM heatmap (IMG_SIZE, IMG_SIZE), float in [0, 1].
        alpha: Heatmap blend weight (default 0.4).

    Returns:
        overlay: np.ndarray (IMG_SIZE, IMG_SIZE, 3), uint8 RGB.
    """
    if heatmap is None or image is None:
        raise ValueError("image and heatmap must not be None.")

    # Colorize heatmap with JET colormap
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

    img_display = tf.image.resize(image, [IMG_SIZE, IMG_SIZE]).numpy().astype(np.uint8)

    overlay = cv2.addWeighted(
        img_display, 1.0 - alpha,
        heatmap_colored, alpha,
        0
    )
    return overlay
