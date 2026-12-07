"""
src/uncertainty.py — Bayesian Monte Carlo Dropout Inference for Multi-Label Saliency.

Integrated with src/gradcam.py decomposition:
- sub_densenet outputs [conv_features, base_features].
- head_model layers execute stochastically with Dropout(training=True) while BatchNorm(training=False).
- Computes Grad-CAM gradients with respect to convolutional feature maps for every stochastic pass.
"""

import tensorflow as tf
import numpy as np
from typing import List, Tuple

from src.config import IMG_SIZE, NUM_CLASSES, MC_DROPOUT_PASSES


def perform_mc_dropout(
    sub_densenet: tf.keras.Model,
    head_model: tf.keras.Model,
    img_tensor: tf.Tensor,
    class_idx: int,
    passes: int = MC_DROPOUT_PASSES
) -> Tuple[List[np.ndarray], List[float]]:
    """
    Performs Monte Carlo Dropout inference by running multiple stochastic forward passes.

    Args:
        sub_densenet: Feature extractor returning [conv_features, base_features].
        head_model: Classification head with gap, head_bn, drop1, fc1, fc_bn, drop2, predictions.
        img_tensor: Preprocessed image tensor of shape (1, H, W, 3).
        class_idx: Target disease index in [0, NUM_CLASSES - 1].
        passes: Number of stochastic MC passes (default 5).

    Returns:
        mc_cams: list of N normalized Grad-CAM heatmaps of shape (IMG_SIZE, IMG_SIZE) [0, 1].
        mc_probs: list of N scalar probabilities for the selected class.
    """
    if sub_densenet is None or head_model is None:
        raise ValueError("sub_densenet and head_model must not be None.")

    if not (0 <= class_idx < NUM_CLASSES):
        raise ValueError(f"Invalid class_idx {class_idx}. Must be in [0, {NUM_CLASSES - 1}].")

    mc_cams = []
    mc_probs = []

    for pass_idx in range(passes):
        with tf.GradientTape() as tape:
            # DenseNet backbone is deterministic (training=False)
            conv_features, base_features = sub_densenet(img_tensor, training=False)
            tape.watch(conv_features)

            # Explicitly execute head layers:
            # - BatchNormalization layers remain frozen (training=False) to avoid distorting running stats
            # - Dropout layers are stochastic (training=True) for Monte Carlo sampling
            x = head_model.get_layer('gap')(base_features)
            x = head_model.get_layer('head_bn')(x, training=False)
            x = head_model.get_layer('drop1')(x, training=True)    # STOCHASTIC
            x = head_model.get_layer('fc1')(x)
            x = head_model.get_layer('fc_bn')(x, training=False)
            x = head_model.get_layer('drop2')(x, training=True)    # STOCHASTIC
            predictions = head_model.get_layer('predictions')(x)

            loss = predictions[:, class_idx]

        prob = float(predictions[0, class_idx].numpy())
        mc_probs.append(prob)

        # Compute Grad-CAM with respect to the actual convolutional feature maps
        grads = tape.gradient(loss, conv_features)

        if grads is None:
            raise RuntimeError(
                f"[Uncertainty] Gradients returned None on MC pass {pass_idx + 1} for class {class_idx}."
            )

        # Saliency map synthesis
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_np = conv_features[0].numpy()
        pooled_np = pooled_grads.numpy()

        cam = np.dot(conv_np, pooled_np)
        cam = np.maximum(cam, 0)
        cam = np.nan_to_num(cam, nan=0.0, posinf=0.0, neginf=0.0)

        vmax = cam.max()
        if vmax > 1e-8:
            cam /= vmax
        else:
            cam = np.zeros_like(cam, dtype=np.float32)

        cam_resized = tf.image.resize(
            cam[..., np.newaxis],
            [IMG_SIZE, IMG_SIZE]
        ).numpy().squeeze()

        cam_resized = np.clip(cam_resized, 0.0, 1.0).astype(np.float32)
        mc_cams.append(cam_resized)

    return mc_cams, mc_probs
