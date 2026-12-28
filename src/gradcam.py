"""Grad-CAM explainability supporting MobileNetV2, EfficientNetB0, and Custom CNN.

Handles nested Keras Functional backbones cleanly by computing gradients of the
predicted class score directly with respect to the backbone's final feature maps.
"""

from __future__ import annotations

import base64

import cv2
import numpy as np
import tensorflow as tf


def _find_backbone_and_head(model: tf.keras.Model) -> tuple[tf.keras.Model | None, int | None]:
    """Return (nested_backbone_model, layer_index_in_outer_model) if present."""
    for idx, layer in enumerate(model.layers):
        if isinstance(layer, tf.keras.Model) and any(
            isinstance(inner, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D))
            for inner in layer.layers
        ):
            return layer, idx
    return None, None


def _find_last_conv_layer_name(model: tf.keras.Model) -> str:
    for layer in reversed(model.layers):
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.DepthwiseConv2D)):
            return layer.name
    raise ValueError(f"No convolutional layer found in model '{model.name}'.")


def compute_gradcam_heatmap(
    model: tf.keras.Model,
    img_batch: np.ndarray,
    class_index: int | None = None,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Compute a normalized Grad-CAM heatmap in [0, 1] for img_batch (1, H, W, 3).

    Returns (heatmap_2d, target_class_index, prediction_probabilities).
    """
    x = tf.convert_to_tensor(img_batch, dtype=tf.float32)
    backbone, backbone_idx = _find_backbone_and_head(model)

    if backbone is not None and backbone_idx is not None:
        # Preprocess layers before backbone (e.g., Rescaling for MobileNetV2)
        pre_x = x
        for layer in model.layers[:backbone_idx]:
            if isinstance(layer, tf.keras.layers.InputLayer):
                continue
            pre_x = layer(pre_x, training=False)

        # Build feature extractor for the backbone's final convolutional output
        last_conv = _find_last_conv_layer_name(backbone)
        feat_extractor = tf.keras.Model(
            inputs=backbone.inputs,
            outputs=[backbone.get_layer(last_conv).output, backbone.output],
        )

        with tf.GradientTape() as tape:
            conv_outputs, backbone_out = feat_extractor(pre_x, training=False)
            tape.watch(conv_outputs)
            # Run remaining classification head layers
            h = backbone_out
            for layer in model.layers[backbone_idx + 1 :]:
                h = layer(h, training=False)
            preds = h
            if class_index is None:
                target_idx = int(tf.argmax(preds[0]))
            else:
                target_idx = int(class_index)
            target_score = preds[:, target_idx]

        grads = tape.gradient(target_score, conv_outputs)
    else:
        last_conv = _find_last_conv_layer_name(model)
        grad_model = tf.keras.Model(
            inputs=model.inputs,
            outputs=[model.get_layer(last_conv).output, model.output],
        )
        with tf.GradientTape() as tape:
            conv_outputs, preds = grad_model(x, training=False)
            tape.watch(conv_outputs)
            if class_index is None:
                target_idx = int(tf.argmax(preds[0]))
            else:
                target_idx = int(class_index)
            target_score = preds[:, target_idx]
        grads = tape.gradient(target_score, conv_outputs)

    if grads is None:
        # Fallback uniform heatmap if gradient vanishes
        heatmap = np.zeros(conv_outputs.shape[1:3], dtype=np.float32)
    else:
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_map = conv_outputs[0]
        heatmap = tf.reduce_sum(conv_map * pooled_grads, axis=-1)
        heatmap = tf.maximum(heatmap, 0.0)
        max_val = float(tf.reduce_max(heatmap))
        if max_val > 1e-8:
            heatmap = heatmap / max_val
        heatmap = heatmap.numpy().astype(np.float32)

    return heatmap, target_idx, preds[0].numpy().astype(np.float32)


def overlay_gradcam(img_rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.42) -> np.ndarray:
    """Blend a [0, 1] Grad-CAM heatmap over the original RGB uint8 image."""
    h, w = img_rgb.shape[:2]
    hm_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_CUBIC)
    hm_resized = np.clip(hm_resized, 0.0, 1.0)
    hm_uint8 = np.uint8(255 * hm_resized)
    colored_bgr = cv2.applyColorMap(hm_uint8, cv2.COLORMAP_TURBO)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)
    blended = cv2.addWeighted(img_rgb.astype(np.uint8), 1.0 - alpha, colored_rgb, alpha, 0.0)
    return blended


def summarize_heatmap_focus(heatmap: np.ndarray) -> dict:
    """Describe which image region contributed most to the model's prediction."""
    hm = np.clip(np.asarray(heatmap, dtype=np.float32), 0.0, 1.0)
    h, w = hm.shape[:2]
    peak_y, peak_x = np.unravel_index(int(np.argmax(hm)), hm.shape)
    peak_y_norm = float(peak_y / max(1, h - 1))
    peak_x_norm = float(peak_x / max(1, w - 1))

    v_label = "upper" if peak_y_norm < 0.33 else ("middle" if peak_y_norm < 0.67 else "lower")
    h_label = "left" if peak_x_norm < 0.33 else ("center" if peak_x_norm < 0.67 else "right")
    active_area_pct = float(np.mean(hm > 0.5) * 100.0)
    return {
        "focus_region": f"{v_label}-{h_label}",
        "peak_x_ratio": round(peak_x_norm, 3),
        "peak_y_ratio": round(peak_y_norm, 3),
        "high_activation_area_pct": round(active_area_pct, 2),
    }


def encode_rgb_to_png_base64(img_rgb: np.ndarray) -> str:
    img_bgr = cv2.cvtColor(img_rgb.astype(np.uint8), cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".png", img_bgr)
    if not ok:
        raise RuntimeError("Failed to encode Grad-CAM PNG.")
    return base64.b64encode(buf.tobytes()).decode("ascii")
