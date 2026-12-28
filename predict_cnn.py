"""CLI prediction tool using the active versioned model, real sky-brightness
pollution estimation, and optional Grad-CAM output.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.gradcam import compute_gradcam_heatmap, overlay_gradcam, summarize_heatmap_focus
from src.pollution import estimate_light_pollution
from src.preprocessing import prepare_image_for_model
from src.registry import get_version_paths


def predict_image(path: str, version: str | None = None, gradcam_out: str | None = None) -> dict:
    paths = get_version_paths(version)
    model = tf.keras.models.load_model(paths["model_path"], compile=False)
    with open(paths["label_map_path"], "r", encoding="utf-8") as f:
        label_map = json.load(f)
    index_to_class = {int(v): k for k, v in label_map.items()}
    img_size = tuple(paths["metadata"].get("img_size", [160, 160]))

    with Image.open(path) as im:
        img_rgb = np.asarray(ImageOps.exif_transpose(im).convert("RGB"), dtype=np.uint8)

    batch = prepare_image_for_model(img_rgb, img_size)
    if gradcam_out:
        hm, pred_idx, probs = compute_gradcam_heatmap(model, batch)
        overlay = overlay_gradcam(img_rgb, hm)
        Image.fromarray(overlay).save(gradcam_out)
        focus = summarize_heatmap_focus(hm)
    else:
        probs = model.predict(batch, verbose=0)[0]
        pred_idx = int(np.argmax(probs))
        focus = None

    probabilities = {index_to_class[i]: round(float(probs[i]), 4) for i in range(len(probs))}
    pollution = estimate_light_pollution(img_rgb, class_probabilities=probabilities)
    result = {
        "image": path,
        "model_version": paths["version"],
        "predicted_class": index_to_class[pred_idx],
        "confidence": round(float(probs[pred_idx]), 4),
        "probabilities": probabilities,
        "pollution_analysis": pollution,
        "gradcam_summary": focus,
    }
    print(json.dumps(result, indent=2))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict night sky class & light pollution.")
    parser.add_argument("image", nargs="?", default="check.jpg", help="Path to input image.")
    parser.add_argument("--version", default=None, help="Specific model version (defaults to active).")
    parser.add_argument("--gradcam-out", default=None, help="Optional path to save Grad-CAM overlay PNG.")
    args = parser.parse_args()
    predict_image(args.image, version=args.version, gradcam_out=args.gradcam_out)


if __name__ == "__main__":
    main()
