import numpy as np

from src.gradcam import (
    compute_gradcam_heatmap,
    encode_rgb_to_png_base64,
    overlay_gradcam,
    summarize_heatmap_focus,
)
from src.models import build_model


def test_gradcam_works_for_custom_cnn_and_mobilenet_skeleton():
    img = np.random.randint(0, 256, size=(160, 160, 3), dtype=np.uint8)
    batch = np.expand_dims(img.astype(np.float32), axis=0)

    for arch in ("custom_cnn", "mobilenetv2"):
        model, _ = build_model(arch, input_shape=(160, 160, 3), num_classes=4, weights=None)
        heatmap, pred_idx, probs = compute_gradcam_heatmap(model, batch)
        assert heatmap.ndim == 2
        assert 0 <= pred_idx < 4
        assert probs.shape == (4,)
        assert np.isclose(np.sum(probs), 1.0, atol=1e-4)
        assert 0.0 <= heatmap.min() and heatmap.max() <= 1.0 + 1e-5

        overlay = overlay_gradcam(img, heatmap)
        assert overlay.shape == img.shape
        assert overlay.dtype == np.uint8

        summary = summarize_heatmap_focus(heatmap)
        assert "focus_region" in summary
        b64 = encode_rgb_to_png_base64(overlay)
        assert len(b64) > 100
