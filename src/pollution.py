"""Image-based sky-brightness & light pollution estimator.

Replaces fixed per-class lookup percentages with measurable photometric features
extracted from the uploaded sky region (luminance, zenith-vs-horizon gradient,
glare fraction, amber skyglow index, and high-pass star-point visibility),
combined smoothly with predicted class probabilities.
"""

from __future__ import annotations

import cv2
import numpy as np


# Approximate typical skyglow baseline range (0-100) only used as a soft prior
# weighted by the model's full probability distribution; actual pixel brightness
# drives the majority of the final score.
_CLASS_PRIOR_MID = {
    "star_photos": 12.0,
    "clear": 28.0,
    "partly_cloudy": 50.0,
    "cloudy": 72.0,
}


def _srgb_to_linear(rgb_01: np.ndarray) -> np.ndarray:
    return np.where(
        rgb_01 <= 0.04045,
        rgb_01 / 12.92,
        ((rgb_01 + 0.055) / 1.055) ** 2.4,
    )


def _bortle_from_score(score: float) -> tuple[int, str]:
    if score < 12:
        return 1, "Excellent dark-sky site"
    if score < 24:
        return 2, "Typical truly dark site"
    if score < 36:
        return 3, "Rural sky"
    if score < 48:
        return 4, "Rural/suburban transition"
    if score < 60:
        return 5, "Suburban sky"
    if score < 72:
        return 6, "Bright suburban sky"
    if score < 84:
        return 7, "Suburban/urban transition"
    if score < 93:
        return 8, "City sky"
    return 9, "Inner-city sky"


def extract_sky_brightness_metrics(img_rgb: np.ndarray) -> dict[str, float]:
    """Extract measurable sky-brightness features from an RGB uint8 image."""
    if img_rgb is None or img_rgb.ndim != 3 or img_rgb.shape[2] != 3:
        raise ValueError("Expected an RGB image array with shape (H, W, 3).")

    # Work at a consistent analysis resolution for stable, fast metrics
    h, w = img_rgb.shape[:2]
    max_side = 512
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        work = cv2.resize(img_rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        work = img_rgb

    rgb_01 = work.astype(np.float32) / 255.0
    lin = _srgb_to_linear(rgb_01)
    # Relative luminance in linear light (Rec. 709)
    lum = 0.2126 * lin[:, :, 0] + 0.7152 * lin[:, :, 1] + 0.0722 * lin[:, :, 2]

    # Focus on upper 70% to minimize ground/trees/buildings
    sh = max(1, int(lum.shape[0] * 0.70))
    sky_lum = lum[:sh, :]
    sky_rgb = rgb_01[:sh, :, :]

    # Perceptual lightness (gamma-compressed) is more intuitive for night images
    sky_l_pct = np.sqrt(np.clip(sky_lum, 0.0, 1.0)) * 100.0
    mean_luminance = float(np.mean(sky_l_pct))
    median_luminance = float(np.median(sky_l_pct))
    p90_luminance = float(np.percentile(sky_l_pct, 90))
    p10_luminance = float(np.percentile(sky_l_pct, 10))
    glare_fraction = float(np.mean(sky_lum > 0.65) * 100.0)

    # Zenith (top 30% of sky) vs horizon (bottom 30% of sky) gradient
    band = max(1, int(sh * 0.30))
    zenith_lum = float(np.median(sky_l_pct[:band, :]))
    horizon_lum = float(np.median(sky_l_pct[-band:, :]))
    horizon_glow_ratio = float(np.clip(horizon_lum / (zenith_lum + 1.0), 0.0, 10.0))

    # Warm urban skyglow (sodium / orange-amber excess over blue)
    r_mean = float(np.mean(sky_rgb[:, :, 0]))
    b_mean = float(np.mean(sky_rgb[:, :, 2]))
    warm_glow_index = float(np.clip(((r_mean - b_mean) / (r_mean + b_mean + 1e-5)) * 100.0, -100.0, 100.0))

    # Star-point visibility estimate: sharp isolated bright peaks over a dark local neighborhood
    gray_sky = cv2.cvtColor(work[:sh, :, :], cv2.COLOR_RGB2GRAY).astype(np.float32)
    local_bg = cv2.GaussianBlur(gray_sky, (9, 9), 0)
    high_pass = gray_sky - local_bg
    star_mask = (high_pass > 22.0) & (local_bg < 95.0)
    # Remove large blobs (e.g., moon/buildings) using connected components
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(star_mask.astype(np.uint8))
    point_sources = 0
    for idx in range(1, num_labels):
        area = stats[idx, cv2.CC_STAT_AREA]
        if 1 <= area <= 20:
            point_sources += 1
    sky_area_mpix = max(1e-4, (gray_sky.shape[0] * gray_sky.shape[1]) / 1e6)
    star_density = float(point_sources / sky_area_mpix)
    star_visibility_index = float(np.clip(np.log1p(star_density) / np.log1p(4000.0) * 100.0, 0.0, 100.0))

    return {
        "mean_luminance": round(mean_luminance, 2),
        "median_luminance": round(median_luminance, 2),
        "p90_luminance": round(p90_luminance, 2),
        "p10_luminance": round(p10_luminance, 2),
        "glare_fraction_pct": round(glare_fraction, 2),
        "zenith_luminance": round(zenith_lum, 2),
        "horizon_luminance": round(horizon_lum, 2),
        "horizon_glow_ratio": round(horizon_glow_ratio, 2),
        "warm_glow_index": round(warm_glow_index, 2),
        "star_points_detected": int(point_sources),
        "star_visibility_index": round(star_visibility_index, 2),
    }


def estimate_light_pollution(
    img_rgb: np.ndarray,
    class_probabilities: dict[str, float] | None = None,
) -> dict:
    """Compute a 0-100 light pollution score using real sky brightness + optional class prior."""
    metrics = extract_sky_brightness_metrics(img_rgb)

    # Pure photometric brightness component (0-100)
    # Night background skyglow is best captured by median luminance (ignores pinpoint stars)
    bg_component = np.clip((metrics["median_luminance"] - 4.0) / 58.0 * 100.0, 0.0, 100.0)
    glare_component = np.clip(metrics["glare_fraction_pct"] * 4.0, 0.0, 100.0)
    # Horizon brighter than zenith is a classic light-dome signature
    dome_component = np.clip((metrics["horizon_glow_ratio"] - 1.0) / 2.5 * 100.0, 0.0, 100.0)
    # Warm amber cast suggests sodium/urban skyglow
    warm_component = np.clip((metrics["warm_glow_index"] + 10.0) / 50.0 * 100.0, 0.0, 100.0)
    # Many crisp visible stars lower estimated pollution
    star_relief = metrics["star_visibility_index"] * 0.25

    image_score = (
        0.52 * bg_component
        + 0.18 * glare_component
        + 0.18 * dome_component
        + 0.12 * warm_component
        - star_relief
    )
    image_score = float(np.clip(image_score, 0.0, 100.0))

    if class_probabilities:
        # Soft probability-weighted class context (25% weight) blended with pixel physics (75% weight)
        total_p = sum(max(0.0, float(v)) for v in class_probabilities.values()) or 1.0
        prior_score = sum(
            (max(0.0, float(p)) / total_p) * _CLASS_PRIOR_MID.get(cls, 50.0)
            for cls, p in class_probabilities.items()
        )
        final_score = float(np.clip(0.75 * image_score + 0.25 * prior_score, 0.0, 100.0))
        method = "hybrid_sky_brightness_and_model_probabilities"
    else:
        prior_score = None
        final_score = image_score
        method = "sky_brightness_only"

    bortle_class, bortle_label = _bortle_from_score(final_score)

    return {
        "pollution_score": round(final_score, 2),
        "image_brightness_score": round(image_score, 2),
        "class_context_score": round(prior_score, 2) if prior_score is not None else None,
        "bortle_class": int(bortle_class),
        "bortle_label": bortle_label,
        "estimation_method": method,
        "sky_metrics": metrics,
    }
