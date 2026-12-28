import numpy as np

from src.pollution import estimate_light_pollution, extract_sky_brightness_metrics


def _make_dark_starry_sky() -> np.ndarray:
    rng = np.random.default_rng(7)
    img = np.full((300, 400, 3), [5, 7, 14], dtype=np.uint8)
    # Add crisp point-like stars
    for _ in range(120):
        y = int(rng.integers(5, 200))
        x = int(rng.integers(5, 395))
        img[y, x] = [250, 250, 255]
    return img


def _make_bright_urban_sky() -> np.ndarray:
    img = np.zeros((300, 400, 3), dtype=np.uint8)
    # Strong warm horizon glow fading upward
    for y in range(300):
        t = y / 299.0
        r = int(110 + 130 * t)
        g = int(85 + 95 * t)
        b = int(75 + 35 * t)
        img[y, :] = [min(255, r), min(255, g), min(255, b)]
    return img


def test_starry_sky_scores_much_lower_than_urban_glow():
    starry = estimate_light_pollution(_make_dark_starry_sky())
    urban = estimate_light_pollution(_make_bright_urban_sky())

    assert starry["pollution_score"] < urban["pollution_score"] - 35.0
    assert starry["bortle_class"] < urban["bortle_class"]
    assert starry["sky_metrics"]["star_points_detected"] >= 50
    assert urban["sky_metrics"]["warm_glow_index"] > starry["sky_metrics"]["warm_glow_index"]


def test_pollution_varies_with_actual_brightness_for_same_class():
    dark = _make_dark_starry_sky()
    bright = _make_bright_urban_sky()
    same_probs = {"clear": 0.90, "star_photos": 0.05, "partly_cloudy": 0.03, "cloudy": 0.02}
    res_dark = estimate_light_pollution(dark, class_probabilities=same_probs)
    res_bright = estimate_light_pollution(bright, class_probabilities=same_probs)

    assert res_dark["pollution_score"] != res_bright["pollution_score"]
    assert res_dark["pollution_score"] < res_bright["pollution_score"]
    assert res_dark["estimation_method"] == "hybrid_sky_brightness_and_model_probabilities"


def test_extract_sky_brightness_metrics_keys():
    metrics = extract_sky_brightness_metrics(_make_dark_starry_sky())
    expected = {
        "mean_luminance",
        "median_luminance",
        "p90_luminance",
        "p10_luminance",
        "glare_fraction_pct",
        "zenith_luminance",
        "horizon_luminance",
        "horizon_glow_ratio",
        "warm_glow_index",
        "star_points_detected",
        "star_visibility_index",
    }
    assert expected.issubset(metrics.keys())
