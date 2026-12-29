"""Analyze Sky studio — full-width balanced upload & results layout."""

from __future__ import annotations

import time

import numpy as np
import pandas as pd
import streamlit as st

from src.pollution import estimate_light_pollution
from src.preprocessing import load_rgb_image_bytes, prepare_image_for_model
from ui.theme import (
    bortle_pill_class,
    get_active_version,
    get_history_store,
    kpi_card,
    load_registered_model,
    page_header,
    pollution_gauge_html,
)


def render() -> None:
    page_header(
        "Sky Studio",
        "Analyze Sky",
        "Upload a night-sky photo to classify conditions, measure real sky brightness, and view Grad-CAM focus.",
    )

    active_ver, reg = get_active_version()
    versions = sorted(reg.get("versions", {}).keys(), reverse=True)
    if not versions:
        st.error("No trained model found. Run `python scripts/train_pipeline.py` first.")
        return

    with st.container(border=True):
        c1, c2, c3 = st.columns([1.2, 1.0, 1.3], vertical_alignment="center")
        with c1:
            default_idx = versions.index(active_ver) if active_ver in versions else 0
            selected_version = st.selectbox("Model Version", versions, index=default_idx)
        with c2:
            show_gradcam = st.toggle("Show Grad-CAM Heatmap", value=True)
        with c3:
            alpha = st.slider("Heatmap Opacity", 0.15, 0.75, 0.42, 0.05, disabled=not show_gradcam)

    model, label_map, meta, _ = load_registered_model(selected_version)
    index_to_class = {int(v): k for k, v in label_map.items()}
    img_size = tuple(meta.get("img_size", [160, 160]))

    st.markdown("<div style='height: 12px'></div>", unsafe_allow_html=True)
    col_left, col_right = st.columns([1, 1.35], gap="large")

    with col_left:
        with st.container(border=True):
            st.markdown("##### 1 · Upload Night-Sky Photo")
            uploaded = st.file_uploader(
                "Drop a JPG, PNG, or WebP night-sky image",
                type=["jpg", "jpeg", "png", "webp"],
                label_visibility="collapsed",
            )
            if uploaded:
                raw_bytes = uploaded.getvalue()
                img_rgb = load_rgb_image_bytes(raw_bytes)
                st.image(img_rgb, caption=f"{uploaded.name} · {img_rgb.shape[1]}×{img_rgb.shape[0]} px", width="stretch")
                run_btn = st.button("Analyze Sky →", type="primary", width="stretch")
            else:
                img_rgb = None
                run_btn = False
                st.caption(
                    "For the most accurate results:\n"
                    "- Keep the open sky in the upper 70% of the frame\n"
                    "- Avoid rotated screenshots or heavy flash glare\n"
                    "- Formats: JPG, PNG, WebP (up to 25 MB)"
                )

    with col_right:
        if not uploaded:
            with st.container(border=True):
                st.markdown("##### 2 · Results")
                st.info("Upload a photo on the left and click **Analyze Sky** to see the classification, light pollution score, Bortle class, and Grad-CAM map.")
            return

        if run_btn:
            with st.spinner("Analyzing sky conditions, brightness, and Grad-CAM focus..."):
                from src.gradcam import compute_gradcam_heatmap, overlay_gradcam, summarize_heatmap_focus

                t0 = time.perf_counter()
                batch = prepare_image_for_model(img_rgb, img_size)
                if show_gradcam:
                    heatmap, pred_idx, probs_arr = compute_gradcam_heatmap(model, batch)
                    overlay = overlay_gradcam(img_rgb, heatmap, alpha=alpha)
                    focus = summarize_heatmap_focus(heatmap)
                else:
                    probs_arr = model.predict(batch, verbose=0)[0]
                    pred_idx = int(np.argmax(probs_arr))
                    overlay = None
                    focus = None

                pred_class = index_to_class[pred_idx]
                confidence = float(probs_arr[pred_idx])
                probabilities = {index_to_class[i]: round(float(probs_arr[i]), 4) for i in range(len(probs_arr))}
                pollution = estimate_light_pollution(img_rgb, class_probabilities=probabilities)
                latency_ms = (time.perf_counter() - t0) * 1000.0

                record_id = get_history_store().add_record(
                    source="streamlit",
                    filename=uploaded.name,
                    model_version=selected_version,
                    predicted_class=pred_class,
                    confidence=confidence,
                    probabilities=probabilities,
                    pollution_score=pollution["pollution_score"],
                    bortle_class=pollution["bortle_class"],
                    bortle_label=pollution["bortle_label"],
                    sky_metrics=pollution["sky_metrics"],
                    latency_ms=latency_ms,
                )

                st.session_state["last_analysis"] = {
                    "filename": uploaded.name,
                    "record_id": record_id,
                    "version": selected_version,
                    "arch": meta.get("architecture"),
                    "pred_class": pred_class,
                    "confidence": confidence,
                    "probabilities": probabilities,
                    "pollution": pollution,
                    "overlay": overlay,
                    "focus": focus,
                    "latency_ms": latency_ms,
                    "original": img_rgb,
                }

        res = st.session_state.get("last_analysis")
        if not res or res["filename"] != uploaded.name:
            with st.container(border=True):
                st.markdown("##### 2 · Ready to Run")
                st.caption("Click **Analyze Sky →** on the left to generate your full sky report.")
            return

        pol = res["pollution"]
        k1, k2, k3 = st.columns(3)
        with k1:
            kpi_card("Sky Type", res["pred_class"].replace("_", " ").title(), f"{res['version']} · {res['arch']}")
        with k2:
            kpi_card("Confidence", f"{res['confidence'] * 100:.1f}%", f"Saved as #{res['record_id']}")
        with k3:
            kpi_card("Pollution Index", f"{pol['pollution_score']:.1f}", f"of 100 · {res['latency_ms']:.0f} ms")

        st.markdown("<div style='height: 12px'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            pill_cls = bortle_pill_class(pol["bortle_class"])
            st.markdown(
                f"""
                <div style="display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px;">
                    <span style="font-size:11.5px; letter-spacing:0.11em; text-transform:uppercase; color:#c8b8f2;">Light Pollution & Bortle Scale</span>
                    <span class="hl-pill {pill_cls}">Bortle Class {pol['bortle_class']} · {pol['bortle_label']}</span>
                </div>
                {pollution_gauge_html(pol['pollution_score'])}
                <div style="font-size:12px; color:#9e93ba; margin-top:8px;">
                    Pixel brightness score: <b>{pol['image_brightness_score']:.1f}</b> (75%) ·
                    Class context: <b>{pol['class_context_score']:.1f}</b> (25%) — see <b>Help</b> for what each score means.
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            st.markdown("##### Class Probabilities")
            prob_df = pd.DataFrame(
                [
                    {"Sky Class": k.replace("_", " ").title(), "Probability": v}
                    for k, v in sorted(res["probabilities"].items(), key=lambda kv: kv[1], reverse=True)
                ]
            ).set_index("Sky Class")
            st.bar_chart(prob_df, color="#a78bfa", height=220)

        if res["overlay"] is not None:
            with st.container(border=True):
                st.markdown("##### Grad-CAM Attention Map")
                v1, v2 = st.columns(2, gap="medium")
                v1.image(res["original"], caption="Original Sky", width="stretch")
                v2.image(
                    res["overlay"],
                    caption=f"Peak focus: {res['focus']['focus_region']} ({res['focus']['high_activation_area_pct']:.1f}% high activation)",
                    width="stretch",
                )

        with st.expander("Photometric Telemetry (Raw Sky-Brightness Measurements)", expanded=False):
            sm = pol["sky_metrics"]
            t1, t2, t3 = st.columns(3)
            t1.metric("Mean Luminance", f"{sm['mean_luminance']}%")
            t1.metric("Median Background", f"{sm['median_luminance']}%")
            t1.metric("Glare Fraction", f"{sm['glare_fraction_pct']}%")
            t2.metric("Zenith Luminance", f"{sm['zenith_luminance']}%")
            t2.metric("Horizon Luminance", f"{sm['horizon_luminance']}%")
            t2.metric("Horizon Glow Ratio", f"{sm['horizon_glow_ratio']}×")
            t3.metric("Warm Amber Index", f"{sm['warm_glow_index']}")
            t3.metric("Stars Detected", f"{sm['star_points_detected']}")
            t3.metric("Star Visibility", f"{sm['star_visibility_index']}/100")
