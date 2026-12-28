"""Help & Guide page — plain-English explanation of every feature and metric."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from ui.theme import page_header, term_card


def render() -> None:
    page_header(
        "Documentation",
        "Help & Guide",
        "Plain-English explanations of how to use HikariLens, every feature, every score, and what each result means.",
    )

    tab_use, tab_results, tab_metrics, tab_tips = st.tabs(
        ["How to Use", "Sky Classes & Scores", "Telemetry & Grad-CAM", "Model Metrics & Tips"]
    )

    with tab_use:
        st.markdown("##### Quick Start in 4 Steps")
        s1, s2, s3, s4 = st.columns(4, gap="medium")
        with s1:
            term_card("01 · Open Analyze", "Click **Analyze** in the top navigation bar to open the Sky Studio.")
        with s2:
            term_card("02 · Upload Photo", "Drop any JPG, PNG, or WebP night-sky image (up to 25 MB). Keep the sky mostly in the upper part of the image.")
        with s3:
            term_card("03 · Run Analysis", "Click **Analyze Sky →**. The AI predicts the sky class, measures real brightness, and builds a Grad-CAM map.")
        with s4:
            term_card("04 · Review & Save", "Inspect your Bortle class and brightness breakdown. Every run is automatically saved on the **History** page.")

        st.markdown("<div style='height: 16px'></div>", unsafe_allow_html=True)
        st.markdown("##### What Each Page Is For")
        p1, p2, p3, p4 = st.columns(4, gap="medium")
        with p1:
            term_card("Home", "Overview of HikariLens, active model accuracy, dataset size, and your latest analyses.")
        with p2:
            term_card("Analyze", "The main tool where you upload photos, toggle Grad-CAM heatmaps, and read full sky reports.")
        with p3:
            term_card("Results", "Technical proof of model quality: confusion matrix, training curves, model comparison, and tuning grid.")
        with p4:
            term_card("History", "Searchable log of every saved prediction with class filters, charts, CSV export, and delete.")

    with tab_results:
        st.markdown("##### The 4 Sky Classes")
        c1, c2, c3, c4 = st.columns(4, gap="medium")
        with c1:
            term_card("Star Photos", "Dark night skies packed with visible stars or the Milky Way. Usually very low light pollution.")
        with c2:
            term_card("Clear", "Mostly cloud-free night or twilight sky with fewer dense stars, moonlight, or mild city skyglow.")
        with c3:
            term_card("Partly Cloudy", "Mix of open sky and scattered/broken clouds. Some stars or moon may still peek through.")
        with c4:
            term_card("Cloudy", "Heavy or overcast cloud cover. Clouds trap and bounce artificial lights back down, raising skyglow.")

        st.markdown("<div style='height: 16px'></div>", unsafe_allow_html=True)
        r1, r2 = st.columns(2, gap="medium")
        with r1:
            term_card(
                "Confidence (%)",
                "How sure the AI is about its top choice. For example, <b>90%</b> means it is strongly confident; <b>45%</b> means the photo sits between two classes (like a starry sky with a cloud streak).",
            )
        with r2:
            term_card(
                "Light Pollution Index (0–100)",
                "A continuous score where <b>0</b> is a pristine dark sky and <b>100</b> is a heavily lit inner-city sky. <b>75%</b> comes from actual sky-brightness measurements in your photo and <b>25%</b> from the AI's class probabilities.",
            )

        st.markdown("<div style='height: 12px'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("##### Bortle Scale Reference (Classes 1–9)")
            bortle_df = pd.DataFrame([
                {"Bortle": "Class 1", "Score Range": "0 – 11", "Sky Type": "Excellent dark-sky site", "What you see": "Milky Way casts shadows; thousands of stars visible."},
                {"Bortle": "Class 2", "Score Range": "12 – 23", "Sky Type": "Typical truly dark site", "What you see": "Rich Milky Way detail; faint airglow near horizon."},
                {"Bortle": "Class 3", "Score Range": "24 – 35", "Sky Type": "Rural sky", "What you see": "Some glow on horizon; Milky Way still striking."},
                {"Bortle": "Class 4", "Score Range": "36 – 47", "Sky Type": "Rural / suburban transition", "What you see": "Light domes visible over nearby towns."},
                {"Bortle": "Class 5", "Score Range": "48 – 59", "Sky Type": "Suburban sky", "What you see": "Milky Way looks faint or washed out overhead."},
                {"Bortle": "Class 6", "Score Range": "60 – 71", "Sky Type": "Bright suburban sky", "What you see": "Grayish sky; only brighter constellations stand out."},
                {"Bortle": "Class 7", "Score Range": "72 – 83", "Sky Type": "Suburban / urban transition", "What you see": "Strong orange/white skyglow across most of the sky."},
                {"Bortle": "Class 8", "Score Range": "84 – 92", "Sky Type": "City sky", "What you see": "Sky glows bright; only major stars and planets visible."},
                {"Bortle": "Class 9", "Score Range": "93 – 100", "Sky Type": "Inner-city sky", "What you see": "Severe skyglow; Moon, planets, and brightest stars only."},
            ])
            st.dataframe(bortle_df, width="stretch", hide_index=True)

    with tab_metrics:
        st.markdown("##### Photometric Telemetry Explained")
        t1, t2, t3 = st.columns(3, gap="medium")
        with t1:
            term_card("Mean & Median Luminance", "Average and middle brightness of the upper 70% of your image. Median ignores tiny bright stars, making it great for measuring true background skyglow.")
            term_card("Glare Fraction (%)", "Percentage of pixels that are very bright or blown out (for example, direct streetlights, floodlights, or bright clouds).")
        with t2:
            term_card("Zenith vs Horizon Luminance", "<b>Zenith</b> is the top of the sky (straight up). <b>Horizon</b> is lower down near the ground. Light-polluted cities make the horizon much brighter than the zenith.")
            term_card("Horizon Glow Ratio", "Horizon brightness divided by zenith brightness. Values well above <b>1.0×</b> suggest an artificial light dome rising from the city edge.")
        with t3:
            term_card("Warm Amber Index", "Compares red/orange light to blue light. Positive values point to warm sodium streetlights or urban haze; negative values mean a cooler blue/night sky.")
            term_card("Stars Detected & Visibility", "Counts sharp, isolated pinpoint light spots against a darker local background. More visible stars indicate a clearer, darker sky and lower the pollution estimate.")

        st.markdown("<div style='height: 16px'></div>", unsafe_allow_html=True)
        term_card(
            "How to Read a Grad-CAM Heatmap",
            "Grad-CAM highlights which regions of your photo mattered most to the AI's decision. "
            "<b>Warm colors (red / orange / yellow)</b> mean <i>high influence</i> — the model focused strongly there (for example, a cloud bank, horizon glow, or starry region). "
            "<b>Cool colors (blue / purple)</b> mean <i>low influence</i>. "
            "Adjust the <b>Heatmap Opacity</b> slider in Analyze to inspect the original image underneath.",
        )

    with tab_tips:
        st.markdown("##### Understanding the Numbers on the Results Page")
        m1, m2, m3 = st.columns(3, gap="medium")
        with m1:
            term_card("Accuracy", "Overall percentage of test images the AI predicted correctly (currently <b>73.5%</b> across 472 untouched test photos).")
            term_card("Precision", "When the model predicts a class (e.g., Cloudy), how often it is actually right. High precision means few false alarms.")
        with m2:
            term_card("Recall", "Out of all real examples of a class in the test set, how many the model successfully caught.")
            term_card("F1-Score", "A single combined score balancing Precision and Recall (best = 1.00). Useful when checking fairness across all 4 classes.")
        with m3:
            term_card("Confusion Matrix", "A grid showing <b>true labels (rows)</b> vs <b>predicted labels (columns)</b>. Dark diagonal squares are correct answers; off-diagonal squares show which classes get mixed up.")
            term_card("ROC-AUC & Log Loss", "<b>ROC-AUC</b> measures how well the model separates classes (closer to 1.0 is better). <b>Log Loss</b> measures how trustworthy its confidence % is (lower is better).")

        st.markdown("<div style='height: 16px'></div>", unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("##### Tips for Accurate Results")
            st.write(
                "- **Frame mostly sky:** Try to keep buildings, trees, and bright ground lamps out of the upper 70% of the photo.\n"
                "- **Use original photos:** Avoid screenshots with white borders or compressed social-media crops.\n"
                "- **Long exposure warning:** Very long camera exposures make a dark sky look brighter, which can raise the estimated light pollution score.\n"
                "- **Remember adjacent classes:** A clear night with faint wisps of cloud may split probability between `Clear`, `Star Photos`, and `Partly Cloudy` — that's completely normal."
            )
