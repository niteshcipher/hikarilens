"""Full-screen editorial landing page (Home)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import SPLITS_FILE
from ui.theme import get_active_version, get_history_store, navigate_to, term_card


CELESTIAL_HERO_SVG = """
<svg viewBox="0 0 540 420" fill="none" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:100%;">
  <defs>
    <radialGradient id="mist1" cx="72%" cy="50%" r="54%">
      <stop offset="0%" stop-color="#a78bfa" stop-opacity="0.46"/>
      <stop offset="48%" stop-color="#6d28d9" stop-opacity="0.20"/>
      <stop offset="100%" stop-color="#08070d" stop-opacity="0"/>
    </radialGradient>
    <linearGradient id="silk1" x1="0%" y1="100%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#4c1d95" stop-opacity="0"/>
      <stop offset="44%" stop-color="#a78bfa" stop-opacity="0.34"/>
      <stop offset="80%" stop-color="#ede9fe" stop-opacity="0.48"/>
      <stop offset="100%" stop-color="#6d28d9" stop-opacity="0.06"/>
    </linearGradient>
    <linearGradient id="silk2" x1="10%" y1="0%" x2="90%" y2="100%">
      <stop offset="0%" stop-color="#c4b5fd" stop-opacity="0.30"/>
      <stop offset="60%" stop-color="#5b21b6" stop-opacity="0.16"/>
      <stop offset="100%" stop-color="#08070d" stop-opacity="0"/>
    </linearGradient>
    <linearGradient id="starGrad" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#ffffff"/>
      <stop offset="48%" stop-color="#c4b5fd"/>
      <stop offset="100%" stop-color="#7c3aed"/>
    </linearGradient>
  </defs>
  <ellipse cx="380" cy="215" rx="220" ry="175" fill="url(#mist1)" style="animation: hl-nebula-drift 12s ease-in-out infinite alternate;"/>
  <g style="animation: hl-silk-float 9s ease-in-out infinite;">
    <path d="M210 430 C285 315, 340 288, 415 208 C475 142, 495 68, 550 10 L550 430 Z" fill="url(#silk1)"/>
    <path d="M275 430 C325 328, 385 262, 460 175 C500 128, 520 92, 555 72 L555 430 Z" fill="url(#silk2)"/>
    <path d="M222 426 C296 312, 355 282, 428 198 C482 136, 505 84, 548 28" stroke="#ddd6fe" stroke-opacity="0.34" stroke-width="1"/>
    <path d="M262 428 C328 326, 388 268, 460 188 C498 144, 520 108, 550 84" stroke="#c4b5fd" stroke-opacity="0.22" stroke-width="0.9"/>
  </g>
  <g style="transform-origin: 195px 175px; animation: hl-orbit-cw 65s linear infinite;">
    <circle cx="195" cy="175" r="168" stroke="#d8c6ff" stroke-opacity="0.16" stroke-width="0.9" stroke-dasharray="14 8"/>
    <circle cx="363" cy="175" r="2.6" fill="#ede9fe" opacity="0.9"/>
  </g>
  <g style="transform-origin: 195px 175px; animation: hl-orbit-ccw 42s linear infinite;">
    <circle cx="195" cy="175" r="118" stroke="#d8c6ff" stroke-opacity="0.11" stroke-width="0.8" stroke-dasharray="6 10"/>
    <circle cx="77" cy="175" r="2.0" fill="#c4b5fd" opacity="0.8"/>
  </g>
  <line x1="15" y1="175" x2="350" y2="175" stroke="#e9d5ff" stroke-opacity="0.16" stroke-width="0.8"/>
  <g transform="translate(195,175)">
    <g style="animation: hl-star-pulse 4.8s ease-in-out infinite;">
      <path d="M0 -122 L4.5 -9 L114 0 L4.5 9 L0 122 L-4.5 9 L-114 0 L-4.5 -9 Z" fill="url(#starGrad)" opacity="0.95"/>
      <path d="M0 -38 L3 -4.5 L38 0 L3 4.5 L0 38 L-3 4.5 L-38 0 L-3 -4.5 Z" fill="#ffffff" opacity="0.88" transform="rotate(45)"/>
      <circle cx="0" cy="0" r="4" fill="#ffffff"/>
    </g>
  </g>
  <circle cx="345" cy="108" r="2.2" fill="#ede9fe" opacity="0.85" style="animation: hl-twinkle 3.6s ease-in-out infinite alternate;"/>
  <circle cx="110" cy="330" r="1.8" fill="#c4b5fd" opacity="0.72" style="animation: hl-twinkle 4.9s ease-in-out infinite alternate;"/>
  <circle cx="305" cy="300" r="1.5" fill="#e9d5ff" opacity="0.62" style="animation: hl-twinkle 5.5s ease-in-out infinite alternate;"/>
</svg>
"""


def render() -> None:
    active_ver, reg = get_active_version()
    meta = reg.get("versions", {}).get(active_ver, {}) if active_ver else {}
    summary = meta.get("summary_metrics", {})
    stats = get_history_store().get_stats()

    dataset_total = "3,144"
    if SPLITS_FILE.exists():
        try:
            dataset_total = f"{len(pd.read_csv(SPLITS_FILE)):,}"
        except Exception:
            pass

    st.markdown(
        f"""
        <div class="hl-hero">
            <div class="hl-hero-art">{CELESTIAL_HERO_SVG}</div>
            <div class="hl-hero-inner">
                <div class="hl-hero-meta">
                    <span>✦ NIGHT SKY ANALYZER</span>
                    <span>·</span>
                    <span>MODEL {(active_ver or "V1").upper()}</span>
                    <span>·</span>
                    <span>{(meta.get("architecture") or "EFFICIENTNETB0").upper()}</span>
                </div>
                <h1 class="hl-hero-title">Hikari<br/>Lens</h1>
                <div class="hl-hero-rule"></div>
                <p class="hl-hero-desc">
                    An AI night-sky observatory that classifies sky conditions, measures real
                    photometric light pollution on the Bortle scale, and highlights the exact
                    sky regions behind every prediction using Grad-CAM.
                </p>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta1, cta2, cta3, _ = st.columns([1.4, 1.3, 1.2, 4.1], gap="small")
    with cta1:
        if st.button("Analyze a Sky Photo →", type="primary", width="stretch"):
            navigate_to("analyze")
    with cta2:
        if st.button("View Model Results", type="secondary", width="stretch"):
            navigate_to("results")
    with cta3:
        if st.button("Help & Guide", type="secondary", width="stretch"):
            navigate_to("help")

    acc_txt = f"{summary['accuracy'] * 100:.1f}%" if summary.get("accuracy") is not None else "—"
    f1_txt = f"{summary['f1_macro']:.2f}" if summary.get("f1_macro") is not None else "—"
    st.markdown(
        f"""
        <div class="hl-stat-strip">
            <div class="hl-stat-item">
                <div class="hl-stat-label">Test Accuracy</div>
                <div class="hl-stat-value">{acc_txt}</div>
                <div class="hl-stat-sub">Held-out test set (n=472)</div>
            </div>
            <div class="hl-stat-item">
                <div class="hl-stat-label">Macro F1-Score</div>
                <div class="hl-stat-value">{f1_txt}</div>
                <div class="hl-stat-sub">Balanced across 4 sky classes</div>
            </div>
            <div class="hl-stat-item">
                <div class="hl-stat-label">Clean Dataset</div>
                <div class="hl-stat-value">{dataset_total}</div>
                <div class="hl-stat-sub">Deduplicated night-sky images</div>
            </div>
            <div class="hl-stat-item">
                <div class="hl-stat-label">Saved Analyses</div>
                <div class="hl-stat-value">{stats['total_predictions']}</div>
                <div class="hl-stat-sub">Recorded in local history</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("##### What HikariLens Does")
    f1, f2, f3 = st.columns(3, gap="medium")
    with f1:
        term_card(
            "Sky Classification",
            "Identifies Clear, Cloudy, Partly Cloudy, and Star Photos using a fine-tuned EfficientNetB0 model trained on 3,144 cleaned night-sky images.",
        )
    with f2:
        term_card(
            "Real Light Pollution",
            "Reads actual pixel luminance, horizon-to-zenith glow, glare, amber cast, and visible stars to compute a 0–100 index and Bortle Class (1–9).",
        )
    with f3:
        term_card(
            "Grad-CAM Focus",
            "Overlays a visual attention map on your photo so you can immediately verify whether the AI looked at stars, clouds, or city glow.",
        )

    recent = get_history_store().list_records(limit=5)
    if recent:
        st.markdown("<div style='height: 18px'></div>", unsafe_allow_html=True)
        st.markdown("##### Recent Analyses")
        recent_df = pd.DataFrame([
            {
                "Time (UTC)": r["created_at"][:19].replace("T", " "),
                "File": r["filename"] or "—",
                "Prediction": r["predicted_class"].replace("_", " ").title(),
                "Confidence": f"{r['confidence'] * 100:.1f}%",
                "Pollution": f"{r['pollution_score']:.1f}/100",
                "Bortle": f"Class {r['bortle_class']}",
            }
            for r in recent
        ])
        st.dataframe(recent_df, width="stretch", hide_index=True)
