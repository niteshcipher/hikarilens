"""Shared full-screen celestial obsidian & violet-silk design system."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.history import PredictionHistoryStore
from src.registry import get_version_paths, list_versions


CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,400;0,500;0,600;0,700;1,400&family=Inter:wght@300;400;500;600&display=swap');

/* Hide default Streamlit chrome & sidebar so the app looks like a real website */
#MainMenu { visibility: hidden; height: 0; }
footer { visibility: hidden; height: 0; }
header[data-testid="stHeader"] { display: none !important; }
section[data-testid="stSidebar"] { display: none !important; }
button[data-testid="stSidebarCollapsedControl"] { display: none !important; }
[data-testid="collapsedControl"] { display: none !important; }

/* Full-screen void-obsidian canvas with subtle violet mist & fine film grain */
html, body, [data-testid="stAppViewContainer"], .stApp {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    background-color: #08070d !important;
    background-image:
        radial-gradient(1100px 680px at 88% 12%, rgba(124, 58, 237, 0.22), transparent 56%),
        radial-gradient(760px 580px at 8% 88%, rgba(76, 29, 149, 0.17), transparent 60%),
        radial-gradient(520px 380px at 76% 74%, rgba(167, 139, 250, 0.08), transparent 62%),
        url("data:image/svg+xml,%3Csvg viewBox='0 0 240 240' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.92' numOctaves='2' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23n)' opacity='0.032'/%3E%3C/svg%3E");
    background-attachment: fixed;
    color: #f1ebff;
}

/* Ambient twinkling starfield layer (non-blocking) */
[data-testid="stAppViewContainer"]::before {
    content: "";
    position: fixed;
    inset: 0;
    pointer-events: none;
    z-index: 0;
    background-image:
        radial-gradient(1.4px 1.4px at 14% 22%, rgba(245, 240, 255, 0.72), transparent),
        radial-gradient(1.2px 1.2px at 28% 68%, rgba(196, 181, 253, 0.58), transparent),
        radial-gradient(1.5px 1.5px at 42% 16%, rgba(255, 255, 255, 0.65), transparent),
        radial-gradient(1px 1px at 61% 42%, rgba(221, 214, 254, 0.55), transparent),
        radial-gradient(1.4px 1.4px at 74% 82%, rgba(196, 181, 253, 0.62), transparent),
        radial-gradient(1.6px 1.6px at 86% 29%, rgba(255, 255, 255, 0.70), transparent),
        radial-gradient(1px 1px at 92% 64%, rgba(216, 198, 255, 0.50), transparent),
        radial-gradient(1.1px 1.1px at 8% 52%, rgba(237, 233, 254, 0.55), transparent),
        radial-gradient(1.3px 1.3px at 51% 90%, rgba(167, 139, 250, 0.62), transparent);
    animation: hl-twinkle 7s ease-in-out infinite alternate;
}

/* Ambient breathing violet nebula wash */
[data-testid="stAppViewContainer"]::after {
    content: "";
    position: fixed;
    top: -12%;
    right: -8%;
    width: 56vw;
    height: 56vw;
    max-width: 820px;
    max-height: 820px;
    pointer-events: none;
    z-index: 0;
    background: radial-gradient(circle, rgba(139, 92, 246, 0.14) 0%, rgba(76, 29, 149, 0.06) 42%, transparent 70%);
    filter: blur(40px);
    animation: hl-nebula-drift 14s ease-in-out infinite alternate;
}

/* Keyframes */
@keyframes hl-fade-up {
    from { opacity: 0; transform: translateY(18px); }
    to { opacity: 1; transform: translateY(0); }
}
@keyframes hl-fade-in {
    from { opacity: 0; }
    to { opacity: 1; }
}
@keyframes hl-rule-expand {
    from { transform: scaleX(0); opacity: 0; }
    to { transform: scaleX(1); opacity: 1; }
}
@keyframes hl-twinkle {
    0% { opacity: 0.38; transform: scale(1); }
    50% { opacity: 0.85; transform: scale(1.015); }
    100% { opacity: 0.48; transform: scale(1); }
}
@keyframes hl-nebula-drift {
    0% { transform: translate(0px, 0px) scale(1); opacity: 0.72; }
    100% { transform: translate(-42px, 34px) scale(1.12); opacity: 1; }
}
@keyframes hl-status-pulse {
    0%, 100% { box-shadow: 0 0 8px #a78bfa; opacity: 1; }
    50% { box-shadow: 0 0 18px #e9d5ff, 0 0 28px #7c3aed; opacity: 0.72; }
}
@keyframes hl-star-pulse {
    0%, 100% { transform: scale(1) rotate(0deg); opacity: 0.92; }
    50% { transform: scale(1.055) rotate(2deg); opacity: 1; }
}
@keyframes hl-orbit-cw {
    from { transform: rotate(0deg); }
    to { transform: rotate(360deg); }
}
@keyframes hl-orbit-ccw {
    from { transform: rotate(360deg); }
    to { transform: rotate(0deg); }
}
@keyframes hl-silk-float {
    0%, 100% { transform: translateY(0px) translateX(0px); opacity: 0.88; }
    50% { transform: translateY(-10px) translateX(-6px); opacity: 1; }
}
@keyframes hl-marker-glow {
    0%, 100% { box-shadow: 0 0 12px rgba(196, 181, 253, 0.75); }
    50% { box-shadow: 0 0 22px rgba(233, 213, 255, 0.98), 0 0 34px rgba(139, 92, 246, 0.65); }
}
@keyframes hl-shimmer {
    from { left: -60%; }
    to { left: 130%; }
}

/* Respect user accessibility preference */
@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        transition-duration: 0.01ms !important;
    }
}

/* Smooth horizontal scroll for wide tab bars on small screens */
div[data-baseweb="tab-list"] {
    overflow-x: auto !important;
    overflow-y: hidden !important;
    flex-wrap: nowrap !important;
    -webkit-overflow-scrolling: touch;
    scrollbar-width: none;
}
div[data-baseweb="tab-list"]::-webkit-scrollbar { display: none; }
button[data-baseweb="tab"] {
    white-space: nowrap !important;
    flex: 0 0 auto !important;
}

/* Ensure main content sits cleanly above ambient layers */
.main, [data-testid="stMain"] {
    position: relative;
    z-index: 1;
}

/* True full-screen edge-to-edge workspace with balanced gutters */
.main .block-container,
[data-testid="stMainBlockContainer"] {
    max-width: 100% !important;
    width: 100% !important;
    padding-top: 1.1rem !important;
    padding-bottom: 3rem !important;
    padding-left: clamp(1.2rem, 3.2vw, 3.4rem) !important;
    padding-right: clamp(1.2rem, 3.2vw, 3.4rem) !important;
}

/* Typography system */
h1, h2, h3, .hl-serif {
    font-family: 'Cormorant Garamond', Georgia, serif !important;
    font-weight: 500;
    color: #f5f0ff;
    letter-spacing: -0.015em;
}
h4, h5 {
    font-family: 'Inter', sans-serif !important;
    font-weight: 500;
    letter-spacing: 0.11em;
    text-transform: uppercase;
    font-size: 11.5px !important;
    color: #c8b8f2 !important;
    margin-bottom: 0.65rem !important;
}
p, li, label, .stCaption, [data-testid="stMarkdownContainer"] p {
    font-family: 'Inter', sans-serif;
}

/* Framed top website navbar */
.hl-nav-wrap {
    padding-bottom: 14px;
    margin-bottom: 20px;
    border-bottom: 1px solid rgba(216, 198, 255, 0.13);
}
.hl-nav-brand {
    display: flex;
    align-items: center;
    gap: 10px;
    height: 40px;
}
.hl-nav-star {
    width: 30px;
    height: 30px;
    border-radius: 50%;
    border: 1px solid rgba(216, 198, 255, 0.40);
    background: radial-gradient(circle, rgba(167, 139, 250, 0.28), rgba(12, 9, 22, 0.9));
    display: inline-flex;
    align-items: center;
    justify-content: center;
    color: #f5f0ff;
    font-size: 14px;
    box-shadow: 0 0 18px rgba(139, 92, 246, 0.30);
}
.hl-nav-word {
    font-family: 'Cormorant Garamond', Georgia, serif;
    font-size: 24px;
    font-weight: 600;
    color: #f5f0ff;
    letter-spacing: 0.01em;
    line-height: 1;
}
.hl-nav-status {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 8px;
    height: 40px;
    font-size: 11px;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    color: #b7a9dc;
    white-space: nowrap;
}
.hl-nav-dot {
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: #a78bfa;
    box-shadow: 0 0 10px #a78bfa;
    display: inline-block;
    animation: hl-status-pulse 2.8s ease-in-out infinite;
}

/* Navbar pill buttons */
div.hl-nav-pills button {
    border-radius: 999px !important;
    min-height: 36px !important;
    height: 36px !important;
    padding: 0 14px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 11px !important;
    font-weight: 500 !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    white-space: nowrap !important;
}

/* Active vs inactive button styling */
button[kind="primary"] {
    position: relative !important;
    overflow: hidden !important;
    background: linear-gradient(100deg, #6d28d9 0%, #8b5cf6 52%, #a78bfa 100%) !important;
    color: #ffffff !important;
    border: 1px solid rgba(232, 221, 255, 0.45) !important;
    border-radius: 999px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 11.5px !important;
    font-weight: 500 !important;
    letter-spacing: 0.11em !important;
    text-transform: uppercase !important;
    box-shadow: 0 6px 24px rgba(124, 58, 237, 0.36) !important;
    transition: transform 0.22s cubic-bezier(0.22, 1, 0.36, 1), box-shadow 0.22s ease !important;
}
button[kind="primary"]::after {
    content: "";
    position: absolute;
    top: 0;
    left: -60%;
    width: 45%;
    height: 100%;
    background: linear-gradient(90deg, transparent, rgba(255, 255, 255, 0.32), transparent);
    transform: skewX(-22deg);
    pointer-events: none;
}
button[kind="primary"]:hover {
    transform: translateY(-2px);
    box-shadow: 0 12px 34px rgba(139, 92, 246, 0.52) !important;
}
button[kind="primary"]:hover::after {
    animation: hl-shimmer 0.72s ease;
}
button[kind="secondary"] {
    background: rgba(15, 11, 26, 0.55) !important;
    color: #d8ccef !important;
    border: 1px solid rgba(216, 198, 255, 0.18) !important;
    border-radius: 999px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 11.5px !important;
    font-weight: 500 !important;
    letter-spacing: 0.10em !important;
    text-transform: uppercase !important;
    transition: all 0.15s ease !important;
}
button[kind="secondary"]:hover {
    border-color: rgba(216, 198, 255, 0.42) !important;
    background: rgba(167, 139, 250, 0.12) !important;
    color: #ffffff !important;
}

/* Full-screen editorial landing hero */
.hl-hero {
    position: relative;
    overflow: hidden;
    min-height: 58vh;
    display: flex;
    flex-direction: column;
    justify-content: center;
    border: 1px solid rgba(216, 198, 255, 0.18);
    border-radius: 18px;
    background:
        radial-gradient(640px 440px at 84% 48%, rgba(124, 58, 237, 0.34), transparent 62%),
        radial-gradient(460px 320px at 66% 90%, rgba(167, 139, 250, 0.16), transparent 64%),
        linear-gradient(135deg, #0b0912 0%, #08070e 58%, #130c25 100%);
    padding: clamp(2.2rem, 5vw, 4.4rem) clamp(2rem, 5vw, 4.6rem);
    margin-bottom: 18px;
    box-shadow: 0 28px 70px rgba(0, 0, 0, 0.58);
    animation: hl-fade-in 0.7s ease-out both;
}
.hl-hero-inner {
    position: relative;
    z-index: 2;
    max-width: 680px;
}
.hl-hero-meta {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 12px;
    font-family: 'Inter', sans-serif;
    font-size: 11px;
    letter-spacing: 0.19em;
    text-transform: uppercase;
    color: #c2b2e8;
    margin-bottom: 22px;
    animation: hl-fade-up 0.65s cubic-bezier(0.22, 1, 0.36, 1) 0.06s both;
}
.hl-hero-title {
    font-family: 'Cormorant Garamond', Georgia, serif !important;
    font-size: clamp(4.2rem, 8.2vw, 7.2rem) !important;
    font-weight: 500 !important;
    line-height: 0.90 !important;
    letter-spacing: -0.025em !important;
    margin: 0 0 22px 0 !important;
    background: linear-gradient(135deg, #ffffff 10%, #e1d4ff 52%, #a78bfa 95%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: hl-fade-up 0.85s cubic-bezier(0.22, 1, 0.36, 1) 0.16s both;
}
.hl-hero-rule {
    width: 140px;
    height: 1px;
    transform-origin: left center;
    background: linear-gradient(90deg, rgba(232, 221, 255, 0.72), transparent);
    margin: 0 0 18px 0;
    animation: hl-rule-expand 0.9s cubic-bezier(0.22, 1, 0.36, 1) 0.36s both;
}
.hl-hero-desc {
    font-family: 'Inter', sans-serif;
    font-size: 15px;
    font-weight: 300;
    color: #b7acce;
    line-height: 1.7;
    margin: 0;
    max-width: 540px;
    animation: hl-fade-up 0.8s cubic-bezier(0.22, 1, 0.36, 1) 0.42s both;
}
.hl-hero-art {
    position: absolute;
    right: -12px;
    top: -12px;
    bottom: -12px;
    width: 52%;
    z-index: 1;
    pointer-events: none;
}

/* Editorial horizontal stat strip */
.hl-stat-strip {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    border: 1px solid rgba(216, 198, 255, 0.15);
    border-radius: 14px;
    background: rgba(13, 10, 22, 0.72);
    backdrop-filter: blur(8px);
    overflow: hidden;
    margin: 14px 0 26px 0;
    animation: hl-fade-up 0.75s cubic-bezier(0.22, 1, 0.36, 1) 0.25s both;
}
.hl-stat-item {
    padding: 20px 24px;
    border-right: 1px solid rgba(216, 198, 255, 0.10);
    transition: background 0.25s ease;
}
.hl-stat-item:hover {
    background: rgba(167, 139, 250, 0.06);
}
.hl-stat-item:last-child { border-right: none; }
.hl-stat-label {
    font-size: 10px;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.16em;
    color: #9e93ba;
    margin-bottom: 6px;
}
.hl-stat-value {
    font-family: 'Cormorant Garamond', Georgia, serif;
    font-size: 38px;
    font-weight: 600;
    color: #f6f2ff;
    line-height: 1.05;
}
.hl-stat-sub {
    font-size: 11.5px;
    color: #7c7198;
    margin-top: 4px;
}


/* Consistent sub-page header */
.hl-page-header {
    display: flex;
    justify-content: space-between;
    align-items: flex-end;
    flex-wrap: wrap;
    gap: 12px;
    margin: 4px 0 22px 0;
    padding-bottom: 16px;
    border-bottom: 1px solid rgba(216, 198, 255, 0.14);
    animation: hl-fade-up 0.55s cubic-bezier(0.22, 1, 0.36, 1) both;
}
.hl-page-eyebrow {
    font-size: 10.5px;
    font-weight: 500;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: #a78bfa;
    margin-bottom: 4px;
}
.hl-page-header h1 {
    font-family: 'Cormorant Garamond', Georgia, serif !important;
    font-size: clamp(2.4rem, 3.6vw, 3.2rem) !important;
    font-weight: 500 !important;
    line-height: 1.02 !important;
    margin: 0 !important;
    background: linear-gradient(135deg, #ffffff 15%, #d6c6ff 88%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}
.hl-page-sub {
    font-size: 13.5px;
    font-weight: 300;
    color: #a195be;
    max-width: 520px;
    margin: 0;
}

/* Glass KPI card */
.hl-card {
    background: rgba(14, 11, 24, 0.72);
    border: 1px solid rgba(216, 198, 255, 0.15);
    border-radius: 12px;
    padding: 18px 20px;
    height: 100%;
    backdrop-filter: blur(8px);
    animation: hl-fade-up 0.6s cubic-bezier(0.22, 1, 0.36, 1) both;
    transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.25s ease, box-shadow 0.25s ease;
}
.hl-card:hover {
    transform: translateY(-3px);
    border-color: rgba(216, 198, 255, 0.38);
    box-shadow: 0 12px 32px rgba(109, 40, 217, 0.20);
}
.hl-card-label {
    font-size: 10px;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.15em;
    color: #9e93ba;
    margin-bottom: 6px;
}
.hl-card-value {
    font-family: 'Cormorant Garamond', Georgia, serif;
    font-size: 36px;
    font-weight: 600;
    color: #f4efff;
    line-height: 1.05;
}
.hl-card-sub {
    font-size: 11.5px;
    color: #7c7198;
    margin-top: 5px;
}

/* Help term box */
.hl-term-card {
    background: rgba(14, 11, 24, 0.68);
    border: 1px solid rgba(216, 198, 255, 0.14);
    border-radius: 12px;
    padding: 16px 18px;
    height: 100%;
    margin-bottom: 10px;
    animation: hl-fade-up 0.65s cubic-bezier(0.22, 1, 0.36, 1) both;
    transition: transform 0.25s cubic-bezier(0.22, 1, 0.36, 1), border-color 0.25s ease, box-shadow 0.25s ease;
}
.hl-term-card:hover {
    transform: translateY(-3px);
    border-color: rgba(216, 198, 255, 0.36);
    box-shadow: 0 10px 28px rgba(109, 40, 217, 0.18);
}
.hl-term-title {
    font-family: 'Cormorant Garamond', Georgia, serif;
    font-size: 22px;
    font-weight: 600;
    color: #f3eeff;
    margin-bottom: 4px;
}
.hl-term-body {
    font-size: 13px;
    font-weight: 300;
    color: #b4a9cf;
    line-height: 1.6;
}

/* Bordered Streamlit containers */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(13, 10, 22, 0.66);
    border: 1px solid rgba(216, 198, 255, 0.14) !important;
    border-radius: 14px !important;
    backdrop-filter: blur(8px);
}

/* Pills */
.hl-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-size: 11px;
    font-weight: 500;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 5px 12px;
    border-radius: 999px;
}
.hl-pill-green { color: #b7f5d0; background: rgba(34, 197, 94, 0.12); border: 1px solid rgba(134, 239, 172, 0.30); }
.hl-pill-cyan  { color: #dfd4ff; background: rgba(167, 139, 250, 0.14); border: 1px solid rgba(216, 198, 255, 0.34); }
.hl-pill-amber { color: #fde68a; background: rgba(245, 158, 11, 0.12); border: 1px solid rgba(252, 211, 77, 0.30); }
.hl-pill-rose  { color: #fecdd3; background: rgba(244, 63, 94, 0.14); border: 1px solid rgba(253, 164, 175, 0.30); }

/* Tabs styled clean & full-width */
button[data-baseweb="tab"] {
    font-family: 'Inter', sans-serif !important;
    font-size: 11.5px !important;
    font-weight: 500 !important;
    letter-spacing: 0.12em !important;
    text-transform: uppercase !important;
    color: #9e93ba !important;
    padding: 10px 18px !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #f5f0ff !important;
}
div[data-baseweb="tab-highlight"] {
    background: linear-gradient(90deg, #8b5cf6, #d8b4fe) !important;
    height: 2px !important;
}
div[data-baseweb="tab-border"] {
    background-color: rgba(216, 198, 255, 0.12) !important;
}

/* Light pollution gauge */
.hl-gauge-track {
    width: 100%;
    height: 11px;
    border-radius: 999px;
    background: linear-gradient(90deg, #34d399 0%, #a78bfa 45%, #c084fc 72%, #fb7185 100%);
    position: relative;
    margin: 14px 0 8px 0;
}
.hl-gauge-marker {
    position: absolute;
    top: -4.5px;
    width: 20px;
    height: 20px;
    border-radius: 50%;
    background: #f5f0ff;
    border: 3px solid #08070d;
    box-shadow: 0 0 14px rgba(196, 181, 253, 0.85);
    transform: translateX(-50%);
    transition: left 0.8s cubic-bezier(0.22, 1, 0.36, 1);
    animation: hl-marker-glow 2.6s ease-in-out infinite;
}
.hl-gauge-labels {
    display: flex;
    justify-content: space-between;
    font-size: 10.5px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #8b80a6;
}

/* Dropzone */
[data-testid="stFileUploaderDropzone"] {
    background: rgba(14, 11, 24, 0.65);
    border: 1px dashed rgba(216, 198, 255, 0.34);
    border-radius: 14px;
    padding: 1.5rem 1rem;
}

hr { border-color: rgba(216, 198, 255, 0.12) !important; }

/* Prevent sticky hover lift on touch devices */
@media (hover: none) {
    .hl-card:hover, .hl-term-card:hover, button[kind="primary"]:hover {
        transform: none !important;
    }
}

/* Tablet breakpoint (<= 1024px) */
@media (max-width: 1024px) {
    .main .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-left: 1.4rem !important;
        padding-right: 1.4rem !important;
    }
    .hl-hero {
        min-height: 46vh;
        padding: 2.6rem 2.2rem;
    }
    .hl-hero-title {
        font-size: clamp(3.4rem, 9vw, 5.2rem) !important;
    }
    .hl-hero-art {
        width: 58%;
        opacity: 0.62;
    }
    .hl-stat-strip {
        grid-template-columns: repeat(2, 1fr);
    }
    .hl-stat-item:nth-child(2n) {
        border-right: none;
    }
    .hl-stat-item:nth-child(1),
    .hl-stat-item:nth-child(2) {
        border-bottom: 1px solid rgba(216, 198, 255, 0.10);
    }
}

/* Mobile breakpoint (<= 768px) */
@media (max-width: 768px) {
    .main .block-container,
    [data-testid="stMainBlockContainer"] {
        padding-top: 0.75rem !important;
        padding-bottom: 2.2rem !important;
        padding-left: 0.9rem !important;
        padding-right: 0.9rem !important;
    }
    .hl-nav-brand {
        justify-content: center;
        height: 36px;
    }
    .hl-nav-word { font-size: 21px; }
    .hl-nav-status {
        justify-content: center;
        height: 24px;
        font-size: 10px;
    }
    .hl-nav-wrap {
        padding-bottom: 8px;
        margin-bottom: 14px;
    }
    div[data-testid="stColumn"]:has(.hl-nav-marker) [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap !important;
        flex-direction: row !important;
        gap: 6px !important;
        justify-content: center !important;
    }
    div[data-testid="stColumn"]:has(.hl-nav-marker) [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
        min-width: 0 !important;
        width: auto !important;
        flex: 1 1 auto !important;
    }
    div[data-testid="stColumn"]:has(.hl-nav-marker) button {
        min-height: 36px !important;
        height: 36px !important;
        padding: 0 11px !important;
        font-size: 10.5px !important;
        letter-spacing: 0.08em !important;
    }
    .hl-hero {
        min-height: auto;
        padding: 2rem 1.35rem 1.9rem 1.35rem;
        border-radius: 14px;
        margin-bottom: 14px;
    }
    .hl-hero-meta {
        font-size: 9.5px;
        letter-spacing: 0.14em;
        gap: 8px;
        margin-bottom: 14px;
    }
    .hl-hero-title {
        font-size: clamp(3rem, 13vw, 4.4rem) !important;
        line-height: 0.94 !important;
        margin-bottom: 14px !important;
    }
    .hl-hero-rule {
        width: 90px;
        margin-bottom: 12px;
    }
    .hl-hero-desc {
        font-size: 13.5px;
        line-height: 1.58;
    }
    .hl-hero-art {
        width: 100%;
        opacity: 0.30;
        right: -18%;
    }
    .hl-stat-strip {
        grid-template-columns: repeat(2, 1fr);
        margin: 12px 0 20px 0;
    }
    .hl-stat-item { padding: 14px 14px; }
    .hl-stat-value { font-size: 29px; }
    .hl-stat-label { font-size: 9px; letter-spacing: 0.12em; }
    .hl-stat-sub { font-size: 10.5px; }
    .hl-page-header {
        flex-direction: column;
        align-items: flex-start;
        gap: 6px;
        margin: 2px 0 16px 0;
        padding-bottom: 12px;
    }
    .hl-page-header h1 { font-size: 2.25rem !important; }
    .hl-page-sub { font-size: 12.5px; }
    .hl-card { padding: 14px 15px; margin-bottom: 6px; }
    .hl-card-value { font-size: 30px; }
    .hl-term-card { padding: 14px 15px; }
    .hl-term-title { font-size: 20px; }
    .hl-term-body { font-size: 12.5px; }
    button[kind="primary"],
    button[kind="secondary"] {
        min-height: 42px !important;
    }
    .hl-gauge-labels { font-size: 9.5px; letter-spacing: 0.05em; }
    button[data-baseweb="tab"] {
        font-size: 10.5px !important;
        padding: 9px 12px !important;
        letter-spacing: 0.08em !important;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border-radius: 12px !important;
    }
}

/* Extra-small phones (<= 400px) */
@media (max-width: 400px) {
    .hl-hero-title { font-size: 2.85rem !important; }
    .hl-stat-value { font-size: 25px; }
    .hl-pill { font-size: 9.5px; padding: 4px 9px; }
}
</style>
"""


def inject_theme() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def navigate_to(page_key: str) -> None:
    pages = st.session_state.get("route_pages", {})
    if page_key in pages:
        st.switch_page(pages[page_key])
    else:
        st.session_state["current_page"] = page_key
        st.rerun()


def render_top_navbar(active_page: str) -> None:
    """Render a full-width top navigation bar matching the luxury website layout."""
    active_ver, reg = get_active_version()
    summary = reg.get("versions", {}).get(active_ver, {}).get("summary_metrics", {}) if active_ver else {}
    acc_label = f" · {summary['accuracy'] * 100:.1f}%" if summary.get("accuracy") is not None else ""

    c_brand, c_spacer_l, c_nav, c_spacer_r, c_status = st.columns([1.8, 0.4, 5.0, 0.4, 1.8], vertical_alignment="center")
    with c_brand:
        st.markdown(
            '<div class="hl-nav-brand"><span class="hl-nav-star">✦</span><span class="hl-nav-word">HikariLens</span></div>',
            unsafe_allow_html=True,
        )
    with c_nav:
        st.markdown('<div class="hl-nav-marker"></div>', unsafe_allow_html=True)
        items = [
            ("home", "Home"),
            ("analyze", "Analyze"),
            ("results", "Results"),
            ("history", "History"),
            ("help", "Help"),
        ]
        nav_cols = st.columns(len(items), gap="small")
        for col, (key, label) in zip(nav_cols, items):
            with col:
                if st.button(
                    label,
                    key=f"topnav_{key}",
                    type="primary" if active_page == key else "secondary",
                    width="stretch",
                ):
                    if active_page != key:
                        navigate_to(key)
    with c_status:
        st.markdown(
            f'<div class="hl-nav-status"><span class="hl-nav-dot"></span><span>Model {(active_ver or "v1").upper()}{acc_label}</span></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="hl-nav-wrap"></div>', unsafe_allow_html=True)


def page_header(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hl-page-header">
            <div>
                <div class="hl-page-eyebrow">✦ {eyebrow}</div>
                <h1>{title}</h1>
            </div>
            <p class="hl-page-sub">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def kpi_card(label: str, value: str, sub: str = "") -> None:
    sub_html = f'<div class="hl-card-sub">{sub}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="hl-card">
            <div class="hl-card-label">{label}</div>
            <div class="hl-card-value">{value}</div>
            {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def term_card(title: str, body: str) -> None:
    st.markdown(
        f"""
        <div class="hl-term-card">
            <div class="hl-term-title">{title}</div>
            <div class="hl-term-body">{body}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def pollution_gauge_html(score: float) -> str:
    pct = max(0.0, min(100.0, float(score)))
    return f"""
    <div class="hl-gauge-track">
        <div class="hl-gauge-marker" style="left: {pct:.1f}%;"></div>
    </div>
    <div class="hl-gauge-labels">
        <span>0 · Dark Sky</span>
        <span>50 · Suburban</span>
        <span>100 · Inner City</span>
    </div>
    """


def bortle_pill_class(bortle: int) -> str:
    if bortle <= 3:
        return "hl-pill-green"
    if bortle <= 5:
        return "hl-pill-cyan"
    if bortle <= 7:
        return "hl-pill-amber"
    return "hl-pill-rose"


def get_history_store() -> PredictionHistoryStore:
    return PredictionHistoryStore()


@st.cache_resource
def load_registered_model(version: str):
    import tensorflow as tf

    paths = get_version_paths(version)
    model = tf.keras.models.load_model(paths["model_path"], compile=False)
    with open(paths["label_map_path"], "r", encoding="utf-8") as f:
        label_map = json.load(f)
    metrics = {}
    if paths["metrics_path"].exists():
        with open(paths["metrics_path"], "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return model, label_map, paths["metadata"], metrics


def get_active_version() -> tuple[str | None, dict]:
    reg = list_versions()
    return reg.get("active_version"), reg
