"""Model Results page — full-width analytics, confusion matrix & benchmarks."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st

from src.config import REPORTS_DIR
from src.registry import get_version_paths
from ui.theme import get_active_version, kpi_card, page_header


def render() -> None:
    page_header(
        "Evaluation",
        "Model Results",
        "Held-out test metrics, confusion matrix, architecture benchmarks, tuning trials, and Grad-CAM gallery.",
    )

    active_ver, _ = get_active_version()
    if not active_ver:
        st.warning("No trained model registered yet.")
        return

    paths = get_version_paths(active_ver)
    meta = paths["metadata"]
    metrics = json.loads(paths["metrics_path"].read_text(encoding="utf-8")) if paths["metrics_path"].exists() else {}

    if metrics:
        c1, c2, c3, c4, c5, c6 = st.columns(6)
        with c1:
            kpi_card("Accuracy", f"{metrics['accuracy'] * 100:.2f}%", f"{active_ver} · {meta.get('architecture')}")
        with c2:
            kpi_card("Precision", f"{metrics['precision_macro']:.3f}", "Macro avg")
        with c3:
            kpi_card("Recall", f"{metrics['recall_macro']:.3f}", "Macro avg")
        with c4:
            kpi_card("F1-Score", f"{metrics['f1_macro']:.3f}", "Macro avg")
        with c5:
            kpi_card("ROC-AUC", f"{metrics['roc_auc_ovr_macro']:.3f}" if metrics.get("roc_auc_ovr_macro") else "—", "OvR macro")
        with c6:
            kpi_card("Log Loss", f"{metrics['log_loss']:.3f}" if metrics.get("log_loss") else "—", f"Test n={metrics.get('support')}")

    st.markdown("<div style='height: 18px'></div>", unsafe_allow_html=True)
    tab_perf, tab_arch, tab_tune, tab_cam = st.tabs(
        ["Performance & Confusion Matrix", "Architecture Comparison", "Hyperparameter Tuning", "Grad-CAM Gallery"]
    )

    with tab_perf:
        if metrics.get("per_class"):
            with st.container(border=True):
                st.markdown("##### Per-Class Metrics")
                st.dataframe(pd.DataFrame(metrics["per_class"]).T, width="stretch")

        p1, p2 = st.columns(2, gap="large")
        cm_img = REPORTS_DIR / "confusion_matrix.png"
        hist_img = REPORTS_DIR / "training_history.png"
        if cm_img.exists():
            with p1:
                with st.container(border=True):
                    st.markdown("##### Confusion Matrix")
                    st.image(str(cm_img), width="stretch")
        if hist_img.exists():
            with p2:
                with st.container(border=True):
                    st.markdown("##### Training vs Validation Curves")
                    st.image(str(hist_img), width="stretch")

    with tab_arch:
        arch_json = REPORTS_DIR / "architecture_comparison.json"
        if arch_json.exists():
            rows = json.loads(arch_json.read_text(encoding="utf-8"))
            arch_df = pd.DataFrame([
                {
                    "Architecture": r["architecture"],
                    "Parameters": f"{r['params_total']:,}",
                    "Epochs": r["epochs_run"],
                    "Train Time (s)": r["train_seconds"],
                    "Val Macro F1": r["val_metrics"]["f1_macro"],
                    "Test Accuracy": f"{r['test_metrics']['accuracy'] * 100:.2f}%",
                    "Test Precision": r["test_metrics"]["precision_macro"],
                    "Test Recall": r["test_metrics"]["recall_macro"],
                    "Test Macro F1": r["test_metrics"]["f1_macro"],
                    "ROC-AUC": r["test_metrics"]["roc_auc_ovr_macro"],
                }
                for r in rows
            ])
            with st.container(border=True):
                st.markdown("##### Side-by-Side Comparison (Same Test Split)")
                st.dataframe(arch_df, width="stretch", hide_index=True)

        arch_img = REPORTS_DIR / "architecture_comparison.png"
        if arch_img.exists():
            with st.container(border=True):
                st.image(str(arch_img), width="stretch")

    with tab_tune:
        tune_img = REPORTS_DIR / "hyperparameter_tuning.png"
        tune_csv = REPORTS_DIR / "hyperparameter_tuning.csv"
        if tune_img.exists():
            with st.container(border=True):
                st.markdown("##### Top 10 Configurations")
                st.image(str(tune_img), width="stretch")
        if tune_csv.exists():
            with st.container(border=True):
                st.markdown("##### All 27 Tuning Trials")
                st.dataframe(pd.read_csv(tune_csv), width="stretch", hide_index=True)

    with tab_cam:
        g1, g2 = st.columns([1.25, 1], gap="large")
        gcam_img = REPORTS_DIR / "gradcam_samples.png"
        unseen_img = REPORTS_DIR / "check_gradcam.png"
        if gcam_img.exists():
            with g1:
                with st.container(border=True):
                    st.markdown("##### Held-Out Test Samples")
                    st.image(str(gcam_img), width="stretch")
        if unseen_img.exists():
            with g2:
                with st.container(border=True):
                    st.markdown("##### Unseen Sample (check.jpg)")
                    st.image(str(unseen_img), width="stretch")
                    st.caption("Grad-CAM highlights the diagonal cloud band across the starry sky.")
