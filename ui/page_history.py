"""History page — clean full-width prediction log, filters & CSV export."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.config import CLASSES
from ui.theme import get_history_store, kpi_card, page_header


def render() -> None:
    page_header(
        "Records",
        "History",
        "Every sky photo analyzed is logged locally in SQLite so you can review, filter, or export past results.",
    )

    store = get_history_store()
    stats = store.get_stats()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Total Predictions", f"{stats['total_predictions']}")
    with c2:
        kpi_card("Avg Confidence", f"{stats['avg_confidence'] * 100:.1f}%")
    with c3:
        kpi_card("Avg Pollution", f"{stats['avg_pollution_score']:.1f}", "0–100 index")
    with c4:
        kpi_card("Avg Latency", f"{stats['avg_latency_ms']:.0f} ms")

    st.markdown("<div style='height: 16px'></div>", unsafe_allow_html=True)
    with st.container(border=True):
        f1, f2, f3 = st.columns([1.2, 1, 1])
        with f1:
            cls_filter = st.selectbox("Filter by Sky Class", ["All"] + CLASSES)
        with f2:
            source_filter = st.selectbox("Filter by Source", ["All", "streamlit", "api"])
        with f3:
            limit = st.selectbox("Rows to show", [25, 50, 100, 200], index=1)

    records = store.list_records(
        limit=int(limit),
        predicted_class=None if cls_filter == "All" else cls_filter,
    )
    if source_filter != "All":
        records = [r for r in records if r["source"] == source_filter]

    if not records:
        st.info("No records match your filters yet. Analyze a photo on the **Analyze** page.")
        return

    df = pd.DataFrame([
        {
            "ID": r["id"],
            "Time (UTC)": r["created_at"][:19].replace("T", " "),
            "Source": r["source"],
            "Filename": r["filename"] or "—",
            "Model": r["model_version"],
            "Sky Class": r["predicted_class"].replace("_", " ").title(),
            "Confidence (%)": round(r["confidence"] * 100, 1),
            "Pollution": r["pollution_score"],
            "Bortle": f"Class {r['bortle_class']}",
            "Latency (ms)": r["latency_ms"],
        }
        for r in records
    ])

    st.markdown("<div style='height: 10px'></div>", unsafe_allow_html=True)
    col_tbl, col_side = st.columns([1.75, 1], gap="large")
    with col_tbl:
        with st.container(border=True):
            st.markdown("##### Recorded Analyses")
            st.dataframe(df, width="stretch", hide_index=True, height=380)
            st.download_button(
                "Export CSV",
                data=df.to_csv(index=False).encode("utf-8"),
                file_name="hikarilens_history.csv",
                mime="text/csv",
            )

    with col_side:
        with st.container(border=True):
            st.markdown("##### Predictions by Class")
            counts = df["Sky Class"].value_counts().rename_axis("Class").to_frame("Count")
            st.bar_chart(counts, color="#a78bfa", height=210)
        with st.container(border=True):
            st.markdown("##### Delete Entry")
            del_id = st.selectbox("Record ID", df["ID"].tolist())
            if st.button("Delete Selected", type="secondary", width="stretch"):
                if store.delete_record(int(del_id)):
                    st.success(f"Deleted record #{del_id}.")
                    st.rerun()
