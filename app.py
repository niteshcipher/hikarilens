"""HikariLens — full-screen website router with real URL routes and custom top navbar."""

from __future__ import annotations

import streamlit as st

from ui import page_analyzer, page_help, page_history, page_insights, page_overview
from ui.theme import inject_theme, render_top_navbar

st.set_page_config(
    page_title="HikariLens — Night Sky Analyzer",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="collapsed",
)

inject_theme()


def _wrap(key: str, fn):
    def _runner():
        render_top_navbar(key)
        fn()
    return _runner


route_pages = {
    "home": st.Page(_wrap("home", page_overview.render), title="Home", default=True, url_path="home"),
    "analyze": st.Page(_wrap("analyze", page_analyzer.render), title="Analyze", url_path="analyze"),
    "results": st.Page(_wrap("results", page_insights.render), title="Results", url_path="results"),
    "history": st.Page(_wrap("history", page_history.render), title="History", url_path="history"),
    "help": st.Page(_wrap("help", page_help.render), title="Help", url_path="help"),
}
st.session_state["route_pages"] = route_pages

# position="hidden" registers all URL routes (/home, /analyze, /results, /history, /help)
# so browser refreshes and direct links return 200 OK while keeping our custom top navbar.
nav = st.navigation(list(route_pages.values()), position="hidden")
nav.run()
