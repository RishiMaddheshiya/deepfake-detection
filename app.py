"""Deepfake Detection: Image & Video Analyzer (Streamlit entry point)."""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="Deepfake Forensics", page_icon=":material/policy:", layout="wide")

from components import about_ui, dashboard, image_ui, performance_ui, video_ui  # noqa: E402
from components.styling import inject_css  # noqa: E402

inject_css()

PAGES = {
    "dashboard": st.Page(dashboard.render, title="Dashboard", icon=":material/space_dashboard:", url_path="dashboard", default=True),
    "image": st.Page(image_ui.render, title="Image analyzer", icon=":material/image_search:", url_path="image"),
    "video": st.Page(video_ui.render, title="Video analyzer", icon=":material/movie:", url_path="video"),
    "performance": st.Page(performance_ui.render, title="Model performance", icon=":material/monitoring:", url_path="performance"),
    "about": st.Page(about_ui.render, title="About", icon=":material/info:", url_path="about"),
}
st.session_state["pages"] = PAGES

st.navigation(list(PAGES.values())).run()
