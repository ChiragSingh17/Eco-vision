"""EcoVision AI: waste classification and recycling guidance dashboard."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
# Put the project root first so that "import app" resolves to the package
# (app/__init__.py) instead of this entry script (app/app.py) shadowing it.
sys.path.insert(0, str(PROJECT_ROOT))

from app import components  # noqa: E402
from app.pages import analytics, assistant, detection, home, performance  # noqa: E402
from src.config import LOW_CONFIDENCE_THRESHOLD  # noqa: E402


def main() -> None:
    st.set_page_config(
        page_title="EcoVision AI",
        page_icon="♻️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    components.inject_styles()

    pages = [
        st.Page(
            home.render,
            title="Home",
            icon="🏠",
            url_path="home",
            default=True,
        ),
        st.Page(
            detection.render,
            title="Detection",
            icon="🔍",
            url_path="detection",
        ),
        st.Page(
            assistant.render,
            title="Recycling assistant",
            icon="💬",
            url_path="assistant",
        ),
        st.Page(
            analytics.render,
            title="Analytics",
            icon="📊",
            url_path="analytics",
        ),
        st.Page(
            performance.render,
            title="Model performance",
            icon="📈",
            url_path="performance",
        ),
    ]
    navigation = st.navigation(pages, position="sidebar")

    with st.sidebar:
        st.markdown("### ♻️ EcoVision AI")
        st.caption(
            "ResNet18 waste classifier with retrieval-augmented recycling "
            "guidance."
        )
        st.divider()
        st.caption(
            "The trained classifier is authoritative. Qwen Vision output is "
            "supplementary."
        )
        st.caption(
            f"Low-confidence warning threshold: {LOW_CONFIDENCE_THRESHOLD:.0%}"
        )

    navigation.run()


if __name__ == "__main__":
    main()
