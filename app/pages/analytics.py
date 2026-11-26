"""Analytics page: classification history and usage insights."""

from __future__ import annotations

import streamlit as st

from app import components
from src.analytics import (
    HistoryError,
    clear_history,
    history_csv_bytes,
    load_history,
    recent_history,
    summarize_history,
)


def render() -> None:
    components.hero(
        "Analytics",
        "Every prediction made in this session is stored locally and summarised "
        "here: class distribution, confidence quality, low-confidence reviews, "
        "and recent activity.",
        pill="Stage 8 · Local history",
    )

    try:
        frame = load_history()
        summary = summarize_history(frame)
    except HistoryError as error:
        st.error(f"Could not load the classification history: {error}")
        components.disclaimer()
        return

    if summary["total"] == 0:
        components.empty_state(
            "No predictions have been recorded yet.",
            "Open the Detection page and analyze an image. Results are appended "
            "to data/classification_history.csv automatically.",
        )
        components.disclaimer()
        return

    most_common = summary["most_common_class"]
    components.metric_row(
        [
            (
                "Predictions",
                f"{summary['total']:,}",
                "Stored locally in the history CSV",
            ),
            (
                "Average confidence",
                components.format_percent(summary["average_confidence"]),
                "Mean top-class probability",
            ),
            (
                "Low-confidence rate",
                components.format_percent(summary["low_confidence_rate"]),
                f"{summary['low_confidence_count']} predictions flagged",
            ),
            (
                "Most common class",
                most_common or "n/a",
                "Across recorded predictions",
            ),
        ]
    )

    st.write("")
    left, right = st.columns(2, gap="large")
    with left:
        components.section_title("Predictions by class")
        st.plotly_chart(
            components.class_distribution_chart(summary["class_counts"]),
            config={"displayModeBar": False},
        )
    with right:
        components.section_title("Confidence distribution")
        st.plotly_chart(
            components.confidence_bucket_chart(summary["confidence_buckets"]),
            config={"displayModeBar": False},
        )

    if summary["daily_counts"]:
        components.section_title(
            "Activity over time",
            "Number of recorded predictions per day.",
        )
        st.plotly_chart(
            components.daily_trend_chart(summary["daily_counts"]),
            config={"displayModeBar": False},
        )

    components.section_title(
        "Recent predictions",
        "Newest first. Low-confidence rows should be reviewed manually.",
    )
    st.dataframe(
        recent_history(frame, limit=15),
        hide_index=True,
        width="stretch",
    )

    actions = st.columns([1, 1, 2])
    with actions[0]:
        st.download_button(
            "Download CSV",
            data=history_csv_bytes(frame),
            file_name="ecovision_classification_history.csv",
            mime="text/csv",
            width="stretch",
        )
    with actions[1]:
        confirmed = st.checkbox("Confirm deletion", value=False)
        if st.button(
            "Clear history",
            disabled=not confirmed,
            width="stretch",
        ):
            try:
                clear_history()
            except HistoryError as error:
                st.error(f"Could not clear history: {error}")
            else:
                st.success("Classification history cleared.")
                st.rerun()

    st.caption(
        "History is stored at data/classification_history.csv and is excluded "
        "from Git. Clear it whenever you want a fresh demo."
    )

    components.disclaimer()
