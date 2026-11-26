"""Stage 8: reusable Streamlit components for the EcoVision AI dashboard."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import plotly.graph_objects as go
import streamlit as st

CLASS_ICONS: dict[str, str] = {
    "cardboard": "📦",
    "glass": "🍾",
    "metal": "🥫",
    "paper": "📄",
    "plastic": "🧴",
    "trash": "🗑️",
}

CLASS_COLORS: dict[str, str] = {
    "cardboard": "#B07D48",
    "glass": "#4FA3C7",
    "metal": "#7D8CA3",
    "paper": "#C9A227",
    "plastic": "#E4572E",
    "trash": "#6B7280",
}

CLASS_DESCRIPTIONS: dict[str, str] = {
    "cardboard": "Shipping boxes, corrugated packaging, and paperboard tubes.",
    "glass": "Bottles and jars made of container glass.",
    "metal": "Steel and aluminium cans, tins, foil, and trays.",
    "paper": "Newspapers, office paper, magazines, and plain envelopes.",
    "plastic": "Bottles, jugs, tubs, and some rigid plastic trays.",
    "trash": "Items that cannot go into a normal recycling stream.",
}

_CSS = """
<style>
:root {
    --ev-green: #1F7A4C;
    --ev-green-soft: #E6F4EC;
    --ev-ink: #16302A;
    --ev-muted: #5B6B66;
    --ev-border: #D8E3DE;
    --ev-amber: #B7791F;
    --ev-red: #B42318;
}
.block-container {padding-top: 2.2rem; padding-bottom: 3rem;}
.ev-hero {
    background: linear-gradient(135deg, #103B2B 0%, #1F7A4C 60%, #2E9A67 100%);
    border-radius: 18px;
    padding: 2rem 2.2rem;
    color: #F7FBF8;
    margin-bottom: 1.4rem;
    box-shadow: 0 12px 30px rgba(16, 59, 43, 0.18);
}
.ev-hero h1 {color: #FFFFFF; margin: 0 0 0.4rem 0; font-size: 2.05rem;}
.ev-hero p {color: #D8EFE3; margin: 0; max-width: 60rem; line-height: 1.55;}
.ev-hero .ev-pill {
    display: inline-block; margin-bottom: 0.9rem; padding: 0.25rem 0.7rem;
    border-radius: 999px; background: rgba(255,255,255,0.16);
    font-size: 0.78rem; letter-spacing: 0.04em; text-transform: uppercase;
}
.ev-card {
    background: #FFFFFF; border: 1px solid var(--ev-border);
    border-radius: 14px; padding: 1.1rem 1.25rem; height: 100%;
    box-shadow: 0 4px 14px rgba(22, 48, 42, 0.05);
}
.ev-metric {text-align: left;}
.ev-metric .ev-label {
    color: var(--ev-muted); font-size: 0.82rem; text-transform: uppercase;
    letter-spacing: 0.05em; margin-bottom: 0.25rem;
}
.ev-metric .ev-value {
    color: var(--ev-ink); font-size: 1.65rem; font-weight: 700; line-height: 1.15;
}
.ev-metric .ev-help {color: var(--ev-muted); font-size: 0.8rem; margin-top: 0.3rem;}
.ev-prediction-label {
    font-size: 2rem; font-weight: 750; color: var(--ev-ink);
    margin: 0.1rem 0 0.15rem 0; text-transform: capitalize;
}
.ev-prediction-meta {color: var(--ev-muted); font-size: 0.92rem; margin-bottom: 0.8rem;}
.ev-bar-track {
    background: #EDF3F0; border-radius: 999px; height: 10px; overflow: hidden;
}
.ev-bar-fill {height: 100%; border-radius: 999px;}
.ev-badge {
    display: inline-block; padding: 0.22rem 0.65rem; border-radius: 999px;
    font-size: 0.78rem; font-weight: 600;
}
.ev-badge.ok {background: var(--ev-green-soft); color: var(--ev-green);}
.ev-badge.warn {background: #FEF3E2; color: var(--ev-amber);}
.ev-badge.bad {background: #FDECEA; color: var(--ev-red);}
.ev-section-title {color: var(--ev-ink); font-size: 1.15rem; font-weight: 650; margin: 0.2rem 0 0.1rem 0;}
.ev-section-caption {color: var(--ev-muted); font-size: 0.9rem; margin-bottom: 0.8rem;}
.ev-muted {color: var(--ev-muted); font-size: 0.86rem;}
.ev-source {
    border-left: 3px solid var(--ev-green); background: #F6FAF8;
    padding: 0.6rem 0.8rem; border-radius: 0 8px 8px 0; margin-bottom: 0.6rem;
    font-size: 0.86rem; color: var(--ev-ink);
}
.ev-source .ev-source-title {font-weight: 650; margin-bottom: 0.15rem;}
.ev-footer {
    margin-top: 2.2rem; padding-top: 1rem; border-top: 1px solid var(--ev-border);
    color: var(--ev-muted); font-size: 0.8rem;
}
</style>
"""


def inject_styles() -> None:
    """Load the shared dashboard stylesheet."""
    st.markdown(_CSS, unsafe_allow_html=True)


def load_json(path: str | Path, default: Any | None = None) -> Any:
    """Read a JSON report, returning a default when it is missing or invalid."""
    report_path = Path(path)
    if not report_path.exists():
        return default
    try:
        return json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def hero(title: str, subtitle: str, pill: str | None = None) -> None:
    """Render the gradient hero header used at the top of pages."""
    pill_html = (
        f'<span class="ev-pill">{html.escape(pill)}</span>' if pill else ""
    )
    st.markdown(
        f"""
        <div class="ev-hero">
            {pill_html}
            <h1>{html.escape(title)}</h1>
            <p>{html.escape(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_title(title: str, caption: str | None = None) -> None:
    """Render a consistent section heading."""
    caption_html = (
        f'<div class="ev-section-caption">{html.escape(caption)}</div>'
        if caption
        else ""
    )
    st.markdown(
        f'<div class="ev-section-title">{html.escape(title)}</div>'
        f"{caption_html}",
        unsafe_allow_html=True,
    )


def format_percent(value: float | None, digits: int = 1) -> str:
    """Format a 0-1 value as a percentage string."""
    if value is None:
        return "n/a"
    return f"{value * 100:.{digits}f}%"


def metric_card(label: str, value: str, help_text: str | None = None) -> None:
    """Render a single metric card."""
    help_html = (
        f'<div class="ev-help">{html.escape(help_text)}</div>'
        if help_text
        else ""
    )
    st.markdown(
        f"""
        <div class="ev-card ev-metric">
            <div class="ev-label">{html.escape(label)}</div>
            <div class="ev-value">{html.escape(value)}</div>
            {help_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_row(items: Sequence[tuple[str, str, str | None]]) -> None:
    """Render a responsive row of metric cards."""
    columns = st.columns(len(items))
    for column, (label, value, help_text) in zip(columns, items):
        with column:
            metric_card(label, value, help_text)


def confidence_badge(low_confidence: bool, confidence: float) -> str:
    """Return an HTML badge describing the confidence state."""
    if low_confidence:
        return (
            '<span class="ev-badge warn">Low confidence — review manually '
            f"({format_percent(confidence)})</span>"
        )
    return (
        '<span class="ev-badge ok">Confidence '
        f"{format_percent(confidence)}</span>"
    )


def prediction_card(prediction: Any) -> None:
    """Render the main classifier result card."""
    class_name = str(getattr(prediction, "predicted_class", "unknown"))
    confidence = float(getattr(prediction, "confidence", 0.0))
    low_confidence = bool(getattr(prediction, "low_confidence", False))
    threshold = float(getattr(prediction, "threshold", 0.0))
    icon = CLASS_ICONS.get(class_name, "♻️")
    color = CLASS_COLORS.get(class_name, "#1F7A4C")
    width = max(2.0, min(100.0, confidence * 100))
    badge = confidence_badge(low_confidence, confidence)
    description = CLASS_DESCRIPTIONS.get(class_name, "")
    st.markdown(
        f"""
        <div class="ev-card">
            <div class="ev-muted">{icon} Predicted material</div>
            <div class="ev-prediction-label">{html.escape(class_name)}</div>
            <div class="ev-prediction-meta">{html.escape(description)}</div>
            <div class="ev-bar-track">
                <div class="ev-bar-fill" style="width:{width:.1f}%;background:{color};"></div>
            </div>
            <div style="margin-top:0.7rem;">{badge}</div>
            <div class="ev-muted" style="margin-top:0.45rem;">
                Low-confidence warning below {format_percent(threshold, 0)}.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def top_predictions_chart(prediction: Any, height: int = 220) -> go.Figure:
    """Horizontal bar chart of the top-k predictions."""
    items = list(getattr(prediction, "top_predictions", ()) or ())
    labels = [str(item.class_name) for item in items][::-1]
    values = [float(item.probability) * 100 for item in items][::-1]
    colors = [CLASS_COLORS.get(label, "#1F7A4C") for label in labels]

    figure = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{value:.1f}%" for value in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:.2f}%<extra></extra>",
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=8, r=30, t=10, b=10),
        xaxis=dict(
            title=None,
            range=[0, max(105, max(values) * 1.18 if values else 105)],
            showgrid=True,
            gridcolor="#EDF3F0",
            ticksuffix="%",
        ),
        yaxis=dict(title=None),
        showlegend=False,
        bargap=0.35,
    )
    return figure


def class_distribution_chart(counts: Mapping[str, int], height: int = 300) -> go.Figure:
    """Bar chart of classification counts per class."""
    labels = [name for name in counts]
    values = [int(counts[name]) for name in labels]
    colors = [CLASS_COLORS.get(name, "#1F7A4C") for name in labels]
    figure = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=values,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}: %{y} predictions<extra></extra>",
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=8, r=8, t=10, b=10),
        xaxis=dict(title=None),
        yaxis=dict(title="Predictions", gridcolor="#EDF3F0"),
        showlegend=False,
        bargap=0.35,
    )
    return figure


def confidence_bucket_chart(
    buckets: Mapping[str, int],
    height: int = 280,
) -> go.Figure:
    """Bar chart of predictions grouped by confidence range."""
    labels = list(buckets.keys())
    values = [int(value) for value in buckets.values()]
    palette = ["#B42318", "#B7791F", "#2E9A67", "#1F7A4C"]
    figure = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=palette[: len(labels)],
            text=values,
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}: %{y} predictions<extra></extra>",
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=8, r=8, t=10, b=10),
        xaxis=dict(title=None),
        yaxis=dict(title="Predictions", gridcolor="#EDF3F0"),
        showlegend=False,
        bargap=0.35,
    )
    return figure


def daily_trend_chart(daily_counts: Mapping[str, int], height: int = 280) -> go.Figure:
    """Line chart of predictions per day."""
    labels = list(daily_counts.keys())
    values = [int(value) for value in daily_counts.values()]
    figure = go.Figure(
        go.Scatter(
            x=labels,
            y=values,
            mode="lines+markers",
            line=dict(color="#1F7A4C", width=3),
            marker=dict(size=7, color="#2E9A67"),
            fill="tozeroy",
            fillcolor="rgba(46, 154, 103, 0.12)",
            hovertemplate="%{x}: %{y} predictions<extra></extra>",
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=8, r=8, t=10, b=10),
        xaxis=dict(title=None, type="category"),
        yaxis=dict(title="Predictions", gridcolor="#EDF3F0", rangemode="tozero"),
        showlegend=False,
    )
    return figure


def vision_panel(vision: Any) -> None:
    """Render the supplementary Qwen Vision interpretation."""
    available = bool(getattr(vision, "available", False))
    if not available:
        st.info(
            "Supplementary vision interpretation is unavailable. The trained "
            "classifier result above is still valid."
        )
        error = getattr(vision, "error", None)
        if error:
            st.caption(f"Reason: {error}")
        return

    st.markdown(
        f"**Supplementary interpretation** · `{getattr(vision, 'backend', 'qwen')}`"
    )
    description = getattr(vision, "description", "") or ""
    if description:
        st.write(description)

    features = list(getattr(vision, "visible_features", ()) or ())
    if features:
        st.caption("Visible features: " + ", ".join(features))

    guess = getattr(vision, "material_guess", None)
    material_confidence = getattr(vision, "material_confidence", None)
    agreement = getattr(vision, "classifier_agreement", None)
    if guess:
        agreement_text = {
            True: "agrees with the classifier",
            False: "disagrees with the classifier",
            None: "agreement unknown",
        }[agreement]
        st.caption(
            f"Material guess: **{guess}**"
            + (f" ({material_confidence} confidence)" if material_confidence else "")
            + f" — {agreement_text}."
        )

    notes = getattr(vision, "notes", None)
    if notes:
        st.caption(f"Notes: {notes}")

    warning = getattr(vision, "warning", None)
    if warning:
        st.warning(warning)

    latency = getattr(vision, "latency_seconds", None)
    if latency:
        st.caption(f"Vision response time: {latency:.2f} s")


def guidance_panel(class_name: str, steps: Iterable[str]) -> None:
    """Render the retrieved recycling guidance for a predicted class."""
    steps = list(steps)
    icon = CLASS_ICONS.get(class_name, "♻️")
    if not steps:
        st.info(
            "No local guidance is available for this class yet. Check the "
            "knowledge base and your municipality's rules."
        )
        return
    st.markdown(f"{icon} **General guidance for {class_name}**")
    for step in steps:
        st.markdown(f"- {step}")
    st.caption(
        "General guidance only. Local collection rules differ; confirm with "
        "your municipality before disposing of the item."
    )


def disclaimer() -> None:
    """Render the project's responsible-AI footer."""
    st.markdown(
        '<div class="ev-footer">EcoVision AI is an educational project. '
        "Predictions are estimates, not guaranteed facts, and local recycling "
        "rules vary. Follow your municipality's current guidance.</div>",
        unsafe_allow_html=True,
    )


def empty_state(message: str, hint: str | None = None) -> None:
    """Render a friendly empty-state block."""
    st.info(message)
    if hint:
        st.caption(hint)
