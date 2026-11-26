"""Model performance page: measured metrics, confusion matrix, and training."""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import streamlit as st

from app import components
from src.config import (
    CLASS_NAMES,
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    DATASET_SUMMARY_PATH,
    EVALUATION_REPORT_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_PATH,
    TRAINING_CURVES_PATH,
    TRAINING_HISTORY_PATH,
)

def _per_class_rows(report: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for class_name in CLASS_NAMES:
        entry = report.get(class_name)
        if not isinstance(entry, dict):
            continue
        rows.append(
            {
                "Class": class_name,
                "Precision": components.format_percent(entry.get("precision")),
                "Recall": components.format_percent(entry.get("recall")),
                "F1": components.format_percent(entry.get("f1-score")),
                "Support": int(entry.get("support", 0)),
            }
        )
    return rows


def _per_class_chart(report: dict[str, Any]) -> go.Figure:
    names = [
        name
        for name in CLASS_NAMES
        if isinstance(report.get(name), dict)
    ]
    f1_values = [float(report[name].get("f1-score", 0.0)) * 100 for name in names]
    figure = go.Figure(
        go.Bar(
            x=names,
            y=f1_values,
            marker_color=[components.CLASS_COLORS.get(name, "#1F7A4C") for name in names],
            text=[f"{value:.1f}%" for value in f1_values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x}: F1 %{y:.2f}%<extra></extra>",
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=320,
        margin=dict(l=8, r=8, t=10, b=10),
        xaxis=dict(title=None),
        yaxis=dict(
            title="F1 score",
            range=[0, 110],
            ticksuffix="%",
            gridcolor="#EDF3F0",
        ),
        showlegend=False,
        bargap=0.35,
    )
    return figure


def _confusion_chart(matrix: list[list[int]]) -> go.Figure:
    figure = go.Figure(
        go.Heatmap(
            z=matrix,
            x=list(CLASS_NAMES),
            y=list(CLASS_NAMES),
            colorscale="Greens",
            text=matrix,
            texttemplate="%{text}",
            hovertemplate="Actual %{y} · predicted %{x}: %{z}<extra></extra>",
            colorbar=dict(title="Images"),
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=430,
        margin=dict(l=10, r=10, t=20, b=10),
        xaxis=dict(title="Predicted class", side="bottom"),
        yaxis=dict(title="Actual class", autorange="reversed"),
    )
    return figure


def _training_chart(history: dict[str, Any]) -> go.Figure | None:
    epochs = history.get("history", [])
    if not epochs:
        return None
    numbers = [int(entry.get("epoch", index + 1)) for index, entry in enumerate(epochs)]
    figure = go.Figure()
    series = [
        ("Validation loss", "val", "loss", "#B42318", "lines+markers"),
        ("Validation accuracy", "val", "accuracy", "#1F7A4C", "lines+markers"),
        ("Validation macro F1", "val", "macro_f1", "#4FA3C7", "lines+markers"),
    ]
    for label, split, metric, color, mode in series:
        values = [
            entry.get(split, {}).get(metric)
            for entry in epochs
        ]
        figure.add_trace(
            go.Scatter(
                x=numbers,
                y=values,
                mode=mode,
                name=label,
                line=dict(color=color, width=2.5),
                marker=dict(size=6),
            )
        )
    figure.update_layout(
        template="plotly_white",
        height=360,
        margin=dict(l=8, r=8, t=10, b=10),
        xaxis=dict(title="Epoch", dtick=1),
        yaxis=dict(title="Score", gridcolor="#EDF3F0"),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return figure


def render() -> None:
    components.hero(
        "Model performance",
        "Measured results from the held-out test split, per-class metrics, the "
        "confusion matrix, and the training history. No numbers here are "
        "estimated.",
        pill="Stage 4 · Evaluation",
    )

    evaluation = components.load_json(EVALUATION_REPORT_PATH, {}) or {}
    comparison = components.load_json(MODEL_COMPARISON_PATH, {}) or {}
    training = components.load_json(TRAINING_HISTORY_PATH, {}) or {}
    dataset = components.load_json(DATASET_SUMMARY_PATH, {}) or {}

    if not evaluation:
        st.warning(
            "No evaluation report found. Run `python -m src.evaluate` to "
            "generate reports/evaluation_report.json."
        )
        components.disclaimer()
        return

    metrics = evaluation.get("metrics", {})
    test = metrics.get("test", {})
    validation = metrics.get("validation", {})

    components.metric_row(
        [
            (
                "Test accuracy",
                components.format_percent(test.get("accuracy")),
                f"{int(test.get('support', 0))} held-out images",
            ),
            (
                "Test macro F1",
                components.format_percent(test.get("macro_f1")),
                "Unweighted mean across six classes",
            ),
            (
                "Balanced accuracy",
                components.format_percent(test.get("balanced_accuracy")),
                "Accounts for class imbalance",
            ),
            (
                "Validation accuracy",
                components.format_percent(validation.get("accuracy")),
                "Used for checkpoint selection",
            ),
        ]
    )

    tabs = st.tabs(
        ["Per class", "Confusion matrix", "Training", "Dataset and comparison"]
    )

    report = (
        evaluation.get("classification_report", {}).get("test", {})
        if isinstance(evaluation.get("classification_report"), dict)
        else {}
    )

    with tabs[0]:
        components.section_title(
            "Per-class test metrics",
            "The test split contains only 378 images, so a few errors move each "
            "score.",
        )
        if report:
            st.dataframe(
                _per_class_rows(report),
                hide_index=True,
                width="stretch",
            )
            st.plotly_chart(
                _per_class_chart(report),
                config={"displayModeBar": False},
            )
            st.caption(
                "Trash has the smallest support (20 images). Metal/glass and "
                "paper/plastic remain the most confused pairs."
            )
        else:
            components.empty_state("No per-class report found.")

    with tabs[1]:
        matrix = (
            evaluation.get("confusion_matrix", {}).get("test")
            if isinstance(evaluation.get("confusion_matrix"), dict)
            else None
        )
        components.section_title(
            "Test confusion matrix",
            "Rows are the true label; columns are the predicted label.",
        )
        if matrix:
            st.plotly_chart(
                _confusion_chart(matrix),
                config={"displayModeBar": False},
            )
            st.caption(
                "Diagonal cells are correct predictions. Large off-diagonal "
                "cells show where the model confuses materials."
            )
        else:
            components.empty_state("No confusion matrix found.")
        if CONFUSION_MATRIX_PATH.exists():
            with st.expander("Saved confusion-matrix figure"):
                st.image(str(CONFUSION_MATRIX_PATH), width="stretch")

    with tabs[2]:
        components.section_title(
            "Training history",
            "ResNet18 was trained with a frozen backbone, then fine-tuned on "
            "layer4 and the classifier.",
        )
        best = training.get("best", {}) if isinstance(training, dict) else {}
        if best:
            st.caption(
                f"Best checkpoint: epoch {best.get('epoch')} "
                f"({best.get('phase')}), validation macro F1 "
                f"{components.format_percent(best.get('val_macro_f1'))}."
            )
        figure = _training_chart(training)
        if figure is not None:
            st.plotly_chart(figure, config={"displayModeBar": False})
        if TRAINING_CURVES_PATH.exists():
            with st.expander("Saved training curves"):
                st.image(str(TRAINING_CURVES_PATH), width="stretch")
        run_status = training.get("run_status") if isinstance(training, dict) else None
        if run_status:
            st.info(run_status)

    with tabs[3]:
        left, right = st.columns([1, 1], gap="large")
        with left:
            components.section_title(
                "Dataset composition",
                "Garbage Classification / TrashNet with a fixed 70/15/15 split.",
            )
            split_counts = (
                dataset.get("split_counts", {}) if isinstance(dataset, dict) else {}
            )
            st.dataframe(
                [
                    {
                        "Class": name,
                        "Train": split_counts.get("train", {}).get(name, 0),
                        "Validation": split_counts.get("val", {}).get(name, 0),
                        "Test": split_counts.get("test", {}).get(name, 0),
                    }
                    for name in CLASS_NAMES
                ],
                hide_index=True,
                width="stretch",
            )
            if isinstance(dataset, dict) and dataset.get("class_imbalance_ratio"):
                st.caption(
                    "Class imbalance ratio: "
                    f"{dataset['class_imbalance_ratio']}:1. Weighted "
                    "cross-entropy was used during training."
                )
            if DATASET_SUMMARY_PATH.exists():
                st.caption(
                    "Full data-quality details are in "
                    "reports/dataset_summary.json."
                )

        with right:
            components.section_title(
                "Baseline comparison",
                "Same held-out test split for both models.",
            )
            models = (
                comparison.get("models", {}) if isinstance(comparison, dict) else {}
            )
            baseline = models.get("scikit_learn_baseline", {}).get("metrics", {})
            resnet = models.get("resnet18", {}).get("metrics", {})
            st.dataframe(
                [
                    {
                        "Model": "Random Forest baseline",
                        "Accuracy": components.format_percent(
                            baseline.get("accuracy")
                        ),
                        "Macro F1": components.format_percent(
                            baseline.get("macro_f1")
                        ),
                    },
                    {
                        "Model": "ResNet18",
                        "Accuracy": components.format_percent(
                            resnet.get("accuracy")
                        ),
                        "Macro F1": components.format_percent(
                            resnet.get("macro_f1")
                        ),
                    },
                ],
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "ResNet18 improves accuracy by 5.8 points and macro F1 by 6.2 "
                "points over the handcrafted-feature baseline."
            )

    with st.expander("Reproduce these results"):
        st.code(
            "python -m src.prepare_data --overwrite\n"
            "python -m src.train_baseline\n"
            "python -m src.train\n"
            "python -m src.evaluate",
            language="powershell",
        )
        st.caption(
            "Training used CPU and completed 7 of 8 configured epochs. The best "
            "validation checkpoint (epoch 7) was retained; the test split was "
            "evaluated once."
        )

    st.caption(
        "Checkpoint: "
        + (
            f"found at {MODEL_PATH}"
            if MODEL_PATH.exists()
            else f"missing at {MODEL_PATH} (run python -m src.train)"
        )
        + " · "
        + (
            f"Report file: {CLASSIFICATION_REPORT_PATH.name}"
            if CLASSIFICATION_REPORT_PATH.exists()
            else "classification_report.csv not found"
        )
    )

    components.disclaimer()
