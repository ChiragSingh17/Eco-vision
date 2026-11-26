"""Home page: project overview, measured results, and quick start."""

from __future__ import annotations

import streamlit as st

from app import components
from src.config import (
    CLASS_NAMES,
    DATASET_SUMMARY_PATH,
    EVALUATION_REPORT_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_PATH,
    NUM_CLASSES,
    PROJECT_ROOT,
)


def render() -> None:
    components.hero(
        "EcoVision AI",
        "Upload a photo or capture a webcam frame. A ResNet18 classifier "
        "predicts one of six waste categories, then a local knowledge base "
        "explains how to prepare and dispose of the item.",
        pill="Computer vision · RAG · Streamlit",
    )

    evaluation = components.load_json(EVALUATION_REPORT_PATH, {}) or {}
    comparison = components.load_json(MODEL_COMPARISON_PATH, {}) or {}
    dataset = components.load_json(DATASET_SUMMARY_PATH, {}) or {}

    test_metrics = (
        evaluation.get("metrics", {}).get("test", {})
        if isinstance(evaluation, dict)
        else {}
    )
    totals = dataset.get("totals", {}) if isinstance(dataset, dict) else {}
    split_totals = (
        dataset.get("split_totals", {}) if isinstance(dataset, dict) else {}
    )

    components.metric_row(
        [
            (
                "Test accuracy",
                components.format_percent(test_metrics.get("accuracy")),
                "Held-out test split (378 images)",
            ),
            (
                "Macro F1",
                components.format_percent(test_metrics.get("macro_f1")),
                "Balanced across all six classes",
            ),
            (
                "Training images",
                f"{int(split_totals.get('train', 0)):,}",
                "After duplicate removal and 70/15/15 split",
            ),
            (
                "Waste classes",
                str(NUM_CLASSES),
                "Cardboard, glass, metal, paper, plastic, trash",
            ),
        ]
    )

    st.write("")
    components.section_title(
        "What the project does",
        "Three layers work together: a trained classifier, an optional "
        "vision-language description, and retrieval-augmented guidance.",
    )

    columns = st.columns(3, gap="medium")
    cards = [
        (
            "🔍 Classify",
            "ResNet18 transfer learning predicts a material category and shows "
            "the top three probabilities. Predictions below the confidence "
            "threshold are flagged for manual review.",
        ),
        (
            "🧠 Interpret",
            "Qwen Vision can add a supplementary description when a Hugging "
            "Face token is configured. Any disagreement with the classifier is "
            "shown as a warning, never hidden.",
        ),
        (
            "📚 Guide",
            "A curated recycling guide is retrieved with LangChain, FAISS, and "
            "Sentence Transformers. Answers cite the local guide and fall back "
            "to extractive text when no language model is available.",
        ),
    ]
    for column, (title, body) in zip(columns, cards):
        with column:
            st.markdown(
                f'<div class="ev-card"><h4 style="margin-top:0;">{title}</h4>'
                f'<p class="ev-muted" style="line-height:1.6;">{body}</p></div>',
                unsafe_allow_html=True,
            )

    st.write("")
    left, right = st.columns([1.15, 1], gap="large")
    with left:
        components.section_title(
            "Model comparison",
            "Both models were measured on the same held-out test split.",
        )
        baseline = (
            comparison.get("models", {})
            .get("scikit_learn_baseline", {})
            .get("metrics", {})
            if isinstance(comparison, dict)
            else {}
        )
        resnet = (
            comparison.get("models", {})
            .get("resnet18", {})
            .get("metrics", {})
            if isinstance(comparison, dict)
            else {}
        )
        delta = (
            comparison.get("delta_resnet18_minus_baseline", {})
            if isinstance(comparison, dict)
            else {}
        )
        rows = [
            {
                "Model": "Scikit-learn baseline",
                "Accuracy": components.format_percent(baseline.get("accuracy")),
                "Macro F1": components.format_percent(baseline.get("macro_f1")),
                "Balanced accuracy": components.format_percent(
                    baseline.get("balanced_accuracy")
                ),
            },
            {
                "Model": "ResNet18 (deployed)",
                "Accuracy": components.format_percent(resnet.get("accuracy")),
                "Macro F1": components.format_percent(resnet.get("macro_f1")),
                "Balanced accuracy": components.format_percent(
                    resnet.get("balanced_accuracy")
                ),
            },
            {
                "Model": "Difference",
                "Accuracy": f"+{components.format_percent(delta.get('accuracy'))}",
                "Macro F1": f"+{components.format_percent(delta.get('macro_f1'))}",
                "Balanced accuracy": (
                    f"+{components.format_percent(delta.get('balanced_accuracy'))}"
                ),
            },
        ]
        st.dataframe(rows, hide_index=True, width="stretch")

        components.section_title(
            "Dataset at a glance",
            "Garbage Classification / TrashNet, split with a fixed seed.",
        )
        st.dataframe(
            [
                {
                    "Class": name,
                    "Train": dataset.get("split_counts", {})
                    .get("train", {})
                    .get(name, 0),
                    "Validation": dataset.get("split_counts", {})
                    .get("val", {})
                    .get(name, 0),
                    "Test": dataset.get("split_counts", {})
                    .get("test", {})
                    .get(name, 0),
                }
                for name in CLASS_NAMES
            ],
            hide_index=True,
            width="stretch",
        )
        st.caption(
            f"Valid images used: {int(totals.get('used', 0)):,} · "
            f"corrupted: {int(totals.get('corrupted', 0))} · "
            "class imbalance handled with weighted loss."
        )

    with right:
        components.section_title("Start here")
        st.markdown(
            "1. Open **Detection** and upload a photo or use the webcam.\n"
            "2. Review the predicted class, confidence, and top-3 chart.\n"
            "3. Read the retrieved preparation guidance for that material.\n"
            "4. Ask follow-up questions on the **Recycling assistant** page.\n"
            "5. Inspect measured metrics on **Model performance**."
        )
        st.info(
            "The classifier is trained on clean, single-object photos. Real "
            "waste in poor light or overlapping piles is harder, so treat every "
            "prediction as an estimate."
        )

        components.section_title("Project status")
        st.dataframe(
            [
                {"Stage": "1-2", "Scope": "Setup, dataset validation, splits", "Status": "Complete"},
                {"Stage": "3-4", "Scope": "Baseline and ResNet18 training", "Status": "Complete"},
                {"Stage": "5", "Scope": "Prediction module and webcam", "Status": "Complete"},
                {"Stage": "6", "Scope": "Qwen Vision integration", "Status": "Complete"},
                {"Stage": "7", "Scope": "LangChain RAG assistant", "Status": "Complete"},
                {"Stage": "8", "Scope": "Streamlit UI and analytics", "Status": "Complete"},
                {"Stage": "9", "Scope": "Tests and documentation", "Status": "Complete"},
            ],
            hide_index=True,
            width="stretch",
        )

        model_ready = MODEL_PATH.exists()
        st.caption(
            ("✅ Trained checkpoint found: " if model_ready else "⚠️ Missing checkpoint: ")
            + str(MODEL_PATH.relative_to(PROJECT_ROOT))
        )

    with st.expander("Responsible AI notes"):
        st.markdown(
            "- The classifier is the authoritative prediction; Qwen Vision is "
            "supplementary.\n"
            "- Low-confidence predictions are flagged, and the top three "
            "classes are always shown.\n"
            "- Recycling rules differ by municipality; the assistant must not "
            "invent local regulations.\n"
            "- Test accuracy is measured on 378 images, so a few mistakes move "
            "the score.\n"
            "- Glass/metal and paper/plastic remain the most confused pairs."
        )

    components.disclaimer()
