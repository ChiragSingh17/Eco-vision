"""Detection page: upload or capture an image and classify it."""

from __future__ import annotations

from typing import Any

import streamlit as st

from app import components
from src.analytics import HistoryError, record_classification
from src.predict import ModelLoadError, predict_image
from src.preprocessing import ImageValidationError, load_image_from_bytes
from src.recycling_assistant import (
    RecyclingAssistantError,
    get_recycling_assistant,
)
from src.vision_assistant import get_vision_assistant

_STATE_KEY = "detection_result"


def _analyze(image_bytes: bytes, use_vision: bool) -> dict[str, Any]:
    prediction = predict_image(image_bytes, top_k=3)

    vision = None
    if use_vision:
        vision = get_vision_assistant().describe(
            load_image_from_bytes(image_bytes),
            prediction,
        )

    steps: tuple[str, ...] = ()
    guidance_error: str | None = None
    try:
        steps = get_recycling_assistant().guidance_for_class(
            prediction.predicted_class
        )
    except RecyclingAssistantError as error:
        guidance_error = str(error)

    return {
        "prediction": prediction,
        "vision": vision,
        "steps": steps,
        "guidance_error": guidance_error,
    }


def _render_result(result: dict[str, Any]) -> None:
    prediction = result["prediction"]
    vision = result.get("vision")

    components.prediction_card(prediction)
    st.write("")
    components.section_title("Top predictions")
    st.plotly_chart(
        components.top_predictions_chart(prediction),
        config={"displayModeBar": False},
    )

    if prediction.low_confidence:
        st.warning(
            "The classifier is not confident about this image. Check the top-3 "
            "list and confirm the item manually before acting on the result."
        )

    components.section_title(
        "Recycling guidance",
        "Retrieved from the local knowledge base for the predicted material.",
    )
    if result.get("guidance_error"):
        st.info(
            "Local guidance could not be loaded. Check the knowledge base "
            "file, then try again."
        )
        st.caption(result["guidance_error"])
    else:
        components.guidance_panel(
            prediction.predicted_class,
            result.get("steps", ()),
        )

    if vision is not None:
        components.section_title(
            "Supplementary vision interpretation",
            "Qwen output is additional context, not a replacement for the "
            "classifier.",
        )
        components.vision_panel(vision)

    st.caption(
        "This analysis was appended to the local classification history and "
        "is included in the Analytics page."
    )


def render() -> None:
    components.hero(
        "Waste detection",
        "Upload a JPG, PNG, BMP, or WEBP image, or capture a frame with your "
        "webcam. The ResNet18 classifier returns the most likely material, "
        "the top three probabilities, and a low-confidence warning when needed.",
        pill="Stage 5 · Prediction module",
    )

    left, right = st.columns([1, 1], gap="large")

    with left:
        components.section_title("Image input")
        mode = st.radio(
            "Source",
            options=["Upload", "Webcam"],
            horizontal=True,
            label_visibility="collapsed",
        )

        image_bytes: bytes | None = None
        image_name: str | None = None
        source = "upload"

        if mode == "Upload":
            uploaded = st.file_uploader(
                "Choose an image",
                type=["jpg", "jpeg", "png", "bmp", "webp"],
                help="Maximum 40 megapixels. The image is centre-cropped for "
                "the model.",
            )
            if uploaded is not None:
                image_bytes = uploaded.getvalue()
                image_name = uploaded.name
        else:
            captured = st.camera_input(
                "Capture a webcam frame",
                help="Hold the item centred and well lit for the best result.",
            )
            if captured is not None:
                image_bytes = captured.getvalue()
                image_name = "webcam_capture.jpg"
                source = "webcam"

        use_vision = st.toggle(
            "Add supplementary Qwen Vision explanation",
            value=False,
            help="Requires HF_TOKEN in .env and a Hugging Face provider. "
            "Without it, the classifier-only result is shown.",
        )

        analyze = st.button(
            "Analyze image",
            type="primary",
            disabled=image_bytes is None,
            width="stretch",
        )

        if image_bytes is not None:
            st.image(
                image_bytes,
                caption=image_name or "Selected image",
                width="stretch",
            )
        else:
            components.empty_state(
                "No image selected yet.",
                "Upload a photo or capture a webcam frame, then press Analyze.",
            )

    with right:
        components.section_title("Result")

        if analyze and image_bytes is not None:
            try:
                with st.spinner("Classifying image and loading guidance..."):
                    result = _analyze(image_bytes, use_vision)
            except (ImageValidationError, ModelLoadError, ValueError) as error:
                st.error(f"Could not analyze this image: {error}")
            else:
                st.session_state[_STATE_KEY] = result
                try:
                    record_classification(
                        result["prediction"],
                        source=source,
                        image_name=image_name,
                        vision=result.get("vision"),
                    )
                except HistoryError as error:
                    st.warning(f"Prediction was not saved to history: {error}")

        stored = st.session_state.get(_STATE_KEY)
        if stored is None:
            components.empty_state(
                "The prediction will appear here.",
                "The classifier is authoritative; Qwen Vision is supplementary "
                "when enabled.",
            )
        else:
            _render_result(stored)

    components.disclaimer()
