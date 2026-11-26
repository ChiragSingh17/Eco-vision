"""Tests for the Stage 6 Qwen Vision integration using stub backends."""

from __future__ import annotations

import json
from typing import Any

from PIL import Image

from src.config import CLASS_NAMES, CLASS_TO_INDEX
from src.predict import ClassProbability, PredictionResult
from src.vision_assistant import (
    QwenVisionConfig,
    VisionAssistant,
    analyze_image,
    build_vision_prompt,
    extract_json_object,
    normalize_material_guess,
)


def make_config() -> QwenVisionConfig:
    return QwenVisionConfig(
        hf_token=None,
        model_id="stub/qwen-vision",
        load_locally=False,
        provider="auto",
        timeout_seconds=5.0,
        max_new_tokens=128,
        temperature=0.0,
        max_image_side=512,
        jpeg_quality=80,
    )


def make_prediction(
    class_name: str = "plastic",
    confidence: float = 0.9,
    low_confidence: bool = False,
) -> PredictionResult:
    probabilities = {name: 0.0 for name in CLASS_NAMES}
    probabilities[class_name] = confidence
    remaining = (1.0 - confidence) / (len(CLASS_NAMES) - 1)
    for name in CLASS_NAMES:
        if name != class_name:
            probabilities[name] = remaining
    return PredictionResult(
        predicted_class=class_name,
        predicted_index=CLASS_TO_INDEX[class_name],
        confidence=confidence,
        top_predictions=(
            ClassProbability(class_name, confidence),
            ClassProbability("glass", remaining),
            ClassProbability("metal", remaining),
        ),
        probabilities=probabilities,
        low_confidence=low_confidence,
        threshold=0.6,
        model_name="resnet18",
        image_size=224,
    )


class StubBackend:
    name = "stub-vision"

    def __init__(self, text: str | None = None, error: Exception | None = None):
        self.text = text
        self.error = error

    def describe(self, image: Image.Image, prompt: str) -> str:
        if self.error is not None:
            raise self.error
        return self.text or ""


class StubClassifier:
    def __init__(self, result: PredictionResult) -> None:
        self.result = result

    def predict_pil(self, image: Image.Image, top_k: int = 3, threshold: Any = None):
        return self.result

    def predict_path(self, path: Any, top_k: int = 3, threshold: Any = None):
        return self.result

    def predict_bytes(self, data: Any, top_k: int = 3, threshold: Any = None):
        return self.result

    def predict_file(self, file_object: Any, top_k: int = 3, threshold: Any = None):
        return self.result

    def predict_bgr_frame(self, frame: Any, top_k: int = 3, threshold: Any = None):
        return self.result


def structured_response(material_guess: str = "plastic") -> str:
    return json.dumps(
        {
            "description": "A clear rigid container with a label.",
            "visible_features": ["transparent", "rigid", "label"],
            "material_guess": material_guess,
            "material_confidence": "high",
            "notes": "Check the local rules for caps.",
        }
    )


def test_extract_json_object_handles_code_fences() -> None:
    fenced = '```json\n{"description": "ok", "notes": ""}\n```'
    assert extract_json_object(fenced) == {"description": "ok", "notes": ""}
    assert extract_json_object("no json here") is None
    assert extract_json_object("[1, 2, 3]") is None


def test_material_guess_aliases_are_normalised() -> None:
    assert normalize_material_guess("Aluminium can") == "metal"
    assert normalize_material_guess("glass bottle") == "glass"
    assert normalize_material_guess("PLASTIC") == "plastic"
    assert normalize_material_guess("uncertain") is None
    assert normalize_material_guess("") is None


def test_prompt_keeps_classifier_authoritative() -> None:
    prompt = build_vision_prompt(make_prediction())
    assert "plastic" in prompt
    assert "classifier" in prompt.lower()
    assert "local recycling laws" in prompt


def test_vision_assistant_parses_structured_response() -> None:
    assistant = VisionAssistant(
        config=make_config(),
        backend=StubBackend(structured_response()),
    )
    description = assistant.describe(
        Image.new("RGB", (96, 96), "white"),
        make_prediction(),
    )

    assert description.available is True
    assert description.backend == "stub-vision"
    assert description.description.startswith("A clear rigid container")
    assert description.material_guess == "plastic"
    assert description.material_confidence == "high"
    assert description.classifier_agreement is True
    assert description.warning is None
    assert description.error is None
    assert description.latency_seconds >= 0.0


def test_disagreement_produces_a_warning() -> None:
    assistant = VisionAssistant(
        config=make_config(),
        backend=StubBackend(structured_response("glass")),
    )
    description = assistant.describe(
        Image.new("RGB", (96, 96), "white"),
        make_prediction("plastic"),
    )

    assert description.classifier_agreement is False
    assert description.warning is not None
    assert "classifier remains authoritative" in description.warning


def test_unstructured_response_is_shown_as_a_note() -> None:
    assistant = VisionAssistant(
        config=make_config(),
        backend=StubBackend("This looks like a plastic bottle."),
    )
    description = assistant.describe(
        Image.new("RGB", (96, 96), "white"),
        make_prediction(),
    )

    assert description.available is True
    assert description.description == "This looks like a plastic bottle."
    assert description.warning is not None
    assert "unstructured" in description.warning


def test_backend_failure_returns_a_graceful_fallback() -> None:
    assistant = VisionAssistant(
        config=make_config(),
        backend=StubBackend(error=RuntimeError("network down")),
    )
    description = assistant.describe(
        Image.new("RGB", (96, 96), "white"),
        make_prediction(low_confidence=True),
    )

    assert description.available is False
    assert "network down" in (description.error or "")
    assert "unavailable" in (description.warning or "").lower()
    assert "low" in (description.warning or "").lower()


def test_missing_token_disables_the_backend() -> None:
    assistant = VisionAssistant(config=make_config())
    assert assistant.backend is None
    assert assistant.backend_error is not None

    description = assistant.describe(
        Image.new("RGB", (96, 96), "white"),
        make_prediction(),
    )
    assert description.available is False
    assert description.error is not None


def test_analyze_image_combines_classifier_and_vision() -> None:
    prediction = make_prediction()
    assistant = VisionAssistant(
        config=make_config(),
        backend=StubBackend(structured_response()),
    )
    analysis = analyze_image(
        Image.new("RGB", (96, 96), "white"),
        assistant=assistant,
        classifier=StubClassifier(prediction),
    )

    assert analysis.prediction is prediction
    assert analysis.vision.available is True
    payload = analysis.to_dict()
    assert payload["prediction"]["predicted_class"] == "plastic"
    assert payload["vision"]["material_guess"] == "plastic"
