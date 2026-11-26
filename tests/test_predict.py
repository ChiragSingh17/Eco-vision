"""Tests for the trained classifier, prediction API, and webcam overlay."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.config import CLASS_NAMES, NUM_CLASSES
from src.predict import (
    ClassProbability,
    PredictionResult,
    WasteClassifier,
    WebcamError,
    draw_prediction_overlay,
    predict_image,
)
from src.preprocessing import load_image_from_path


def test_top_predictions_are_ranked_and_normalised(
    classifier: WasteClassifier,
    sample_image_path: Path,
) -> None:
    result = classifier.predict_path(sample_image_path, top_k=3)

    assert result.predicted_class in CLASS_NAMES
    assert 0.0 <= result.confidence <= 1.0
    assert len(result.top_predictions) == 3
    probabilities = [item.probability for item in result.top_predictions]
    assert probabilities == sorted(probabilities, reverse=True)
    assert abs(sum(result.probabilities.values()) - 1.0) < 1e-5
    assert set(result.probabilities) == set(CLASS_NAMES)
    assert result.image_size == 224


def test_all_input_types_produce_the_same_prediction(
    classifier: WasteClassifier,
    sample_image_path: Path,
) -> None:
    expected = classifier.predict_path(sample_image_path)
    raw = sample_image_path.read_bytes()
    pil_image = load_image_from_path(sample_image_path)

    with sample_image_path.open("rb") as handle:
        from_file = classifier.predict_file(handle)

    variants = {
        "bytes": classifier.predict_bytes(raw),
        "pil": classifier.predict_pil(pil_image),
        "file": from_file,
        "dispatch": predict_image(sample_image_path, classifier=classifier),
    }
    for label, result in variants.items():
        assert result.predicted_class == expected.predicted_class, label
        assert result.confidence == pytest.approx(expected.confidence, abs=1e-6)


def test_low_confidence_threshold_is_applied(
    classifier: WasteClassifier,
    sample_image_path: Path,
) -> None:
    always_low = classifier.predict_path(sample_image_path, threshold=1.0)
    assert always_low.low_confidence is True
    assert always_low.threshold == 1.0

    never_low = classifier.predict_path(sample_image_path, threshold=0.0)
    assert never_low.low_confidence is False


def test_invalid_threshold_is_rejected() -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        WasteClassifier(threshold=1.5)


def test_predict_image_rejects_unknown_sources(
    classifier: WasteClassifier,
) -> None:
    with pytest.raises(TypeError, match="Unsupported image source"):
        predict_image(12345, classifier=classifier)


def test_result_serialises_to_json_friendly_dict(
    classifier: WasteClassifier,
    sample_image_path: Path,
) -> None:
    payload = classifier.predict_path(sample_image_path).to_dict()
    assert payload["predicted_class"] in CLASS_NAMES
    assert len(payload["top_predictions"]) == 3
    assert len(payload["probabilities"]) == NUM_CLASSES


def test_overlay_preserves_frame_shape() -> None:
    result = PredictionResult(
        predicted_class="plastic",
        predicted_index=CLASS_NAMES.index("plastic"),
        confidence=0.91,
        top_predictions=(
            ClassProbability("plastic", 0.91),
            ClassProbability("glass", 0.05),
            ClassProbability("metal", 0.02),
        ),
        probabilities={name: 1 / NUM_CLASSES for name in CLASS_NAMES},
        low_confidence=False,
        threshold=0.6,
        model_name="resnet18",
        image_size=224,
    )
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    annotated = draw_prediction_overlay(frame, result, fps=12.5)
    assert annotated.shape == frame.shape
    assert annotated is not frame
    assert annotated.any()


def test_missing_opencv_raises_a_webcam_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import src.predict as predict_module

    monkeypatch.setattr(predict_module, "cv2", None)
    with pytest.raises(WebcamError, match="OpenCV is unavailable"):
        predict_module._require_cv2()
    with pytest.raises(WebcamError, match="OpenCV is unavailable"):
        predict_module.draw_prediction_overlay(
            np.zeros((64, 64, 3), dtype=np.uint8),
            PredictionResult(
                predicted_class="plastic",
                predicted_index=CLASS_NAMES.index("plastic"),
                confidence=0.9,
                top_predictions=(ClassProbability("plastic", 0.9),),
                probabilities={name: 0.0 for name in CLASS_NAMES},
                low_confidence=False,
                threshold=0.6,
                model_name="resnet18",
                image_size=224,
            ),
        )
