"""Tests for classification history storage and analytics aggregates."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from src.analytics import (
    HistoryError,
    append_record,
    build_record,
    clear_history,
    confidence_bucket,
    empty_history,
    history_csv_bytes,
    load_history,
    recent_history,
    record_classification,
    resolve_history_path,
    summarize_history,
)
from src.config import CLASS_NAMES, HISTORY_PATH


def make_prediction(
    class_name: str = "plastic",
    confidence: float = 0.9,
    low_confidence: bool = False,
    second_class: str = "glass",
    second_confidence: float = 0.05,
) -> SimpleNamespace:
    return SimpleNamespace(
        predicted_class=class_name,
        confidence=confidence,
        low_confidence=low_confidence,
        top_predictions=(
            SimpleNamespace(class_name=class_name, probability=confidence),
            SimpleNamespace(
                class_name=second_class, probability=second_confidence
            ),
        ),
        model_name="resnet18",
    )


def test_history_path_defaults_to_project_configuration() -> None:
    assert resolve_history_path() == HISTORY_PATH
    assert resolve_history_path("custom.csv") == Path("custom.csv")


def test_append_and_load_roundtrip(tmp_path: Path) -> None:
    history = tmp_path / "history.csv"
    prediction = make_prediction()

    record = record_classification(
        prediction,
        source="upload",
        image_name="bottle.jpg",
        path=history,
    )

    assert history.exists()
    assert record["predicted_class"] == "plastic"
    assert record["second_class"] == "glass"

    frame = load_history(history)
    assert len(frame) == 1
    assert frame.loc[0, "predicted_class"] == "plastic"
    assert frame.loc[0, "confidence"] == pytest.approx(0.9)
    assert bool(frame.loc[0, "low_confidence"]) is False
    assert frame.loc[0, "source"] == "upload"
    assert frame.loc[0, "image_name"] == "bottle.jpg"
    assert pd.api.types.is_datetime64_any_dtype(frame["timestamp"])


def test_multiple_records_and_summary(tmp_path: Path) -> None:
    history = tmp_path / "history.csv"
    records = [
        build_record(make_prediction("plastic", 0.91, False), source="upload"),
        build_record(make_prediction("glass", 0.55, True), source="webcam"),
        build_record(make_prediction("plastic", 0.70, False), source="upload"),
    ]
    for record in records:
        append_record(record, path=history)

    frame = load_history(history)
    summary = summarize_history(frame)

    assert summary["total"] == 3
    assert summary["average_confidence"] == pytest.approx((0.91 + 0.55 + 0.70) / 3)
    assert summary["low_confidence_count"] == 1
    assert summary["low_confidence_rate"] == pytest.approx(1 / 3)
    assert summary["most_common_class"] == "plastic"
    assert summary["class_counts"]["plastic"] == 2
    assert summary["class_counts"]["glass"] == 1
    assert summary["class_counts"]["metal"] == 0
    assert summary["source_counts"] == {"upload": 2, "webcam": 1}
    assert summary["confidence_buckets"]["< 60% (low)"] == 1
    assert summary["confidence_buckets"]["90-100%"] == 1
    assert sum(summary["daily_counts"].values()) == 3


def test_empty_history_summary(tmp_path: Path) -> None:
    frame = load_history(tmp_path / "missing.csv")
    assert frame.empty
    assert list(frame.columns)[:3] == [
        "timestamp",
        "predicted_class",
        "confidence",
    ]

    summary = summarize_history(frame)
    assert summary["total"] == 0
    assert summary["most_common_class"] is None
    assert set(summary["class_counts"]) == set(CLASS_NAMES)
    assert summarize_history(empty_history())["total"] == 0


def test_clear_history(tmp_path: Path) -> None:
    history = tmp_path / "history.csv"
    append_record(build_record(make_prediction()), path=history)
    assert history.exists()

    assert clear_history(history) is True
    assert not history.exists()
    assert clear_history(history) is False


def test_invalid_records_are_rejected() -> None:
    with pytest.raises(ValueError, match="Unknown source"):
        build_record(make_prediction(), source="satellite")
    with pytest.raises(ValueError, match="Unknown predicted class"):
        build_record(make_prediction(class_name="compost"))
    with pytest.raises(ValueError, match="Confidence"):
        build_record(make_prediction(confidence=1.5))


def test_confidence_bucket_boundaries() -> None:
    assert confidence_bucket(0.0) == "< 60% (low)"
    assert confidence_bucket(0.599) == "< 60% (low)"
    assert confidence_bucket(0.60) == "60-75%"
    assert confidence_bucket(0.75) == "75-90%"
    assert confidence_bucket(0.90) == "90-100%"
    assert confidence_bucket(1.0) == "90-100%"


def test_recent_history_and_csv_export(tmp_path: Path) -> None:
    history = tmp_path / "history.csv"
    for class_name in ("plastic", "glass", "metal"):
        append_record(
            build_record(make_prediction(class_name), source="upload"),
            path=history,
        )

    frame = load_history(history)
    recent = recent_history(frame, limit=2)
    assert len(recent) == 2
    assert list(recent.columns) == [
        "timestamp",
        "predicted_class",
        "confidence",
        "low_confidence",
        "source",
        "image_name",
    ]
    assert recent["confidence"].str.endswith("%").all()

    exported = history_csv_bytes(frame)
    assert exported.startswith(b"timestamp,predicted_class")
    assert len(exported.splitlines()) == 4


def test_corrupt_history_raises_a_clear_error(tmp_path: Path) -> None:
    history = tmp_path / "history.csv"
    history.write_text('timestamp,predicted_class\n"unclosed\n', encoding="utf-8")
    with pytest.raises(HistoryError, match="Could not read"):
        load_history(history)
