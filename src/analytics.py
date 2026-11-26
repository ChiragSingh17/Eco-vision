"""Stage 8: classification history storage and analytics helpers."""

from __future__ import annotations

import csv
import os
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from dotenv import load_dotenv

from src.config import CLASS_NAMES, HISTORY_PATH, PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env", override=False)

HISTORY_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "predicted_class",
    "confidence",
    "low_confidence",
    "second_class",
    "second_confidence",
    "source",
    "image_name",
    "vision_available",
    "vision_material_guess",
    "model_name",
)

VALID_SOURCES: tuple[str, ...] = ("upload", "webcam", "assistant", "demo")
CONFIDENCE_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("< 60% (low)", 0.0, 0.60),
    ("60-75%", 0.60, 0.75),
    ("75-90%", 0.75, 0.90),
    ("90-100%", 0.90, 1.01),
)


class HistoryError(RuntimeError):
    """Raised when the classification history cannot be read or written."""


def resolve_history_path(path: str | Path | None = None) -> Path:
    """Resolve the history CSV path, honouring an explicit or env override."""
    if path is not None:
        return Path(path)
    env_value = (os.getenv("CLASSIFICATION_HISTORY_PATH") or "").strip()
    if env_value:
        env_path = Path(env_value)
        return env_path if env_path.is_absolute() else PROJECT_ROOT / env_path
    return HISTORY_PATH


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def build_record(
    prediction: Any,
    source: str = "upload",
    image_name: str | None = None,
    vision: Any | None = None,
    timestamp: datetime | None = None,
) -> dict[str, Any]:
    """Build one flat history row from a PredictionResult-like object."""
    if source not in VALID_SOURCES:
        raise ValueError(
            f"Unknown source '{source}'. Expected one of: "
            f"{', '.join(VALID_SOURCES)}."
        )

    top_predictions = tuple(getattr(prediction, "top_predictions", ()) or ())
    second = top_predictions[1] if len(top_predictions) > 1 else None
    predicted_class = str(getattr(prediction, "predicted_class", "unknown"))
    if predicted_class not in CLASS_NAMES:
        raise ValueError(f"Unknown predicted class: {predicted_class}")

    confidence = float(getattr(prediction, "confidence", 0.0))
    if not 0.0 <= confidence <= 1.0:
        raise ValueError("Confidence must be between 0 and 1.")

    vision_available = bool(getattr(vision, "available", False)) if vision else False
    vision_guess = getattr(vision, "material_guess", None) if vision else None

    moment = timestamp or datetime.now().astimezone()
    return {
        "timestamp": moment.isoformat(timespec="seconds"),
        "predicted_class": predicted_class,
        "confidence": round(confidence, 6),
        "low_confidence": bool(getattr(prediction, "low_confidence", False)),
        "second_class": getattr(second, "class_name", "") if second else "",
        "second_confidence": (
            round(float(getattr(second, "probability", 0.0)), 6) if second else ""
        ),
        "source": source,
        "image_name": (image_name or "").strip()[:200],
        "vision_available": vision_available,
        "vision_material_guess": vision_guess or "",
        "model_name": str(getattr(prediction, "model_name", "")),
    }


def append_record(
    record: dict[str, Any],
    path: str | Path | None = None,
) -> Path:
    """Append one row to the history CSV, creating the file if needed."""
    history_path = resolve_history_path(path)
    history_path.parent.mkdir(parents=True, exist_ok=True)
    row = {column: record.get(column, "") for column in HISTORY_COLUMNS}
    try:
        needs_header = (
            not history_path.exists() or history_path.stat().st_size == 0
        )
        with history_path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=HISTORY_COLUMNS)
            if needs_header:
                writer.writeheader()
            writer.writerow(row)
    except OSError as error:
        raise HistoryError(
            f"Could not write classification history: {error}"
        ) from error
    return history_path


def record_classification(
    prediction: Any,
    source: str = "upload",
    image_name: str | None = None,
    vision: Any | None = None,
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Build and append a history record, returning the stored row."""
    record = build_record(
        prediction,
        source=source,
        image_name=image_name,
        vision=vision,
    )
    append_record(record, path=path)
    return record


def empty_history() -> pd.DataFrame:
    """Return an empty history table with the expected columns and dtypes."""
    frame = pd.DataFrame({column: pd.Series(dtype="object") for column in HISTORY_COLUMNS})
    return frame


def load_history(path: str | Path | None = None) -> pd.DataFrame:
    """Load the history CSV as a typed DataFrame."""
    history_path = resolve_history_path(path)
    if not history_path.exists() or history_path.stat().st_size == 0:
        return empty_history()

    try:
        frame = pd.read_csv(history_path)
    except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as error:
        raise HistoryError(
            f"Could not read classification history: {error}"
        ) from error

    for column in HISTORY_COLUMNS:
        if column not in frame.columns:
            frame[column] = ""

    frame = frame[list(HISTORY_COLUMNS)].copy()
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], errors="coerce")
    frame["confidence"] = pd.to_numeric(frame["confidence"], errors="coerce")
    frame["second_confidence"] = pd.to_numeric(
        frame["second_confidence"], errors="coerce"
    )
    frame["low_confidence"] = frame["low_confidence"].map(_as_bool)
    frame["vision_available"] = frame["vision_available"].map(_as_bool)
    frame["predicted_class"] = frame["predicted_class"].astype(str).str.lower()
    frame["source"] = frame["source"].fillna("upload").astype(str).str.lower()
    frame = frame.dropna(subset=["confidence"])
    frame["date"] = frame["timestamp"].dt.date
    return frame.reset_index(drop=True)


def clear_history(path: str | Path | None = None) -> bool:
    """Delete the history file. Returns True when a file was removed."""
    history_path = resolve_history_path(path)
    try:
        if history_path.exists():
            history_path.unlink()
            return True
    except OSError as error:
        raise HistoryError(
            f"Could not delete classification history: {error}"
        ) from error
    return False


def confidence_bucket(confidence: float) -> str:
    """Return the display label for a confidence bucket."""
    for label, lower, upper in CONFIDENCE_BUCKETS:
        if lower <= confidence < upper:
            return label
    return CONFIDENCE_BUCKETS[-1][0]


def summarize_history(frame: pd.DataFrame) -> dict[str, Any]:
    """Compute the aggregates shown on the analytics page."""
    if frame.empty:
        return {
            "total": 0,
            "average_confidence": 0.0,
            "low_confidence_count": 0,
            "low_confidence_rate": 0.0,
            "most_common_class": None,
            "class_counts": {name: 0 for name in CLASS_NAMES},
            "source_counts": {},
            "confidence_buckets": {label: 0 for label, _, _ in CONFIDENCE_BUCKETS},
            "vision_available_count": 0,
            "daily_counts": {},
            "first_timestamp": None,
            "last_timestamp": None,
        }

    working = frame.copy()
    working["confidence"] = pd.to_numeric(working["confidence"], errors="coerce")
    working = working.dropna(subset=["confidence"])
    if working.empty:
        return summarize_history(empty_history())

    total = int(len(working))
    class_counts = {
        name: int((working["predicted_class"] == name).sum())
        for name in CLASS_NAMES
    }
    most_common = max(class_counts, key=class_counts.get) if total else None
    if most_common is not None and class_counts[most_common] == 0:
        most_common = None

    source_counts = {
        str(name): int(count)
        for name, count in working["source"].value_counts().items()
    }
    bucket_counts = {label: 0 for label, _, _ in CONFIDENCE_BUCKETS}
    for confidence in working["confidence"]:
        bucket_counts[confidence_bucket(float(confidence))] += 1

    daily = (
        working.dropna(subset=["timestamp"])
        .groupby(working["timestamp"].dt.date)
        .size()
        .sort_index()
    )

    low_count = int(working["low_confidence"].sum())
    return {
        "total": total,
        "average_confidence": float(working["confidence"].mean()),
        "low_confidence_count": low_count,
        "low_confidence_rate": low_count / total,
        "most_common_class": most_common,
        "class_counts": class_counts,
        "source_counts": source_counts,
        "confidence_buckets": bucket_counts,
        "vision_available_count": int(working["vision_available"].sum()),
        "daily_counts": {
            str(day): int(count) for day, count in daily.items()
        },
        "first_timestamp": working["timestamp"].min(),
        "last_timestamp": working["timestamp"].max(),
    }


def history_csv_bytes(frame: pd.DataFrame) -> bytes:
    """Serialise a history table for the Streamlit download button."""
    return frame.to_csv(index=False).encode("utf-8")


def recent_history(frame: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
    """Return the newest rows with friendlier display columns."""
    if frame.empty:
        return frame
    columns = [
        "timestamp",
        "predicted_class",
        "confidence",
        "low_confidence",
        "source",
        "image_name",
    ]
    display = frame.sort_values("timestamp", ascending=False).head(limit)
    display = display[columns].copy()
    display["confidence"] = (display["confidence"] * 100).round(1).astype(str) + "%"
    return display.reset_index(drop=True)
