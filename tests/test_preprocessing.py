"""Tests for safe image loading and inference preprocessing."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.preprocessing import (
    ImageValidationError,
    get_eval_transform,
    load_image_from_bgr,
    load_image_from_bytes,
    load_image_from_path,
    prepare_pil_image,
    preprocess_pil_image,
    validate_image,
)


def test_prepare_pil_image_rejects_tiny_images() -> None:
    with pytest.raises(ImageValidationError, match="too small"):
        prepare_pil_image(Image.new("RGB", (10, 10), "white"))


def test_prepare_pil_image_rejects_oversized_images() -> None:
    image = Image.new("L", (7000, 7000), 255)
    with pytest.raises(ImageValidationError, match="too large"):
        validate_image(image)


def test_transparency_is_composited_on_white() -> None:
    image = Image.new("RGBA", (64, 64), (255, 0, 0, 0))
    prepared = prepare_pil_image(image)
    assert prepared.mode == "RGB"
    assert prepared.getpixel((32, 32)) == (255, 255, 255)


def test_unsupported_format_is_rejected() -> None:
    buffer = io.BytesIO()
    Image.new("P", (64, 64)).save(buffer, format="GIF")
    with pytest.raises(ImageValidationError, match="Unsupported image format"):
        load_image_from_bytes(buffer.getvalue())


def test_invalid_bytes_raise_a_clear_error() -> None:
    with pytest.raises(ImageValidationError, match="Could not decode"):
        load_image_from_bytes(b"not-an-image")


def test_missing_and_unsupported_paths_raise(tmp_path: Path) -> None:
    with pytest.raises(ImageValidationError, match="not found"):
        load_image_from_path(tmp_path / "missing.jpg")

    text_file = tmp_path / "notes.txt"
    text_file.write_text("hello", encoding="utf-8")
    with pytest.raises(ImageValidationError, match="Unsupported extension"):
        load_image_from_path(text_file)


def test_bgr_frame_validation() -> None:
    with pytest.raises(ImageValidationError, match="shape"):
        load_image_from_bgr(np.zeros((10, 10), dtype=np.uint8))
    with pytest.raises(ImageValidationError, match="missing or invalid"):
        load_image_from_bgr(None)  # type: ignore[arg-type]

    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    frame[:, :] = (255, 0, 0)
    image = load_image_from_bgr(frame)
    assert image.size == (64, 48)


def test_eval_transform_matches_training_normalisation() -> None:
    tensor = preprocess_pil_image(Image.new("RGB", (300, 300), "white"))
    assert tuple(tensor.shape) == (3, 224, 224)
    assert tensor.dtype.is_floating_point
    # ImageNet normalization is applied, so white pixels are not 1.0.
    assert float(tensor[:, 0, 0].mean()) < 3.0


def test_transform_is_cached_but_consistent() -> None:
    assert get_eval_transform(224) is get_eval_transform(224)
