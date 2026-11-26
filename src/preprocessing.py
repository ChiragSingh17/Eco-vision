"""Stage 5: safe image loading, validation, and model preprocessing."""

from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError
from torch import Tensor
from torchvision import transforms

from src.config import IMAGE_SIZE, SUPPORTED_IMAGE_EXTENSIONS

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

SUPPORTED_PIL_FORMATS: frozenset[str] = frozenset(
    {"JPEG", "PNG", "BMP", "WEBP"}
)
MIN_IMAGE_SIDE = 32
MAX_IMAGE_PIXELS = 40_000_000


class ImageValidationError(ValueError):
    """Raised when an image is missing, unreadable, or unsuitable."""


def get_eval_transform(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Deterministic preprocessing used by validation, test, and inference."""
    return _get_eval_transform(int(image_size))


@lru_cache(maxsize=4)
def _get_eval_transform(image_size: int) -> transforms.Compose:
    resize_size = int(round(image_size * 256 / 224))
    return transforms.Compose(
        [
            transforms.Resize(resize_size),
            transforms.CenterCrop(image_size),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def validate_image(image: Image.Image) -> None:
    """Reject empty, tiny, or excessively large images."""
    if image.width < MIN_IMAGE_SIDE or image.height < MIN_IMAGE_SIDE:
        raise ImageValidationError(
            f"Image is too small ({image.width}x{image.height}). "
            f"Minimum side is {MIN_IMAGE_SIDE} pixels."
        )
    if image.width * image.height > MAX_IMAGE_PIXELS:
        raise ImageValidationError(
            f"Image is too large ({image.width}x{image.height}). "
            f"Maximum is {MAX_IMAGE_PIXELS:,} pixels."
        )
    if (
        image.format is not None
        and image.format.upper() not in SUPPORTED_PIL_FORMATS
    ):
        raise ImageValidationError(
            f"Unsupported image format: {image.format}. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_PIL_FORMATS))}."
        )


def _to_rgb(image: Image.Image) -> Image.Image:
    """Convert any Pillow mode to RGB, compositing transparency on white."""
    if image.mode == "RGB":
        return image.copy()
    if image.mode in {"RGBA", "LA"} or "transparency" in image.info:
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        background.alpha_composite(rgba)
        return background.convert("RGB")
    return image.convert("RGB")


def prepare_pil_image(image: Image.Image) -> Image.Image:
    """Apply EXIF orientation, validate, and return a safe RGB image."""
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL.Image.Image instance.")
    oriented = ImageOps.exif_transpose(image)
    rgb_image = _to_rgb(oriented)
    validate_image(rgb_image)
    return rgb_image


def load_image_from_path(path: str | Path) -> Image.Image:
    """Load an image from disk with extension and content validation."""
    image_path = Path(path)
    if not image_path.exists():
        raise ImageValidationError(f"Image not found: {image_path}")
    if not image_path.is_file():
        raise ImageValidationError(f"Path is not a file: {image_path}")
    if image_path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ImageValidationError(
            f"Unsupported extension: {image_path.suffix}. "
            f"Supported: {', '.join(SUPPORTED_IMAGE_EXTENSIONS)}."
        )

    try:
        with Image.open(image_path) as image:
            image.load()
            validate_image(image)
            return prepare_pil_image(image)
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise ImageValidationError(
            f"Could not read image: {image_path}. {error}"
        ) from error


def load_image_from_bytes(data: bytes | bytearray) -> Image.Image:
    """Load an uploaded image from raw bytes."""
    if not data:
        raise ImageValidationError("Uploaded image is empty.")
    try:
        with Image.open(io.BytesIO(bytes(data))) as image:
            image.load()
            validate_image(image)
            return prepare_pil_image(image)
    except (UnidentifiedImageError, OSError, ValueError) as error:
        raise ImageValidationError(
            f"Could not decode uploaded image. {error}"
        ) from error


def load_image_from_file(file_object: BinaryIO) -> Image.Image:
    """Read a Streamlit-style uploaded file and reset its pointer."""
    if not hasattr(file_object, "read"):
        raise TypeError("Expected a file-like object with a read() method.")
    try:
        data = file_object.read()
    finally:
        if hasattr(file_object, "seek"):
            file_object.seek(0)
    return load_image_from_bytes(data)


def load_image_from_bgr(frame: np.ndarray) -> Image.Image:
    """Convert an OpenCV BGR frame to a validated RGB Pillow image."""
    if frame is None or not isinstance(frame, np.ndarray):
        raise ImageValidationError("Webcam frame is missing or invalid.")
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ImageValidationError(
            "Expected a BGR frame with shape (height, width, 3)."
        )
    if frame.size == 0:
        raise ImageValidationError("Webcam frame is empty.")
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return prepare_pil_image(Image.fromarray(rgb_frame))


def preprocess_pil_image(
    image: Image.Image,
    image_size: int = IMAGE_SIZE,
) -> Tensor:
    """Return a normalized (3, H, W) tensor for a PIL image."""
    rgb_image = prepare_pil_image(image)
    return get_eval_transform(image_size)(rgb_image)


def preprocess_path(
    path: str | Path,
    image_size: int = IMAGE_SIZE,
) -> Tensor:
    """Load and preprocess an image from disk."""
    return preprocess_pil_image(load_image_from_path(path), image_size)


def preprocess_bytes(
    data: bytes | bytearray,
    image_size: int = IMAGE_SIZE,
) -> Tensor:
    """Decode and preprocess an uploaded image."""
    return preprocess_pil_image(load_image_from_bytes(data), image_size)


def preprocess_bgr_frame(
    frame: np.ndarray,
    image_size: int = IMAGE_SIZE,
) -> Tensor:
    """Convert and preprocess an OpenCV webcam frame."""
    return preprocess_pil_image(load_image_from_bgr(frame), image_size)
