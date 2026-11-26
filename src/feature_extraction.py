"""Explainable handcrafted features for the Scikit-learn baseline.

The baseline does not "see" an image the way a CNN does. Instead, it receives a
fixed list of measurements:

- HSV colour histograms: which colours are common?
- Colour moments: average brightness/saturation and variation.
- Grayscale histogram: overall light/dark distribution.
- Edge and texture statistics: smooth glass/metal versus rough paper/cardboard.

These features are intentionally simple so a beginner can explain them in an
interview. The deep-learning model in Stage 4 will learn its own features.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
from tqdm import tqdm

FEATURE_VERSION = "1.0"
FEATURE_IMAGE_SIZE = (256, 256)
HISTOGRAM_BINS = 32

BGR_CHANNELS: tuple[str, ...] = ("b", "g", "r")
HSV_CHANNELS: tuple[str, ...] = ("h", "s", "v")


class FeatureExtractionError(RuntimeError):
    """Raised when an image cannot be loaded or converted to features."""


def get_feature_names() -> list[str]:
    """Return feature names in exactly the same order as the feature vector."""
    names: list[str] = []

    # 3 HSV channels x 32 bins = 96 histogram features.
    for channel_name in HSV_CHANNELS:
        names.extend(
            f"hsv_{channel_name}_hist_{index:02d}"
            for index in range(HISTOGRAM_BINS)
        )

    # Mean and standard deviation for BGR and HSV channels = 12 features.
    for channel_name in BGR_CHANNELS:
        names.extend(
            [f"bgr_{channel_name}_mean", f"bgr_{channel_name}_std"]
        )
    for channel_name in HSV_CHANNELS:
        names.extend(
            [f"hsv_{channel_name}_mean", f"hsv_{channel_name}_std"]
        )

    # 32 grayscale histogram features.
    names.extend(
        f"gray_hist_{index:02d}" for index in range(HISTOGRAM_BINS)
    )

    # 6 texture / edge features.
    names.extend(
        [
            "sobel_mean",
            "sobel_std",
            "sobel_p90",
            "laplacian_variance",
            "canny_edge_density",
            "gray_entropy",
        ]
    )

    return names


def load_image_bgr(path: Path) -> np.ndarray:
    """Read an image with OpenCV using a Unicode-safe file read.

    cv2.imread can fail on some Windows paths. np.fromfile + imdecode handles
    spaces and non-ASCII folder names more reliably.
    """
    try:
        file_bytes = np.fromfile(str(path), dtype=np.uint8)
    except OSError as exc:
        raise FeatureExtractionError(f"Could not read {path}: {exc}") from exc

    if file_bytes.size == 0:
        raise FeatureExtractionError(f"Image file is empty: {path}")

    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
    if image is None:
        raise FeatureExtractionError(f"OpenCV could not decode: {path}")
    return image


def extract_features_from_image(image_bgr: np.ndarray) -> np.ndarray:
    """Convert one OpenCV BGR image into a 146-value feature vector."""
    if image_bgr is None or image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise FeatureExtractionError("Expected a BGR image with three channels.")

    # Resize to a fixed size so every image produces the same number of values.
    image = cv2.resize(
        image_bgr,
        FEATURE_IMAGE_SIZE,
        interpolation=cv2.INTER_AREA,
    )
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    feature_parts: list[np.ndarray] = []

    # HSV is useful because hue separates colours from brightness. The value
    # channel is less affected by shadows than raw RGB.
    hsv_ranges = ((0, 180), (0, 256), (0, 256))
    for channel_index, value_range in enumerate(hsv_ranges):
        histogram = cv2.calcHist(
            [hsv],
            [channel_index],
            None,
            [HISTOGRAM_BINS],
            list(value_range),
        ).flatten()
        histogram = histogram / (histogram.sum() + 1e-8)
        feature_parts.append(histogram.astype(np.float32))

    # Colour moments describe the average colour and its variation.
    for channel_index in range(3):
        values = image[:, :, channel_index].astype(np.float32) / 255.0
        feature_parts.append(
            np.array([values.mean(), values.std()], dtype=np.float32)
        )

    hsv_scales = (180.0, 255.0, 255.0)
    for channel_index, scale in enumerate(hsv_scales):
        values = hsv[:, :, channel_index].astype(np.float32) / scale
        feature_parts.append(
            np.array([values.mean(), values.std()], dtype=np.float32)
        )

    # Grayscale histogram describes the light/dark distribution.
    gray_histogram = cv2.calcHist(
        [gray], [0], None, [HISTOGRAM_BINS], [0, 256]
    ).flatten()
    gray_histogram = gray_histogram / (gray_histogram.sum() + 1e-8)
    feature_parts.append(gray_histogram.astype(np.float32))

    # Sobel gradients measure edge strength and texture.
    sobel_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
    magnitude = cv2.magnitude(sobel_x, sobel_y) / 255.0
    feature_parts.append(
        np.array(
            [
                magnitude.mean(),
                magnitude.std(),
                np.percentile(magnitude, 90),
            ],
            dtype=np.float32,
        )
    )

    # Laplacian variance is high for detailed/rough textures.
    laplacian = cv2.Laplacian(gray, cv2.CV_64F)
    feature_parts.append(
        np.array(
            [laplacian.var() / (255.0 * 255.0)],
            dtype=np.float32,
        )
    )

    # Canny edge density is a simple, explainable edge-coverage measure.
    edges = cv2.Canny(gray, 50, 150)
    feature_parts.append(
        np.array([(edges > 0).mean()], dtype=np.float32)
    )

    # Normalized histogram entropy: low for plain backgrounds, high for busy
    # textures and cluttered objects.
    probabilities = gray_histogram[gray_histogram > 0]
    entropy = -np.sum(probabilities * np.log2(probabilities))
    entropy = entropy / np.log2(HISTOGRAM_BINS)
    feature_parts.append(np.array([entropy], dtype=np.float32))

    feature_vector = np.concatenate(feature_parts).astype(np.float32)
    expected_length = len(get_feature_names())
    if feature_vector.shape[0] != expected_length:
        raise FeatureExtractionError(
            f"Feature length mismatch: {feature_vector.shape[0]} != "
            f"{expected_length}"
        )
    return feature_vector


def extract_features_from_path(path: Path) -> np.ndarray:
    """Load one image and return its handcrafted feature vector."""
    return extract_features_from_image(load_image_bgr(path))


def extract_feature_matrix(
    paths: Sequence[Path],
    description: str = "Extracting features",
) -> np.ndarray:
    """Extract features for many images and stack them into a 2D matrix."""
    rows: list[np.ndarray] = []
    for path in tqdm(paths, desc=description, unit="img", leave=False):
        try:
            rows.append(extract_features_from_path(path))
        except FeatureExtractionError as exc:
            raise FeatureExtractionError(
                f"Feature extraction failed for {path}: {exc}"
            ) from exc

    if not rows:
        raise FeatureExtractionError("No images were provided.")

    return np.vstack(rows).astype(np.float32)


if __name__ == "__main__":
    # A quick manual check: print the feature layout without needing an image.
    names = get_feature_names()
    print(f"Feature version: {FEATURE_VERSION}")
    print(f"Number of features: {len(names)}")
    print("First 5:", names[:5])
    print("Last 6:", names[-6:])
