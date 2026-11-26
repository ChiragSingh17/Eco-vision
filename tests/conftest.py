"""Shared pytest configuration for the EcoVision AI test suite."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@pytest.fixture(scope="session")
def project_root() -> Path:
    """Absolute path to the project root."""
    return PROJECT_ROOT


@pytest.fixture(scope="session")
def sample_image_path(project_root: Path) -> Path:
    """Return a real validation image, or skip when the dataset is absent."""
    candidates = sorted(
        (project_root / "data" / "processed" / "val" / "cardboard").glob("*.jpg")
    )
    if not candidates:
        pytest.skip("Validation images are not available on this machine.")
    return candidates[0]


@pytest.fixture(scope="session")
def classifier():
    """Load the trained classifier once, or skip when the checkpoint is absent."""
    from src.predict import ModelLoadError, get_classifier

    try:
        return get_classifier()
    except ModelLoadError as error:
        pytest.skip(str(error))
