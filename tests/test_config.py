"""Tests for shared project configuration."""

from __future__ import annotations

from pathlib import Path

from src.config import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    MODEL_PATH,
    NUM_CLASSES,
    PROJECT_ROOT,
    ensure_project_directories,
)


def test_class_order_is_stable() -> None:
    assert CLASS_NAMES == (
        "cardboard",
        "glass",
        "metal",
        "paper",
        "plastic",
        "trash",
    )
    assert NUM_CLASSES == 6
    assert CLASS_TO_INDEX["cardboard"] == 0
    assert CLASS_TO_INDEX["trash"] == 5


def test_paths_stay_inside_the_project() -> None:
    assert PROJECT_ROOT.exists()
    assert PROJECT_ROOT in MODEL_PATH.parents
    assert Path(PROJECT_ROOT, "src", "config.py").exists()


def test_ensure_project_directories_is_idempotent() -> None:
    ensure_project_directories()
    ensure_project_directories()
    for relative in (
        "data/raw",
        "data/processed/train",
        "data/processed/val",
        "data/processed/test",
        "models",
        "reports",
        "knowledge_base",
    ):
        assert (PROJECT_ROOT / relative).is_dir()
