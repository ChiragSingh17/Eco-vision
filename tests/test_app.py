"""Smoke tests for the Streamlit application and every page."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

PAGES = ("home", "detection", "assistant", "analytics", "performance")


def make_prediction(
    class_name: str = "plastic",
    confidence: float = 0.92,
) -> SimpleNamespace:
    return SimpleNamespace(
        predicted_class=class_name,
        confidence=confidence,
        low_confidence=confidence < 0.6,
        top_predictions=(
            SimpleNamespace(class_name=class_name, probability=confidence),
            SimpleNamespace(class_name="glass", probability=0.05),
            SimpleNamespace(class_name="metal", probability=0.02),
        ),
        model_name="resnet18",
    )


def write_page_wrapper(tmp_path: Path, project_root: Path, name: str) -> Path:
    script = tmp_path / f"page_{name}.py"
    script.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(project_root)!r})\n"
        f"from app.pages import {name}\n"
        f"{name}.render()\n",
        encoding="utf-8",
    )
    return script


@pytest.fixture()
def app_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Point the app at a temporary history file and offline RAG settings."""
    history = tmp_path / "history.csv"
    monkeypatch.setenv("CLASSIFICATION_HISTORY_PATH", str(history))
    monkeypatch.setenv("RECYCLING_RAG_USE_LLM", "false")
    monkeypatch.setenv("RECYCLING_RAG_ALLOW_MODEL_DOWNLOAD", "false")

    from src.recycling_assistant import clear_recycling_assistant_cache

    clear_recycling_assistant_cache()
    return history


def seed_history(history: Path) -> None:
    from src.analytics import append_record, build_record

    append_record(
        build_record(make_prediction("plastic", 0.92), source="upload"),
        path=history,
    )
    append_record(
        build_record(make_prediction("glass", 0.55), source="webcam"),
        path=history,
    )


def test_app_entrypoint_loads(app_env, project_root: Path) -> None:
    seed_history(app_env)
    at = AppTest.from_file(
        str(project_root / "app" / "app.py"),
        default_timeout=180,
    )
    at.run()

    assert not at.exception
    assert any("EcoVision AI" in block.value for block in at.markdown)


@pytest.mark.parametrize("page", PAGES)
def test_page_renders_without_exception(
    page: str,
    app_env,
    tmp_path: Path,
    project_root: Path,
) -> None:
    seed_history(app_env)
    script = write_page_wrapper(tmp_path, project_root, page)
    at = AppTest.from_file(str(script), default_timeout=180)
    at.run()

    assert not at.exception, [error.value for error in at.exception]


def test_analytics_page_shows_seeded_history(
    app_env,
    tmp_path: Path,
    project_root: Path,
) -> None:
    seed_history(app_env)
    at = AppTest.from_file(
        str(write_page_wrapper(tmp_path, project_root, "analytics")),
        default_timeout=120,
    )
    at.run()

    assert not at.exception
    assert len(at.dataframe) == 1
    assert any("Most common class" in block.value for block in at.markdown)


def test_assistant_page_answers_a_question(
    app_env,
    tmp_path: Path,
    project_root: Path,
) -> None:
    at = AppTest.from_file(
        str(write_page_wrapper(tmp_path, project_root, "assistant")),
        default_timeout=240,
    )
    at.run()
    assert not at.exception
    assert at.chat_input

    at.chat_input[0].set_value("Can I recycle a glass jar?").run()
    assert not at.exception
    answer_text = "\n".join(block.value for block in at.markdown).lower()
    assert "glass" in answer_text


def test_detection_page_renders_a_stored_result(
    app_env,
    classifier,
    sample_image_path: Path,
    tmp_path: Path,
    project_root: Path,
) -> None:
    from src.predict import predict_image
    from src.recycling_assistant import get_recycling_assistant

    prediction = predict_image(sample_image_path)
    steps = get_recycling_assistant().guidance_for_class(
        prediction.predicted_class
    )

    at = AppTest.from_file(
        str(write_page_wrapper(tmp_path, project_root, "detection")),
        default_timeout=180,
    )
    at.session_state["detection_result"] = {
        "prediction": prediction,
        "vision": None,
        "steps": steps,
        "guidance_error": None,
    }
    at.run()

    assert not at.exception
    text = "\n".join(block.value for block in at.markdown).lower()
    assert prediction.predicted_class in text
    assert "recycling guidance" in text
