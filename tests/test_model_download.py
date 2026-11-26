"""Tests for the optional hosted-deployment checkpoint downloader."""

from __future__ import annotations

import io
from pathlib import Path

import huggingface_hub
import pytest

import src.model_download as downloader
from src.model_download import ModelDownloadError, download_model, maybe_download_model


class FakeResponse(io.BytesIO):
    def __enter__(self) -> "FakeResponse":
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


@pytest.fixture(autouse=True)
def clean_download_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep tests independent of the developer's real .env file."""
    monkeypatch.setattr(downloader, "load_dotenv", lambda *args, **kwargs: None)
    for name in (
        "MODEL_DOWNLOAD_URL",
        "MODEL_REPO_ID",
        "MODEL_FILENAME",
        "MODEL_DOWNLOAD_TOKEN",
        "HF_TOKEN",
    ):
        monkeypatch.delenv(name, raising=False)


def test_missing_checkpoint_is_a_noop_without_configuration(tmp_path: Path) -> None:
    target = tmp_path / "models" / "waste_classifier.pth"

    assert maybe_download_model(target) is False
    assert not target.exists()


def test_existing_checkpoint_is_never_downloaded(tmp_path: Path) -> None:
    target = tmp_path / "waste_classifier.pth"
    target.write_bytes(b"existing-checkpoint")

    assert maybe_download_model(target) is False
    assert target.read_bytes() == b"existing-checkpoint"


def test_url_download_writes_atomically_and_uses_token(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    payload = b"x" * 2048
    requests: list = []

    def fake_urlopen(request, timeout=None):  # type: ignore[no-untyped-def]
        requests.append(request)
        return FakeResponse(payload)

    monkeypatch.setenv("MODEL_DOWNLOAD_URL", "https://example.com/model.pth")
    monkeypatch.setenv("MODEL_DOWNLOAD_TOKEN", "secret-token")
    monkeypatch.setattr(downloader, "urlopen", fake_urlopen)

    target = tmp_path / "models" / "waste_classifier.pth"
    result = download_model(target)

    assert result == target
    assert target.read_bytes() == payload
    assert not target.with_name(target.name + ".part").exists()
    assert requests[0].get_header("Authorization") == "Bearer secret-token"


def test_small_or_html_download_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fake_urlopen(request, timeout=None):  # type: ignore[no-untyped-def]
        return FakeResponse(b"<html>not a checkpoint</html>")

    monkeypatch.setenv("MODEL_DOWNLOAD_URL", "https://example.com/model.pth")
    monkeypatch.setattr(downloader, "urlopen", fake_urlopen)

    target = tmp_path / "waste_classifier.pth"
    with pytest.raises(ModelDownloadError, match="too small"):
        download_model(target)

    assert not target.exists()
    assert not target.with_name(target.name + ".part").exists()


def test_hugging_face_repo_download_copies_to_target(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    payload = b"y" * 2048
    calls: list[tuple[str, str, str]] = []

    def fake_hf_download(repo_id, filename, token, cache_dir):  # type: ignore[no-untyped-def]
        calls.append((repo_id, filename, token or ""))
        source = Path(cache_dir) / filename
        source.write_bytes(payload)
        return source

    monkeypatch.setenv("MODEL_REPO_ID", "ChiragSingh17/ecovision-model")
    monkeypatch.setenv("HF_TOKEN", "hf_secret")
    monkeypatch.setenv("MODEL_FILENAME", "waste_classifier.pth")
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        fake_hf_download,
    )

    target = tmp_path / "waste_classifier.pth"
    download_model(target)

    assert target.read_bytes() == payload
    assert calls == [
        ("ChiragSingh17/ecovision-model", "waste_classifier.pth", "hf_secret")
    ]
