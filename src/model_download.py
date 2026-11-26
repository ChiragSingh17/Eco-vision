"""Optional ResNet18 checkpoint downloader for hosted deployments.

The trained checkpoint is intentionally excluded from Git. On a hosted app,
set one of these deployment secrets:

* ``MODEL_DOWNLOAD_URL`` -- direct URL to the ``.pth`` file, for example a
  GitHub Release asset or a signed cloud-storage URL.
* ``MODEL_REPO_ID`` -- Hugging Face model repo such as ``you/ecovision-model``.
  ``MODEL_FILENAME`` defaults to ``waste_classifier.pth``.

``HF_TOKEN`` is reused as the token for private Hugging Face repos. A separate
``MODEL_DOWNLOAD_TOKEN`` can be used for private release assets.
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen

from dotenv import load_dotenv

from src.config import MODEL_PATH, PROJECT_ROOT

_MIN_CHECKPOINT_BYTES = 1024


class ModelDownloadError(RuntimeError):
    """Raised when an optional checkpoint download cannot be completed."""


def _clean(value: str | None) -> str:
    return (value or "").strip()


def _download_config() -> tuple[str, str, str, str]:
    """Return (url, repo_id, token, filename) from environment/.env."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    return (
        _clean(os.getenv("MODEL_DOWNLOAD_URL")),
        _clean(os.getenv("MODEL_REPO_ID")),
        _clean(os.getenv("MODEL_DOWNLOAD_TOKEN"))
        or _clean(os.getenv("HF_TOKEN")),
        _clean(os.getenv("MODEL_FILENAME")) or MODEL_PATH.name,
    )


def is_configured() -> bool:
    """Return True when a checkpoint source has been configured."""
    url, repo_id, _, _ = _download_config()
    return bool(url or repo_id)


def _validate_file(path: Path) -> None:
    if not path.exists():
        raise ModelDownloadError("Downloaded checkpoint file is missing.")
    size = path.stat().st_size
    if size < _MIN_CHECKPOINT_BYTES:
        raise ModelDownloadError(
            "Downloaded checkpoint is too small to be a model file "
            f"({size} bytes). The URL may point to an HTML page or Git LFS "
            "pointer instead of the .pth asset."
        )


def _write_from_url(url: str, destination: Path, token: str) -> None:
    headers = {
        "User-Agent": "EcoVisionAI/1.0",
        "Accept": "application/octet-stream",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"

    request = Request(url, headers=headers)
    with urlopen(request, timeout=120) as response:  # noqa: S310
        with destination.open("wb") as handle:
            shutil.copyfileobj(response, handle)


def _write_from_hub(
    repo_id: str,
    filename: str,
    token: str,
    destination: Path,
) -> None:
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as error:  # pragma: no cover - dependency is required
        raise ModelDownloadError(
            "huggingface_hub is required for MODEL_REPO_ID downloads. "
            "Install requirements.txt."
        ) from error

    with tempfile.TemporaryDirectory(prefix="ecovision-model-") as cache_dir:
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            token=token or None,
            cache_dir=cache_dir,
        )
        shutil.copyfile(downloaded, destination)


def download_model(
    path: str | Path | None = None,
    *,
    force: bool = False,
    url: str | None = None,
    repo_id: str | None = None,
    filename: str | None = None,
    token: str | None = None,
) -> Path:
    """Download the checkpoint into ``path`` and return its final location.

    Existing files are reused unless ``force=True``. Downloads are written to a
    temporary ``.part`` file and atomically replaced only after validation.
    """
    target = Path(path or MODEL_PATH)
    if target.exists() and target.stat().st_size > 0 and not force:
        return target

    env_url, env_repo_id, env_token, env_filename = _download_config()
    source_url = (url or env_url).strip()
    source_repo_id = (repo_id or env_repo_id).strip()
    source_filename = (filename or env_filename).strip()
    source_token = token if token is not None else env_token

    if not source_url and not source_repo_id:
        raise ModelDownloadError(
            "Model checkpoint is missing and no download source is configured. "
            "Set MODEL_DOWNLOAD_URL or MODEL_REPO_ID in deployment secrets, "
            "or run python -m src.train locally."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".part")
    try:
        if source_url:
            _write_from_url(source_url, temporary, source_token)
        else:
            _write_from_hub(
                source_repo_id,
                source_filename,
                source_token,
                temporary,
            )
        _validate_file(temporary)
        os.replace(temporary, target)
    except ModelDownloadError:
        temporary.unlink(missing_ok=True)
        raise
    except Exception as error:
        temporary.unlink(missing_ok=True)
        raise ModelDownloadError(
            f"Could not download model checkpoint: {error}"
        ) from error

    return target


def maybe_download_model(path: str | Path | None = None) -> bool:
    """Download a missing checkpoint when deployment secrets are present.

    Returns True when a file was downloaded. Returns False without raising when
    the checkpoint already exists or no download source is configured, so
    local development keeps its existing "run python -m src.train" message.
    """
    target = Path(path or MODEL_PATH)
    if target.exists() and target.stat().st_size > 0:
        return False
    if not is_configured():
        return False
    download_model(target)
    return True


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the EcoVision AI checkpoint for deployment."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=MODEL_PATH,
        help=f"Destination file (default: {MODEL_PATH}).",
    )
    parser.add_argument("--url", help="Direct URL to the .pth file.")
    parser.add_argument("--repo-id", help="Hugging Face model repository ID.")
    parser.add_argument("--filename", help="Filename inside the HF repo.")
    parser.add_argument("--token", help="Token for a private source.")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Replace an existing checkpoint.",
    )
    args = parser.parse_args(argv)
    if not args.url and not args.repo_id and not is_configured():
        parser.error(
            "Provide --url, --repo-id, or configure MODEL_DOWNLOAD_URL / "
            "MODEL_REPO_ID."
        )
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        target = download_model(
            args.output,
            force=args.force,
            url=args.url,
            repo_id=args.repo_id,
            filename=args.filename,
            token=args.token,
        )
    except ModelDownloadError as error:
        print(f"Error: {error}")
        return 1

    print(f"Model checkpoint ready: {target} ({target.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
