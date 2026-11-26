"""Verify the EcoVision AI development environment.

This script uses only the Python standard library so it can run before the
project dependencies are installed. It checks the Python version, expected
folders, installed packages, optional CUDA availability, and whether the raw
dataset folders can be found.

Run from the project root:
    python scripts/check_environment.py
"""

from __future__ import annotations

import importlib.util
import os
import platform
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Package distribution name -> import name used by importlib.
REQUIRED_PACKAGES: dict[str, str] = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scikit-learn": "sklearn",
    "torch": "torch",
    "torchvision": "torchvision",
    "opencv-python": "cv2",
    "Pillow": "PIL",
    "matplotlib": "matplotlib",
    "seaborn": "seaborn",
    "plotly": "plotly",
    "streamlit": "streamlit",
    "transformers": "transformers",
    "huggingface-hub": "huggingface_hub",
    "accelerate": "accelerate",
    "safetensors": "safetensors",
    "qwen-vl-utils": "qwen_vl_utils",
    "langchain": "langchain",
    "langchain-community": "langchain_community",
    "langchain-huggingface": "langchain_huggingface",
    "langchain-text-splitters": "langchain_text_splitters",
    "sentence-transformers": "sentence_transformers",
    "faiss-cpu": "faiss",
    "python-dotenv": "dotenv",
    "tqdm": "tqdm",
    "kaggle": "kaggle",
    "pytest": "pytest",
}

OPTIONAL_PACKAGES: dict[str, str] = {
    "tensorflow": "tensorflow",
}

EXPECTED_DIRECTORIES: tuple[str, ...] = (
    "data/raw",
    "data/processed/train",
    "data/processed/val",
    "data/processed/test",
    "models",
    "src",
    "app",
    "app/pages",
    "knowledge_base",
    "notebooks",
    "reports",
    "tests",
)

CLASS_NAMES: tuple[str, ...] = (
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
)

IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
)


def package_exists(import_name: str) -> bool:
    """Return True when Python can see a module without importing all of it."""
    return importlib.util.find_spec(import_name) is not None


def check_python_version() -> bool:
    """EcoVision AI is tested with Python 3.11."""
    version = sys.version_info
    is_supported = version.major == 3 and version.minor == 11
    status = "OK" if is_supported else "ERROR"
    print(
        f"[{status}] Python {platform.python_version()} "
        f"({sys.executable})"
    )
    if not is_supported:
        print("        Use Python 3.11: py -3.11 -m venv .venv")
    return is_supported


def check_directories() -> bool:
    """Confirm that the project skeleton exists."""
    print("\nProject folders")
    all_found = True
    for relative_path in EXPECTED_DIRECTORIES:
        path = PROJECT_ROOT / relative_path
        exists = path.is_dir()
        all_found = all_found and exists
        print(f"[{'OK' if exists else 'MISSING'}] {relative_path}")
    return all_found


def check_packages() -> bool:
    """Report missing dependencies and give the installation command."""
    print("\nRequired Python packages")
    missing: list[str] = []

    for distribution_name, import_name in REQUIRED_PACKAGES.items():
        if package_exists(import_name):
            print(f"[OK] {distribution_name}")
        else:
            print(f"[MISSING] {distribution_name}")
            missing.append(distribution_name)

    if missing:
        print("\nInstall the missing packages with:")
        print("  pip install -r requirements.txt")
        print("For PyTorch on Windows, install the correct CPU or CUDA wheel first:")
        print("  https://pytorch.org/get-started/locally/")
    return not missing


def check_optional_packages() -> None:
    """TensorFlow is optional and used only for a later comparison notebook."""
    print("\nOptional packages")
    for distribution_name, import_name in OPTIONAL_PACKAGES.items():
        state = "installed" if package_exists(import_name) else "not installed"
        print(f"[INFO] {distribution_name}: {state}")
        if state == "not installed":
            print("       Optional file: requirements-optional.txt")


def check_torch_device() -> None:
    """Show whether PyTorch can use a CUDA GPU on this machine."""
    if not package_exists("torch"):
        print("\n[INFO] PyTorch is not installed yet; skipping device check.")
        return

    print("\nPyTorch device")
    try:
        import torch

        print(f"[OK] PyTorch {torch.__version__}")
        cuda_available = torch.cuda.is_available()
        print(f"[INFO] CUDA available: {cuda_available}")
        if cuda_available:
            print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
        else:
            print("[INFO] Training will run on the CPU. That is fine for ResNet18.")
    except Exception as exc:  # A broken installation should be visible, not hidden.
        print(f"[WARNING] Could not inspect PyTorch: {exc}")


def find_class_directories(raw_dir: Path) -> dict[str, Path]:
    """Find one folder for each waste class anywhere below data/raw."""
    class_directories: dict[str, Path] = {}
    for class_name in CLASS_NAMES:
        candidates = sorted(
            path
            for path in raw_dir.rglob("*")
            if path.is_dir() and path.name.lower() == class_name
        )
        if candidates:
            class_directories[class_name] = candidates[0]
    return class_directories


def count_images(directory: Path) -> int:
    """Count supported image files directly inside a class folder."""
    return sum(
        1
        for path in directory.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )


def check_dataset() -> bool:
    """Look for the six class folders after a manual Kaggle download."""
    print("\nRaw dataset")
    raw_dir = PROJECT_ROOT / "data" / "raw"
    if not raw_dir.exists():
        print("[MISSING] data/raw does not exist.")
        return False

    class_directories = find_class_directories(raw_dir)
    if not class_directories:
        print("[MISSING] No class folders found below data/raw.")
        print("          Follow README.md: Dataset download and organization.")
        return False

    total_images = 0
    for class_name in CLASS_NAMES:
        directory = class_directories.get(class_name)
        if directory is None:
            print(f"[MISSING] {class_name}")
            continue

        image_count = count_images(directory)
        total_images += image_count
        print(f"[OK] {class_name:<10} {image_count:>5} images  {directory}")

    all_classes_found = len(class_directories) == len(CLASS_NAMES)
    if all_classes_found:
        print(f"[OK] Found all six classes. Images counted: {total_images}")
        print("[INFO] Full validation and train/val/test splitting happen in Stage 2.")
    else:
        print("[WARNING] The dataset is incomplete. Do not train yet.")
    return all_classes_found


def check_env_file() -> None:
    """Warn if the local secret file has not been created yet."""
    print("\nEnvironment file")
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        print("[OK] .env exists (contents are intentionally not printed).")
    else:
        print("[INFO] .env not found. Create it later with:")
        print("       Copy-Item .env.example .env")
        print("       Qwen and LLM stages will not work without the required token.")


def read_env_value(name: str) -> str | None:
    """Read one value from the process environment or .env without printing it."""
    value = os.environ.get(name)
    if value is not None:
        return value.strip()

    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return None
    try:
        lines = env_path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, raw_value = stripped.split("=", 1)
        if key.strip() == name:
            return raw_value.strip().strip('"').strip("'")
    return None


def check_qwen_config() -> None:
    """Report Stage 6 configuration without exposing the HF token."""
    print("\nQwen Vision configuration")
    model_id = read_env_value("QWEN_VISION_MODEL_ID")
    load_locally = (read_env_value("QWEN_LOAD_LOCALLY") or "").lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    token = read_env_value("HF_TOKEN") or read_env_value(
        "HUGGINGFACEHUB_API_TOKEN"
    )
    print(f"[INFO] Model: {model_id or 'not set (default will be used)'}")
    print(f"[INFO] Local loading: {load_locally}")
    if token:
        print("[OK] Hugging Face token is configured (value hidden).")
    else:
        print("[INFO] Hugging Face token is empty.")
        print("       Stage 6 will use classifier-only fallback until it is set.")


def main() -> int:
    print("=" * 62)
    print("EcoVision AI - environment check")
    print(f"Project root: {PROJECT_ROOT}")
    print("=" * 62)

    python_ok = check_python_version()
    directories_ok = check_directories()
    packages_ok = check_packages()
    check_optional_packages()
    check_torch_device()
    dataset_ok = check_dataset()
    check_env_file()
    check_qwen_config()

    print("\n" + "=" * 62)
    if python_ok and directories_ok and packages_ok:
        print("[SUCCESS] The Python environment is ready for development.")
    else:
        print("[ACTION REQUIRED] Fix the ERROR/MISSING items above.")

    if not dataset_ok:
        print("[NEXT] Download the dataset before training any model.")
    print("=" * 62)

    # Missing dataset is a warning during Stage 1, but a wrong Python version
    # or missing required packages makes later stages fail.
    return 0 if python_ok and directories_ok and packages_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
