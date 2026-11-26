"""Shared project configuration.

Keeping paths and constants in one place prevents different scripts from
disagreeing about class order, image size, or where files are stored.
"""

from __future__ import annotations

from pathlib import Path

# The project root is the parent of this "src" directory.
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Main project directories.
DATA_DIR: Path = PROJECT_ROOT / "data"
RAW_DATA_DIR: Path = DATA_DIR / "raw"
PROCESSED_DATA_DIR: Path = DATA_DIR / "processed"
TRAIN_DIR: Path = PROCESSED_DATA_DIR / "train"
VAL_DIR: Path = PROCESSED_DATA_DIR / "val"
TEST_DIR: Path = PROCESSED_DATA_DIR / "test"

MODELS_DIR: Path = PROJECT_ROOT / "models"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
KNOWLEDGE_BASE_DIR: Path = PROJECT_ROOT / "knowledge_base"

# The processed dataset is split into these three generated directories.
SPLIT_DIRS: dict[str, Path] = {
    "train": TRAIN_DIR,
    "val": VAL_DIR,
    "test": TEST_DIR,
}

# Class names must stay in a fixed order so that model output index 0 always
# means "cardboard", index 1 means "glass", and so on.
CLASS_NAMES: tuple[str, ...] = (
    "cardboard",
    "glass",
    "metal",
    "paper",
    "plastic",
    "trash",
)
NUM_CLASSES: int = len(CLASS_NAMES)
CLASS_TO_INDEX: dict[str, int] = {
    class_name: index for index, class_name in enumerate(CLASS_NAMES)
}

# Files produced by later training and evaluation stages.
MODEL_PATH: Path = MODELS_DIR / "waste_classifier.pth"
CLASS_NAMES_PATH: Path = MODELS_DIR / "class_names.json"
EVALUATION_REPORT_PATH: Path = REPORTS_DIR / "evaluation_report.json"
TRAINING_HISTORY_PATH: Path = REPORTS_DIR / "training_history.json"
TRAINING_CURVES_PATH: Path = REPORTS_DIR / "training_curves.png"
CONFUSION_MATRIX_PATH: Path = REPORTS_DIR / "confusion_matrix.png"
CLASSIFICATION_REPORT_PATH: Path = REPORTS_DIR / "classification_report.csv"
MODEL_COMPARISON_PATH: Path = REPORTS_DIR / "model_comparison.json"
MODEL_COMPARISON_PLOT_PATH: Path = REPORTS_DIR / "model_comparison.png"
HISTORY_PATH: Path = DATA_DIR / "classification_history.csv"

# Stage 2 data-quality and split reports.
DATASET_SUMMARY_PATH: Path = REPORTS_DIR / "dataset_summary.json"
SPLIT_MANIFEST_PATH: Path = REPORTS_DIR / "split_manifest.csv"
DATASET_DISTRIBUTION_PATH: Path = REPORTS_DIR / "dataset_distribution.png"
SAMPLE_IMAGES_PATH: Path = REPORTS_DIR / "sample_images.png"

# Stage 3 traditional machine-learning baseline.
BASELINE_MODEL_PATH: Path = MODELS_DIR / "baseline_waste_classifier.joblib"
BASELINE_FEATURE_NAMES_PATH: Path = MODELS_DIR / "baseline_feature_names.json"
BASELINE_FEATURES_PATH: Path = PROCESSED_DATA_DIR / "baseline_features.npz"
BASELINE_EVALUATION_PATH: Path = REPORTS_DIR / "baseline_evaluation.json"
BASELINE_CONFUSION_MATRIX_PATH: Path = (
    REPORTS_DIR / "baseline_confusion_matrix.png"
)
BASELINE_FEATURE_IMPORTANCE_PATH: Path = (
    REPORTS_DIR / "baseline_feature_importance.png"
)
BASELINE_CLASSIFICATION_REPORT_PATH: Path = (
    REPORTS_DIR / "baseline_classification_report.csv"
)

# Image and split settings.
IMAGE_SIZE: int = 224
SUPPORTED_IMAGE_EXTENSIONS: tuple[str, ...] = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
)
SPLIT_RATIOS: dict[str, float] = {
    "train": 0.70,
    "val": 0.15,
    "test": 0.15,
}
RANDOM_SEED: int = 42

# Predictions below this probability are shown with a warning in the UI.
LOW_CONFIDENCE_THRESHOLD: float = 0.60


def ensure_project_directories() -> None:
    """Create directories that scripts and the Streamlit app expect to exist."""
    directories = (
        RAW_DATA_DIR,
        TRAIN_DIR,
        VAL_DIR,
        TEST_DIR,
        MODELS_DIR,
        REPORTS_DIR,
        KNOWLEDGE_BASE_DIR,
    )
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)


if __name__ == "__main__":
    # Running "python -m src.config" is a quick way to create any missing folders.
    ensure_project_directories()
    print(f"Project root: {PROJECT_ROOT}")
    print("Project directories are ready.")
