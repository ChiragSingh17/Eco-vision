"""Stage 3: train and evaluate the Scikit-learn baseline.

Pipeline:
1. Read the Stage 2 split manifest.
2. Extract explainable colour/texture features from every image.
3. Train a Random Forest on the training split only.
4. Evaluate on validation and test splits.
5. Save the model, feature metadata, metrics, confusion matrices, and feature
   importance chart.

Run from the project root:
    python -m src.train_baseline

Optional:
    python -m src.train_baseline --reuse-features
    python -m src.train_baseline --force-features
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.config import (
    BASELINE_CLASSIFICATION_REPORT_PATH,
    BASELINE_CONFUSION_MATRIX_PATH,
    BASELINE_EVALUATION_PATH,
    BASELINE_FEATURE_IMPORTANCE_PATH,
    BASELINE_FEATURE_NAMES_PATH,
    BASELINE_FEATURES_PATH,
    BASELINE_MODEL_PATH,
    CLASS_NAMES,
    CLASS_TO_INDEX,
    MODEL_COMPARISON_PATH,
    MODELS_DIR,
    NUM_CLASSES,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RANDOM_SEED,
    REPORTS_DIR,
    SPLIT_MANIFEST_PATH,
)
from src.feature_extraction import (
    FEATURE_IMAGE_SIZE,
    FEATURE_VERSION,
    extract_feature_matrix,
    get_feature_names,
)

SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")
REQUIRED_MANIFEST_COLUMNS: tuple[str, ...] = (
    "split",
    "class_name",
    "destination_path",
)


class BaselineError(RuntimeError):
    """Raised when the baseline cannot be trained safely."""


def compute_file_sha256(path: Path) -> str:
    """Fingerprint the manifest so an old feature cache cannot be reused."""
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(manifest_path: Path) -> pd.DataFrame:
    """Load and validate the Stage 2 split manifest."""
    if not manifest_path.exists():
        raise BaselineError(
            f"Split manifest not found: {manifest_path}\n"
            "Run: python -m src.prepare_data --overwrite"
        )

    manifest = pd.read_csv(manifest_path)
    missing_columns = [
        column
        for column in REQUIRED_MANIFEST_COLUMNS
        if column not in manifest.columns
    ]
    if missing_columns:
        raise BaselineError(
            "Manifest is missing columns: " + ", ".join(missing_columns)
        )

    invalid_splits = sorted(set(manifest["split"]) - set(SPLIT_NAMES))
    if invalid_splits:
        raise BaselineError(
            "Manifest contains invalid split names: " + ", ".join(invalid_splits)
        )

    invalid_classes = sorted(set(manifest["class_name"]) - set(CLASS_NAMES))
    if invalid_classes:
        raise BaselineError(
            "Manifest contains invalid classes: " + ", ".join(invalid_classes)
        )

    for split_name in SPLIT_NAMES:
        if manifest[manifest["split"] == split_name].empty:
            raise BaselineError(f"Split '{split_name}' is empty.")

    return manifest


def cache_is_valid(
    cache_path: Path,
    manifest_fingerprint: str,
) -> bool:
    """Check whether the cached features match this exact manifest."""
    if not cache_path.exists():
        return False

    try:
        with np.load(cache_path, allow_pickle=False) as cache:
            return (
                str(cache["feature_version"]) == FEATURE_VERSION
                and str(cache["manifest_fingerprint"]) == manifest_fingerprint
                and cache["X"].ndim == 2
                and cache["X"].shape[1] == len(get_feature_names())
            )
    except Exception:
        return False


def load_feature_cache(
    cache_path: Path,
    manifest_fingerprint: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a validated feature cache."""
    with np.load(cache_path, allow_pickle=False) as cache:
        if str(cache["feature_version"]) != FEATURE_VERSION:
            raise BaselineError("Cached features use a different version.")
        if str(cache["manifest_fingerprint"]) != manifest_fingerprint:
            raise BaselineError("Cached features belong to a different manifest.")
        return (
            cache["X"],
            cache["y"],
            cache["split"],
            cache["paths"],
        )


def extract_all_features(
    manifest: pd.DataFrame,
    manifest_fingerprint: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract features for train, validation, and test images."""
    feature_parts: list[np.ndarray] = []
    label_parts: list[np.ndarray] = []
    split_parts: list[np.ndarray] = []
    path_parts: list[np.ndarray] = []

    for split_name in SPLIT_NAMES:
        subset = manifest[manifest["split"] == split_name].reset_index(drop=True)
        image_paths = [
            PROJECT_ROOT / relative_path
            for relative_path in subset["destination_path"].tolist()
        ]

        features = extract_feature_matrix(
            image_paths,
            description=f"Features {split_name:<5}",
        )
        labels = np.array(
            [CLASS_TO_INDEX[class_name] for class_name in subset["class_name"]],
            dtype=np.int64,
        )
        split_values = np.array(
            [split_name] * len(subset),
            dtype=str,
        )
        path_values = np.array(
            [str(path) for path in image_paths],
            dtype=str,
        )

        feature_parts.append(features)
        label_parts.append(labels)
        split_parts.append(split_values)
        path_parts.append(path_values)

    X = np.vstack(feature_parts).astype(np.float32)
    y = np.concatenate(label_parts)
    split = np.concatenate(split_parts)
    paths = np.concatenate(path_parts)

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        BASELINE_FEATURES_PATH,
        X=X,
        y=y,
        split=split,
        paths=paths,
        feature_names=np.array(get_feature_names(), dtype=str),
        class_names=np.array(CLASS_NAMES, dtype=str),
        manifest_fingerprint=np.array(manifest_fingerprint),
        feature_version=np.array(FEATURE_VERSION),
    )
    return X, y, split, paths


def get_features(
    manifest: pd.DataFrame,
    manifest_fingerprint: str,
    reuse_features: bool,
    force_features: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Use a valid cache or extract features from scratch."""
    if force_features:
        print("Extracting features from scratch (--force-features).")
        return extract_all_features(manifest, manifest_fingerprint)

    if reuse_features and cache_is_valid(
        BASELINE_FEATURES_PATH, manifest_fingerprint
    ):
        print(f"Reusing feature cache: {BASELINE_FEATURES_PATH}")
        return load_feature_cache(
            BASELINE_FEATURES_PATH, manifest_fingerprint
        )

    print("Extracting explainable features from all images...")
    return extract_all_features(manifest, manifest_fingerprint)


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    """Calculate the metrics required for honest model evaluation."""
    labels = list(range(NUM_CLASSES))
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )
    precision_weighted, recall_weighted, f1_weighted, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            average="weighted",
            zero_division=0,
        )
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "balanced_accuracy": round(
            float(balanced_accuracy_score(y_true, y_pred)), 4
        ),
        "macro_precision": round(float(precision_macro), 4),
        "macro_recall": round(float(recall_macro), 4),
        "macro_f1": round(float(f1_macro), 4),
        "weighted_precision": round(float(precision_weighted), 4),
        "weighted_recall": round(float(recall_weighted), 4),
        "weighted_f1": round(float(f1_weighted), 4),
        "support": int(len(y_true)),
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
    }


def create_model() -> RandomForestClassifier:
    """Create a sensible, explainable baseline model.

    Random Forest works well on tabular handcrafted features, handles
    non-linear relationships, and provides feature_importances_.
    """
    return RandomForestClassifier(
        n_estimators=400,
        max_depth=20,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )


def save_confusion_matrix_plot(
    validation_true: np.ndarray,
    validation_pred: np.ndarray,
    test_true: np.ndarray,
    test_pred: np.ndarray,
) -> None:
    """Save validation and test confusion matrices side by side."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    matrices = (
        ("Validation", validation_true, validation_pred),
        ("Test", test_true, test_pred),
    )

    for axis, (title, y_true, y_pred) in zip(axes, matrices):
        display = ConfusionMatrixDisplay.from_predictions(
            y_true,
            y_pred,
            labels=list(range(NUM_CLASSES)),
            display_labels=list(CLASS_NAMES),
            cmap="Greens",
            colorbar=False,
            values_format="d",
            ax=axis,
        )
        axis.set_title(f"{title} confusion matrix", fontweight="bold")
        axis.tick_params(axis="x", rotation=25)
        display.im_.set_clim(0, max(display.confusion_matrix.max(), 1))

    fig.suptitle(
        "EcoVision AI - Baseline Confusion Matrices",
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(BASELINE_CONFUSION_MATRIX_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_feature_importance_plot(
    model: RandomForestClassifier,
    feature_names: list[str],
    top_n: int = 20,
) -> list[dict[str, Any]]:
    """Plot the most useful handcrafted features."""
    importances = model.feature_importances_
    order = np.argsort(importances)[-top_n:][::-1]

    fig, axis = plt.subplots(figsize=(10, 7))
    axis.barh(
        [feature_names[index] for index in order][::-1],
        [importances[index] for index in order][::-1],
        color="#2E7D32",
    )
    axis.set_title(
        "Top handcrafted features used by the baseline",
        fontweight="bold",
    )
    axis.set_xlabel("Random Forest importance")
    fig.tight_layout()
    fig.savefig(
        BASELINE_FEATURE_IMPORTANCE_PATH,
        dpi=150,
        bbox_inches="tight",
    )
    plt.close(fig)

    return [
        {
            "feature": feature_names[index],
            "importance": round(float(importances[index]), 6),
        }
        for index in order
    ]


def save_classification_report_csv(
    validation_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
) -> None:
    """Save per-class precision/recall/F1 for validation and test."""
    rows: list[dict[str, Any]] = []
    for split_name, metrics in (
        ("validation", validation_metrics),
        ("test", test_metrics),
    ):
        report = metrics["classification_report"]
        for class_name in CLASS_NAMES:
            class_metrics = report[class_name]
            rows.append(
                {
                    "split": split_name,
                    "class_name": class_name,
                    "precision": round(class_metrics["precision"], 4),
                    "recall": round(class_metrics["recall"], 4),
                    "f1_score": round(class_metrics["f1-score"], 4),
                    "support": int(class_metrics["support"]),
                }
            )

    pd.DataFrame(rows).to_csv(
        BASELINE_CLASSIFICATION_REPORT_PATH, index=False
    )


def save_model(
    model: RandomForestClassifier,
    feature_names: list[str],
) -> None:
    """Persist the fitted model and the feature-order metadata."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model,
        "feature_names": feature_names,
        "class_names": list(CLASS_NAMES),
        "feature_version": FEATURE_VERSION,
        "feature_image_size": list(FEATURE_IMAGE_SIZE),
    }
    joblib.dump(payload, BASELINE_MODEL_PATH, compress=3)

    with BASELINE_FEATURE_NAMES_PATH.open("w", encoding="utf-8") as file_handle:
        json.dump(
            {
                "feature_version": FEATURE_VERSION,
                "feature_image_size": list(FEATURE_IMAGE_SIZE),
                "class_names": list(CLASS_NAMES),
                "feature_names": feature_names,
            },
            file_handle,
            indent=2,
        )


def load_resnet18_comparison() -> dict[str, Any]:
    """Read the Stage 4 comparison when it exists, otherwise mark it pending."""
    if not MODEL_COMPARISON_PATH.exists():
        return {
            "status": "pending",
            "reason": (
                "The PyTorch ResNet18 model has not been trained yet. "
                "Actual comparison metrics will be written in Stage 4."
            ),
        }

    try:
        comparison = json.loads(
            MODEL_COMPARISON_PATH.read_text(encoding="utf-8")
        )
        resnet_metrics = comparison["models"]["resnet18"]["metrics"]
        deltas = comparison["delta_resnet18_minus_baseline"]
        return {
            "status": "complete",
            "report": str(MODEL_COMPARISON_PATH.relative_to(PROJECT_ROOT)),
            "resnet18_test_accuracy": resnet_metrics["accuracy"],
            "resnet18_test_macro_f1": resnet_metrics["macro_f1"],
            "delta_accuracy": deltas["accuracy"],
            "delta_macro_f1": deltas["macro_f1"],
        }
    except (KeyError, TypeError, ValueError) as error:
        return {
            "status": "pending",
            "reason": f"ResNet18 comparison could not be read: {error}",
        }


def save_evaluation_report(
    model: RandomForestClassifier,
    metrics_by_split: dict[str, dict[str, Any]],
    feature_importances: list[dict[str, Any]],
    feature_names: list[str],
    manifest: pd.DataFrame,
) -> None:
    """Write the complete Stage 3 evaluation report."""
    payload: dict[str, Any] = {
        "stage": 3,
        "model": "RandomForestClassifier",
        "model_hyperparameters": model.get_params(),
        "feature_version": FEATURE_VERSION,
        "feature_count": len(feature_names),
        "feature_image_size": list(FEATURE_IMAGE_SIZE),
        "class_names": list(CLASS_NAMES),
        "seed": RANDOM_SEED,
        "split_sizes": {
            split_name: int((manifest["split"] == split_name).sum())
            for split_name in SPLIT_NAMES
        },
        "training_policy": (
            "Trained on the training split only. Validation was used for "
            "sanity checks. Test metrics are reported once and were not used "
            "for hyperparameter tuning."
        ),
        "metrics": metrics_by_split,
        "top_feature_importances": feature_importances,
        "comparison_with_resnet18": load_resnet18_comparison(),
        "limitations": [
            "Handcrafted features do not learn spatial object parts.",
            "Colour histograms are sensitive to lighting and background.",
            "Texture statistics cannot reliably separate similar materials.",
            "The baseline is expected to underperform transfer learning.",
            "TrashNet has clean single-object images, so real-world images "
            "may be harder.",
        ],
        "reports": {
            "evaluation_json": str(BASELINE_EVALUATION_PATH),
            "confusion_matrix_png": str(BASELINE_CONFUSION_MATRIX_PATH),
            "feature_importance_png": str(BASELINE_FEATURE_IMPORTANCE_PATH),
            "classification_report_csv": str(
                BASELINE_CLASSIFICATION_REPORT_PATH
            ),
        },
    }

    with BASELINE_EVALUATION_PATH.open("w", encoding="utf-8") as file_handle:
        json.dump(payload, file_handle, indent=2)


def print_metrics(
    split_name: str,
    metrics: dict[str, Any],
) -> None:
    """Print the main metrics in a compact, readable form."""
    print(
        f"{split_name:<10} "
        f"accuracy={metrics['accuracy']:.4f} "
        f"macro_f1={metrics['macro_f1']:.4f} "
        f"weighted_f1={metrics['weighted_f1']:.4f} "
        f"balanced_accuracy={metrics['balanced_accuracy']:.4f}"
    )


def parse_args() -> argparse.Namespace:
    """Read command-line options."""
    parser = argparse.ArgumentParser(
        description="Train and evaluate the Scikit-learn EcoVision baseline."
    )
    parser.add_argument(
        "--reuse-features",
        action="store_true",
        help="Reuse cached features if they match the current split manifest.",
    )
    parser.add_argument(
        "--force-features",
        action="store_true",
        help="Ignore the cache and extract every feature again.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the Stage 3 baseline pipeline."""
    args = parse_args()
    if args.reuse_features and args.force_features:
        print("[ERROR] Use either --reuse-features or --force-features, not both.")
        return 1

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 66)
    print("EcoVision AI - Stage 3 Scikit-learn baseline")
    print("=" * 66)

    try:
        manifest = load_manifest(SPLIT_MANIFEST_PATH)
        manifest_fingerprint = compute_file_sha256(SPLIT_MANIFEST_PATH)
        print(f"Manifest: {SPLIT_MANIFEST_PATH}")
        print(
            "Split sizes: "
            + ", ".join(
                f"{split_name}={int((manifest['split'] == split_name).sum())}"
                for split_name in SPLIT_NAMES
            )
        )

        X, y, split, _ = get_features(
            manifest=manifest,
            manifest_fingerprint=manifest_fingerprint,
            reuse_features=args.reuse_features,
            force_features=args.force_features,
        )
    except BaselineError as exc:
        print(f"\n[ERROR] {exc}")
        return 1

    feature_names = get_feature_names()
    print(f"Feature matrix: {X.shape[0]} images x {X.shape[1]} features")
    print(f"Feature version: {FEATURE_VERSION}")

    train_mask = split == "train"
    val_mask = split == "val"
    test_mask = split == "test"

    model = create_model()
    print("\nTraining Random Forest...")
    model.fit(X[train_mask], y[train_mask])

    train_predictions = model.predict(X[train_mask])
    validation_predictions = model.predict(X[val_mask])
    test_predictions = model.predict(X[test_mask])

    metrics_by_split = {
        "train": compute_metrics(y[train_mask], train_predictions),
        "validation": compute_metrics(y[val_mask], validation_predictions),
        "test": compute_metrics(y[test_mask], test_predictions),
    }

    print("\nMeasured metrics")
    for split_name in ("train", "validation", "test"):
        print_metrics(split_name, metrics_by_split[split_name])

    print("\nTest classification report")
    print(
        classification_report(
            y[test_mask],
            test_predictions,
            labels=list(range(NUM_CLASSES)),
            target_names=list(CLASS_NAMES),
            zero_division=0,
        )
    )

    feature_importances = save_feature_importance_plot(
        model, feature_names
    )
    save_confusion_matrix_plot(
        y[val_mask],
        validation_predictions,
        y[test_mask],
        test_predictions,
    )
    save_classification_report_csv(
        metrics_by_split["validation"],
        metrics_by_split["test"],
    )
    save_model(model, feature_names)
    save_evaluation_report(
        model=model,
        metrics_by_split=metrics_by_split,
        feature_importances=feature_importances,
        feature_names=feature_names,
        manifest=manifest,
    )

    print("\nFiles written:")
    print(f"  {BASELINE_MODEL_PATH}")
    print(f"  {BASELINE_FEATURE_NAMES_PATH}")
    print(f"  {BASELINE_FEATURES_PATH}")
    print(f"  {BASELINE_EVALUATION_PATH}")
    print(f"  {BASELINE_CONFUSION_MATRIX_PATH}")
    print(f"  {BASELINE_FEATURE_IMPORTANCE_PATH}")
    print(f"  {BASELINE_CLASSIFICATION_REPORT_PATH}")
    print("\n[SUCCESS] Stage 3 baseline is trained and evaluated.")
    print(
        "The ResNet18 comparison is stored in "
        "reports/model_comparison.json when Stage 4 has completed."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
