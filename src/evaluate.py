"""Stage 4: evaluate ResNet18 and compare it with the Stage 3 baseline."""

from __future__ import annotations

import argparse
import json
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
)
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import (
    BASELINE_EVALUATION_PATH,
    CLASSIFICATION_REPORT_PATH,
    CLASS_NAMES,
    CONFUSION_MATRIX_PATH,
    EVALUATION_REPORT_PATH,
    IMAGE_SIZE,
    MODEL_COMPARISON_PATH,
    MODEL_COMPARISON_PLOT_PATH,
    MODEL_PATH,
    NUM_CLASSES,
    ensure_project_directories,
)
from src.dataset import create_dataloaders
from src.metrics import compute_metrics
from src.train import build_model, set_seed


class EvaluationError(RuntimeError):
    """Raised when evaluation cannot proceed safely."""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the trained ResNet18 waste classifier."
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=8)
    return parser.parse_args()


def load_checkpoint() -> dict[str, Any]:
    if not MODEL_PATH.exists():
        raise EvaluationError(
            f"Model checkpoint not found: {MODEL_PATH}\n"
            "Run: python -m src.train"
        )

    checkpoint = torch.load(
        MODEL_PATH,
        map_location="cpu",
        weights_only=False,
    )
    if "model_state_dict" not in checkpoint:
        raise EvaluationError("Checkpoint is missing model_state_dict.")

    checkpoint_classes = list(checkpoint.get("class_names", []))
    if checkpoint_classes != list(CLASS_NAMES):
        raise EvaluationError(
            "Checkpoint class order does not match src.config.CLASS_NAMES."
        )

    return checkpoint


def evaluate_split(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    description: str,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    criterion = nn.CrossEntropyLoss()
    total_loss = 0.0
    all_labels: list[int] = []
    all_predictions: list[int] = []

    model.eval()
    progress = tqdm(
        loader,
        desc=description,
        leave=False,
        mininterval=1.0,
    )
    with torch.no_grad():
        for images, labels in progress:
            images = images.to(device, non_blocking=False)
            labels = labels.to(device, non_blocking=False)

            outputs = model(images)
            loss = criterion(outputs, labels)
            predictions = outputs.argmax(dim=1)

            total_loss += float(loss) * images.size(0)
            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predictions.cpu().tolist())
            progress.set_postfix(loss=f"{float(loss):.4f}")

    metrics = compute_metrics(all_labels, all_predictions)
    metrics["loss"] = round(total_loss / len(loader.dataset), 4)
    return metrics, np.asarray(all_labels), np.asarray(all_predictions)


def build_report(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    return classification_report(
        y_true,
        y_pred,
        labels=list(range(NUM_CLASSES)),
        target_names=list(CLASS_NAMES),
        output_dict=True,
        zero_division=0,
    )


def save_confusion_matrix_plot(
    validation_true: np.ndarray,
    validation_pred: np.ndarray,
    test_true: np.ndarray,
    test_pred: np.ndarray,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(14, 6))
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
            cmap="Blues",
            colorbar=False,
            values_format="d",
            ax=axis,
        )
        axis.set_title(f"{title} confusion matrix", fontweight="bold")
        axis.tick_params(axis="x", rotation=25)
        for text in display.text_.ravel():
            text.set_fontsize(9)

    figure.tight_layout()
    figure.savefig(CONFUSION_MATRIX_PATH, dpi=160, bbox_inches="tight")
    plt.close(figure)


def save_classification_report_csv(
    validation_report: dict[str, Any],
    test_report: dict[str, Any],
) -> None:
    rows: list[dict[str, Any]] = []
    for split_name, report in (
        ("validation", validation_report),
        ("test", test_report),
    ):
        for class_name in CLASS_NAMES:
            class_metrics = report[class_name]
            rows.append(
                {
                    "split": split_name,
                    "class_name": class_name,
                    "precision": round(float(class_metrics["precision"]), 4),
                    "recall": round(float(class_metrics["recall"]), 4),
                    "f1": round(float(class_metrics["f1-score"]), 4),
                    "support": int(class_metrics["support"]),
                }
            )
        for average_name in ("macro avg", "weighted avg"):
            average_metrics = report[average_name]
            rows.append(
                {
                    "split": split_name,
                    "class_name": average_name,
                    "precision": round(
                        float(average_metrics["precision"]), 4
                    ),
                    "recall": round(float(average_metrics["recall"]), 4),
                    "f1": round(float(average_metrics["f1-score"]), 4),
                    "support": int(average_metrics["support"]),
                }
            )
        rows.append(
            {
                "split": split_name,
                "class_name": "accuracy",
                "precision": None,
                "recall": None,
                "f1": round(float(report["accuracy"]), 4),
                "support": int(report["macro avg"]["support"]),
            }
        )

    pd.DataFrame(rows).to_csv(CLASSIFICATION_REPORT_PATH, index=False)


def build_model_comparison(
    test_metrics: dict[str, Any],
) -> dict[str, Any]:
    if not BASELINE_EVALUATION_PATH.exists():
        raise EvaluationError(
            f"Baseline report not found: {BASELINE_EVALUATION_PATH}\n"
            "Run: python -m src.train_baseline"
        )

    baseline = json.loads(
        BASELINE_EVALUATION_PATH.read_text(encoding="utf-8")
    )
    baseline_test = baseline["metrics"]["test"]
    metric_names = (
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "balanced_accuracy",
    )
    baseline_values = {
        metric_name: round(float(baseline_test[metric_name]), 4)
        for metric_name in metric_names
    }
    resnet_values = {
        metric_name: round(float(test_metrics[metric_name]), 4)
        for metric_name in metric_names
    }
    deltas = {
        metric_name: round(
            resnet_values[metric_name] - baseline_values[metric_name],
            4,
        )
        for metric_name in metric_names
    }

    winner_by_macro_f1 = (
        "resnet18"
        if resnet_values["macro_f1"] > baseline_values["macro_f1"]
        else "scikit_learn_baseline"
    )

    return {
        "stage": 4,
        "test_split_size": int(test_metrics["support"]),
        "same_test_split": True,
        "models": {
            "scikit_learn_baseline": {
                "model": baseline.get("model", "RandomForestClassifier"),
                "metrics": baseline_values,
            },
            "resnet18": {
                "model": "resnet18",
                "metrics": resnet_values,
            },
        },
        "delta_resnet18_minus_baseline": deltas,
        "winner_by_macro_f1": winner_by_macro_f1,
        "note": (
            "Both models were evaluated on the same held-out test split. "
            "The baseline is a handcrafted-feature Random Forest; ResNet18 "
            "uses transfer learning from ImageNet weights."
        ),
    }


def plot_model_comparison(comparison: dict[str, Any]) -> None:
    metric_names = (
        "accuracy",
        "macro_f1",
        "weighted_f1",
        "balanced_accuracy",
    )
    labels = ("Accuracy", "Macro F1", "Weighted F1", "Balanced accuracy")
    baseline_values = [
        comparison["models"]["scikit_learn_baseline"]["metrics"][name]
        for name in metric_names
    ]
    resnet_values = [
        comparison["models"]["resnet18"]["metrics"][name]
        for name in metric_names
    ]

    x_positions = np.arange(len(metric_names))
    width = 0.36
    figure, axis = plt.subplots(figsize=(10, 6))
    baseline_bars = axis.bar(
        x_positions - width / 2,
        baseline_values,
        width,
        label="Scikit-learn baseline",
        color="#4C78A8",
    )
    resnet_bars = axis.bar(
        x_positions + width / 2,
        resnet_values,
        width,
        label="ResNet18",
        color="#F58518",
    )

    for bars in (baseline_bars, resnet_bars):
        for bar in bars:
            height = bar.get_height()
            axis.annotate(
                f"{height:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    axis.set_title("Held-out test performance comparison", fontweight="bold")
    axis.set_xticks(x_positions)
    axis.set_xticklabels(labels)
    axis.set_ylim(0.0, 1.08)
    axis.set_ylabel("Score")
    axis.grid(axis="y", alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(MODEL_COMPARISON_PLOT_PATH, dpi=160, bbox_inches="tight")
    plt.close(figure)


def to_json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_json_safe(item) for item in value]
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    return value


def main() -> None:
    args = parse_args()
    set_seed()
    torch.set_num_threads(args.threads)
    ensure_project_directories()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint()
    image_size = int(checkpoint.get("image_size", IMAGE_SIZE))

    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    loaders, split_datasets, _, _ = create_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        image_size=image_size,
        include_train=False,
    )

    validation_metrics, validation_true, validation_pred = evaluate_split(
        model,
        loaders["val"],
        device,
        description="Evaluate validation",
    )
    test_metrics, test_true, test_pred = evaluate_split(
        model,
        loaders["test"],
        device,
        description="Evaluate test",
    )

    validation_report = build_report(validation_true, validation_pred)
    test_report = build_report(test_true, test_pred)
    validation_matrix = confusion_matrix(
        validation_true,
        validation_pred,
        labels=list(range(NUM_CLASSES)),
    )
    test_matrix = confusion_matrix(
        test_true,
        test_pred,
        labels=list(range(NUM_CLASSES)),
    )

    comparison = build_model_comparison(test_metrics)

    save_confusion_matrix_plot(
        validation_true,
        validation_pred,
        test_true,
        test_pred,
    )
    save_classification_report_csv(validation_report, test_report)
    plot_model_comparison(comparison)

    payload = {
        "stage": 4,
        "model": "resnet18",
        "checkpoint": str(MODEL_PATH),
        "class_names": list(CLASS_NAMES),
        "image_size": image_size,
        "normalization": checkpoint.get("normalization"),
        "split_sizes": {
            "validation": len(split_datasets["val"]),
            "test": len(split_datasets["test"]),
        },
        "metrics": {
            "validation": validation_metrics,
            "test": test_metrics,
        },
        "classification_report": {
            "validation": validation_report,
            "test": test_report,
        },
        "confusion_matrix": {
            "validation": validation_matrix.tolist(),
            "test": test_matrix.tolist(),
        },
        "checkpoint_info": {
            "best_epoch": checkpoint.get("best_epoch"),
            "best_phase": checkpoint.get("best_phase"),
            "best_val_macro_f1": checkpoint.get("best_val_macro_f1"),
            "pretrained": checkpoint.get("pretrained"),
        },
        "comparison_with_baseline": comparison,
        "test_policy": (
            "The test split was evaluated once after model selection. "
            "It was not used for hyperparameter tuning."
        ),
    }

    EVALUATION_REPORT_PATH.write_text(
        json.dumps(to_json_safe(payload), indent=2),
        encoding="utf-8",
    )
    MODEL_COMPARISON_PATH.write_text(
        json.dumps(to_json_safe(comparison), indent=2),
        encoding="utf-8",
    )

    print("\nEvaluation complete.")
    print(
        "Validation: "
        f"accuracy={validation_metrics['accuracy']:.4f}, "
        f"macro_f1={validation_metrics['macro_f1']:.4f}"
    )
    print(
        "Test: "
        f"accuracy={test_metrics['accuracy']:.4f}, "
        f"macro_f1={test_metrics['macro_f1']:.4f}"
    )
    print(
        "Baseline test: "
        f"accuracy={comparison['models']['scikit_learn_baseline']['metrics']['accuracy']:.4f}, "
        f"macro_f1={comparison['models']['scikit_learn_baseline']['metrics']['macro_f1']:.4f}"
    )
    print(
        "Delta ResNet18 - baseline: "
        f"accuracy={comparison['delta_resnet18_minus_baseline']['accuracy']:+.4f}, "
        f"macro_f1={comparison['delta_resnet18_minus_baseline']['macro_f1']:+.4f}"
    )
    print(f"Report: {EVALUATION_REPORT_PATH}")
    print(f"Comparison: {MODEL_COMPARISON_PATH}")
    print(f"Confusion matrix: {CONFUSION_MATRIX_PATH}")
    print(f"Classification report: {CLASSIFICATION_REPORT_PATH}")


if __name__ == "__main__":
    main()
