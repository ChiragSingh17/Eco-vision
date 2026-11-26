"""Stage 4: train ResNet18 with transfer learning and early stopping."""

from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import asdict, dataclass
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from torchvision.models import ResNet18_Weights, resnet18
from tqdm import tqdm

from src.config import (
    CLASS_NAMES,
    CLASS_NAMES_PATH,
    CLASS_TO_INDEX,
    IMAGE_SIZE,
    MODEL_PATH,
    NUM_CLASSES,
    RANDOM_SEED,
    TRAINING_CURVES_PATH,
    TRAINING_HISTORY_PATH,
    ensure_project_directories,
)
from src.dataset import create_dataloaders
from src.metrics import compute_metrics
from src.preprocessing import IMAGENET_MEAN, IMAGENET_STD


@dataclass(frozen=True)
class TrainingConfig:
    batch_size: int = 64
    num_workers: int = 2
    threads: int = 8
    frozen_epochs: int = 2
    fine_tune_epochs: int = 6
    patience: int = 3
    image_size: int = IMAGE_SIZE
    pretrained: bool = True
    frozen_lr: float = 1e-3
    layer4_lr: float = 1e-4
    fc_lr: float = 5e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05


def parse_args() -> TrainingConfig:
    parser = argparse.ArgumentParser(
        description="Train ResNet18 for EcoVision waste classification."
    )
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--frozen-epochs", type=int, default=2)
    parser.add_argument("--fine-tune-epochs", type=int, default=6)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE)
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Train from random weights instead of ImageNet weights.",
    )
    args = parser.parse_args()

    if args.frozen_epochs < 0:
        parser.error("--frozen-epochs cannot be negative.")
    if args.fine_tune_epochs < 1:
        parser.error("--fine-tune-epochs must be at least 1.")
    if args.patience < 1:
        parser.error("--patience must be at least 1.")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")
    if args.num_workers < 0:
        parser.error("--num-workers cannot be negative.")
    if args.threads < 1:
        parser.error("--threads must be at least 1.")

    return TrainingConfig(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        threads=args.threads,
        frozen_epochs=args.frozen_epochs,
        fine_tune_epochs=args.fine_tune_epochs,
        patience=args.patience,
        image_size=args.image_size,
        pretrained=not args.no_pretrained,
    )


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(pretrained: bool = True) -> nn.Module:
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
    return model


def freeze_backbone(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.fc.parameters():
        parameter.requires_grad = True


def unfreeze_layer4(model: nn.Module) -> None:
    for parameter in model.parameters():
        parameter.requires_grad = False
    for parameter in model.layer4.parameters():
        parameter.requires_grad = True
    for parameter in model.fc.parameters():
        parameter.requires_grad = True


def configure_training_mode(model: nn.Module, phase_name: str) -> None:
    model.eval()
    if phase_name == "frozen":
        model.fc.train()
    elif phase_name == "fine_tune":
        model.layer4.train()
        model.fc.train()
    else:
        raise ValueError(f"Unknown training phase: {phase_name}")


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    description: str,
    optimizer: torch.optim.Optimizer | None = None,
    phase_name: str | None = None,
) -> dict[str, Any]:
    training = optimizer is not None
    if training:
        if phase_name is None:
            raise ValueError("phase_name is required during training.")
        configure_training_mode(model, phase_name)
    else:
        model.eval()

    total_loss = 0.0
    all_labels: list[int] = []
    all_predictions: list[int] = []

    progress = tqdm(
        loader,
        desc=description,
        leave=False,
        mininterval=1.0,
    )
    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for images, labels in progress:
            images = images.to(device, non_blocking=False)
            labels = labels.to(device, non_blocking=False)

            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if optimizer is not None:
                loss.backward()
                optimizer.step()

            batch_loss = float(loss.detach())
            total_loss += batch_loss * images.size(0)
            predictions = outputs.argmax(dim=1)

            all_labels.extend(labels.detach().cpu().tolist())
            all_predictions.extend(predictions.detach().cpu().tolist())
            progress.set_postfix(loss=f"{batch_loss:.4f}")

    metrics = compute_metrics(all_labels, all_predictions)
    metrics["loss"] = round(total_loss / len(loader.dataset), 4)
    return metrics


def save_checkpoint(
    model: nn.Module,
    config: TrainingConfig,
    best_val_metrics: dict[str, Any],
    best_epoch: int,
    best_phase: str,
) -> None:
    checkpoint = {
        "architecture": "resnet18",
        "model_state_dict": model.state_dict(),
        "class_names": list(CLASS_NAMES),
        "class_to_index": CLASS_TO_INDEX,
        "image_size": config.image_size,
        "normalization": {
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
        },
        "pretrained": config.pretrained,
        "best_val_macro_f1": best_val_metrics["macro_f1"],
        "best_val_accuracy": best_val_metrics["accuracy"],
        "best_val_metrics": best_val_metrics,
        "best_epoch": best_epoch,
        "best_phase": best_phase,
        "training_config": asdict(config),
    }
    torch.save(checkpoint, MODEL_PATH)


def save_class_names(config: TrainingConfig) -> None:
    payload = {
        "class_names": list(CLASS_NAMES),
        "class_to_index": CLASS_TO_INDEX,
        "image_size": config.image_size,
        "normalization": {
            "mean": list(IMAGENET_MEAN),
            "std": list(IMAGENET_STD),
        },
    }
    CLASS_NAMES_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_training_history(
    config: TrainingConfig,
    history: list[dict[str, Any]],
    best_val_f1: float,
    best_epoch: int,
    best_phase: str,
    class_counts: dict[str, int],
    class_weights: torch.Tensor,
) -> None:
    payload = {
        "stage": 4,
        "model": "resnet18",
        "pretrained": config.pretrained,
        "class_names": list(CLASS_NAMES),
        "class_counts": class_counts,
        "class_weights": {
            class_name: round(float(class_weights[index]), 4)
            for index, class_name in enumerate(CLASS_NAMES)
        },
        "config": asdict(config),
        "best": {
            "epoch": best_epoch,
            "phase": best_phase,
            "val_macro_f1": best_val_f1,
        },
        "history": history,
        "training_policy": (
            "The model is selected by validation macro F1. The test split is "
            "evaluated once after training and is not used for tuning."
        ),
    }
    TRAINING_HISTORY_PATH.write_text(
        json.dumps(payload, indent=2),
        encoding="utf-8",
    )


def plot_training_curves(history: list[dict[str, Any]]) -> None:
    epochs = [entry["epoch"] for entry in history]
    train_loss = [entry["train"]["loss"] for entry in history]
    val_loss = [entry["val"]["loss"] for entry in history]
    train_accuracy = [entry["train"]["accuracy"] for entry in history]
    val_accuracy = [entry["val"]["accuracy"] for entry in history]
    train_f1 = [entry["train"]["macro_f1"] for entry in history]
    val_f1 = [entry["val"]["macro_f1"] for entry in history]

    figure, axes = plt.subplots(1, 3, figsize=(18, 5))

    axes[0].plot(epochs, train_loss, marker="o", label="Train")
    axes[0].plot(epochs, val_loss, marker="o", label="Validation")
    axes[0].set_title("Loss", fontweight="bold")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Cross-entropy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, train_accuracy, marker="o", label="Train")
    axes[1].plot(epochs, val_accuracy, marker="o", label="Validation")
    axes[1].set_title("Accuracy", fontweight="bold")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, train_f1, marker="o", label="Train")
    axes[2].plot(epochs, val_f1, marker="o", label="Validation")
    axes[2].set_title("Macro F1", fontweight="bold")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Macro F1")
    axes[2].set_ylim(0.0, 1.02)
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fine_tune_epochs = [
        entry["epoch"] for entry in history if entry["phase"] == "fine_tune"
    ]
    if fine_tune_epochs:
        boundary = min(fine_tune_epochs)
        for axis in axes:
            axis.axvline(
                boundary - 0.5,
                color="gray",
                linestyle="--",
                linewidth=1,
                alpha=0.7,
            )

    figure.suptitle("ResNet18 training history", fontweight="bold")
    figure.tight_layout()
    figure.savefig(TRAINING_CURVES_PATH, dpi=160, bbox_inches="tight")
    plt.close(figure)


def main() -> None:
    config = parse_args()
    set_seed(RANDOM_SEED)
    torch.set_num_threads(config.threads)
    ensure_project_directories()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Threads: {torch.get_num_threads()}")

    loaders, split_datasets, class_weights, class_counts = create_dataloaders(
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        image_size=config.image_size,
        include_train=True,
    )
    if class_weights is None or class_counts is None:
        raise RuntimeError("Training class weights were not created.")

    print(
        "Split sizes: "
        f"train={len(split_datasets['train'])}, "
        f"val={len(split_datasets['val'])}, "
        f"test={len(split_datasets['test'])}"
    )
    print("Class counts:", class_counts)

    model = build_model(pretrained=config.pretrained).to(device)
    train_criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
        label_smoothing=config.label_smoothing,
    )
    eval_criterion = nn.CrossEntropyLoss()

    history: list[dict[str, Any]] = []
    best_val_f1 = -1.0
    best_epoch = 0
    best_phase = ""
    epochs_without_improvement = 0
    global_epoch = 0
    early_stopped = False

    phase_specs: list[tuple[str, int]] = []
    if config.frozen_epochs > 0:
        phase_specs.append(("frozen", config.frozen_epochs))
    phase_specs.append(("fine_tune", config.fine_tune_epochs))

    for phase_name, phase_epochs in phase_specs:
        if phase_name == "frozen":
            freeze_backbone(model)
            optimizer = AdamW(
                [{"params": model.fc.parameters(), "lr": config.frozen_lr}],
                weight_decay=config.weight_decay,
            )
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=max(1, phase_epochs),
                eta_min=config.frozen_lr * 0.01,
            )
        else:
            unfreeze_layer4(model)
            optimizer = AdamW(
                [
                    {
                        "params": model.layer4.parameters(),
                        "lr": config.layer4_lr,
                    },
                    {
                        "params": model.fc.parameters(),
                        "lr": config.fc_lr,
                    },
                ],
                weight_decay=config.weight_decay,
            )
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=max(1, phase_epochs),
                eta_min=config.layer4_lr * 0.01,
            )
            epochs_without_improvement = 0

        print(f"\nStarting phase: {phase_name} ({phase_epochs} epochs)")

        for phase_epoch in range(1, phase_epochs + 1):
            global_epoch += 1
            start_time = time.perf_counter()

            train_metrics = run_epoch(
                model,
                loaders["train"],
                train_criterion,
                device,
                description=(
                    f"{phase_name} train {phase_epoch}/{phase_epochs}"
                ),
                optimizer=optimizer,
                phase_name=phase_name,
            )
            val_metrics = run_epoch(
                model,
                loaders["val"],
                eval_criterion,
                device,
                description=f"{phase_name} val {phase_epoch}/{phase_epochs}",
            )
            scheduler.step()

            learning_rates = [
                round(float(group["lr"]), 8)
                for group in optimizer.param_groups
            ]
            entry = {
                "epoch": global_epoch,
                "phase": phase_name,
                "phase_epoch": phase_epoch,
                "learning_rates": learning_rates,
                "train": train_metrics,
                "val": val_metrics,
                "elapsed_seconds": round(time.perf_counter() - start_time, 1),
            }
            history.append(entry)

            improved = val_metrics["macro_f1"] > best_val_f1 + 1e-6
            if improved:
                best_val_f1 = val_metrics["macro_f1"]
                best_epoch = global_epoch
                best_phase = phase_name
                epochs_without_improvement = 0
                save_checkpoint(
                    model,
                    config,
                    val_metrics,
                    best_epoch,
                    best_phase,
                )
            else:
                epochs_without_improvement += 1

            save_training_history(
                config,
                history,
                best_val_f1,
                best_epoch,
                best_phase,
                class_counts,
                class_weights,
            )

            print(
                f"Epoch {global_epoch:02d} | {phase_name} | "
                f"train loss={train_metrics['loss']:.4f} "
                f"acc={train_metrics['accuracy']:.4f} "
                f"f1={train_metrics['macro_f1']:.4f} | "
                f"val loss={val_metrics['loss']:.4f} "
                f"acc={val_metrics['accuracy']:.4f} "
                f"f1={val_metrics['macro_f1']:.4f} | "
                f"{entry['elapsed_seconds']:.1f}s"
            )

            if epochs_without_improvement >= config.patience:
                early_stopped = True
                print(
                    f"Early stopping: validation macro F1 did not improve "
                    f"for {config.patience} epoch(s)."
                )
                break

        if early_stopped:
            break

    if best_epoch == 0:
        raise RuntimeError("Training finished without saving a checkpoint.")

    save_class_names(config)
    save_training_history(
        config,
        history,
        best_val_f1,
        best_epoch,
        best_phase,
        class_counts,
        class_weights,
    )
    plot_training_curves(history)

    print("\nTraining complete.")
    print(f"Best epoch: {best_epoch} ({best_phase})")
    print(f"Best validation macro F1: {best_val_f1:.4f}")
    print(f"Model: {MODEL_PATH}")
    print(f"History: {TRAINING_HISTORY_PATH}")
    print(f"Curves: {TRAINING_CURVES_PATH}")
    if early_stopped:
        print("Training stopped early to avoid overfitting.")


if __name__ == "__main__":
    main()
