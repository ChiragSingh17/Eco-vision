"""Stage 4 datasets, augmentation, and DataLoader helpers."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from src.config import (
    CLASS_NAMES,
    IMAGE_SIZE,
    NUM_CLASSES,
    RANDOM_SEED,
    TEST_DIR,
    TRAIN_DIR,
    VAL_DIR,
)
from src.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    get_eval_transform,
)


class DatasetError(RuntimeError):
    """Raised when a split cannot be loaded safely."""


class WasteDataset(Dataset):
    """ImageFolder wrapper that enforces the project's fixed class order."""

    def __init__(self, root: Path, transform: transforms.Compose) -> None:
        if not root.exists():
            raise DatasetError(
                f"Split directory not found: {root}\n"
                "Run: python -m src.prepare_data --overwrite"
            )

        self.root = root
        self.dataset = datasets.ImageFolder(root=root, transform=transform)
        self.classes = self.dataset.classes
        self.class_to_idx = self.dataset.class_to_idx
        self.samples = self.dataset.samples
        self.targets = self.dataset.targets

        expected_classes = list(CLASS_NAMES)
        if self.classes != expected_classes:
            raise DatasetError(
                f"Class order mismatch in {root}.\n"
                f"Expected: {expected_classes}\n"
                f"Found:    {self.classes}"
            )

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        return self.dataset[index]


def get_train_transform(image_size: int = IMAGE_SIZE) -> transforms.Compose:
    """Augmentation for the training split only."""
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(
                image_size,
                scale=(0.75, 1.0),
                ratio=(0.8, 1.25),
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.02,
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def seed_worker(worker_id: int) -> None:
    """Make Python and NumPy augmentation reproducible in each worker."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def compute_class_weights(
    dataset: WasteDataset,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Inverse-frequency weights to reduce the trash-class imbalance."""
    targets = np.asarray(dataset.targets, dtype=np.int64)
    counts = np.bincount(targets, minlength=NUM_CLASSES)
    if np.any(counts == 0):
        raise DatasetError("Every class must have at least one training image.")

    weights = len(targets) / (NUM_CLASSES * counts)
    count_map = {
        class_name: int(counts[index])
        for index, class_name in enumerate(CLASS_NAMES)
    }
    return torch.tensor(weights, dtype=torch.float32), count_map


def create_dataloaders(
    batch_size: int = 64,
    num_workers: int = 2,
    image_size: int = IMAGE_SIZE,
    include_train: bool = True,
) -> tuple[
    dict[str, DataLoader],
    dict[str, WasteDataset],
    torch.Tensor | None,
    dict[str, int] | None,
]:
    """Build reproducible train, validation, and test loaders."""
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1.")
    if num_workers < 0:
        raise ValueError("num_workers cannot be negative.")

    eval_transform = get_eval_transform(image_size)
    loaders: dict[str, DataLoader] = {}
    split_datasets: dict[str, WasteDataset] = {}
    class_weights: torch.Tensor | None = None
    class_counts: dict[str, int] | None = None

    common_loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
        "worker_init_fn": seed_worker,
    }

    if include_train:
        train_dataset = WasteDataset(
            TRAIN_DIR,
            transform=get_train_transform(image_size),
        )
        split_datasets["train"] = train_dataset
        generator = torch.Generator()
        generator.manual_seed(RANDOM_SEED)
        loaders["train"] = DataLoader(
            train_dataset,
            shuffle=True,
            generator=generator,
            **common_loader_kwargs,
        )
        class_weights, class_counts = compute_class_weights(train_dataset)

    val_dataset = WasteDataset(VAL_DIR, transform=eval_transform)
    test_dataset = WasteDataset(TEST_DIR, transform=eval_transform)
    split_datasets["val"] = val_dataset
    split_datasets["test"] = test_dataset
    loaders["val"] = DataLoader(
        val_dataset,
        shuffle=False,
        **common_loader_kwargs,
    )
    loaders["test"] = DataLoader(
        test_dataset,
        shuffle=False,
        **common_loader_kwargs,
    )

    return loaders, split_datasets, class_weights, class_counts
