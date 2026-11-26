"""Stage 2: validate the raw dataset and create reproducible data splits.

What this script does:
1. Finds the six class folders below data/raw.
2. Opens every image and checks that it can be decoded.
3. Computes a SHA-256 hash for exact duplicate detection.
4. Excludes duplicate images that have conflicting class labels.
5. Creates stratified 70/15/15 train/validation/test splits.
6. Keeps duplicate images in the same split to prevent data leakage.
7. Copies the selected files into data/processed/.
8. Saves a JSON summary, a CSV split manifest, and EDA plots.

Run from the project root:
    python -m src.prepare_data --overwrite

The raw dataset is never modified.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

# Use a non-interactive backend so the script can save plots without a window.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from PIL import Image
from tqdm import tqdm

from src.config import (
    CLASS_NAMES,
    DATASET_DISTRIBUTION_PATH,
    DATASET_SUMMARY_PATH,
    NUM_CLASSES,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    RANDOM_SEED,
    REPORTS_DIR,
    SAMPLE_IMAGES_PATH,
    SPLIT_DIRS,
    SPLIT_MANIFEST_PATH,
    SPLIT_RATIOS,
    SUPPORTED_IMAGE_EXTENSIONS,
    ensure_project_directories,
)

SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")


@dataclass(frozen=True)
class ImageRecord:
    """Validated metadata for one image."""

    source_path: Path
    class_name: str
    sha256: str
    width: int
    height: int
    mode: str


class DatasetPreparationError(RuntimeError):
    """Raised when the dataset cannot be split safely."""


def relative_path(path: Path, base: Path) -> str:
    """Return a readable relative path, using forward slashes in reports."""
    try:
        return path.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def compute_sha256(path: Path) -> str:
    """Hash a file in chunks so large images do not need to fit in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        for chunk in iter(lambda: file_handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def inspect_image(path: Path, class_name: str) -> ImageRecord:
    """Validate one image and return its metadata.

    PIL's verify() catches many broken files, but it leaves the image object
    unusable. Reopening and calling load() ensures the pixel data is decodable.
    """
    try:
        with Image.open(path) as image:
            image.verify()

        with Image.open(path) as image:
            image.load()
            width, height = image.size
            mode = image.mode

        if width <= 0 or height <= 0:
            raise ValueError("Image has an invalid width or height.")

        return ImageRecord(
            source_path=path.resolve(),
            class_name=class_name,
            sha256=compute_sha256(path),
            width=width,
            height=height,
            mode=mode,
        )
    except Exception as exc:
        raise ValueError(f"{type(exc).__name__}: {exc}") from exc


def find_raw_class_dirs(raw_dir: Path) -> dict[str, Path]:
    """Find the folder for each waste class anywhere below data/raw.

    The Kaggle archive may contain nested folders, so a recursive search is
    more reliable than hardcoding one path. If duplicate folder names exist,
    the folder with the most images is selected.
    """
    if not raw_dir.exists():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_dir}")

    class_dirs: dict[str, Path] = {}
    for class_name in CLASS_NAMES:
        candidates = [
            path
            for path in raw_dir.rglob("*")
            if path.is_dir() and path.name.casefold() == class_name
        ]
        if not candidates:
            continue

        def image_count(path: Path) -> int:
            return sum(
                1
                for file_path in path.iterdir()
                if file_path.is_file()
                and file_path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
            )

        class_dirs[class_name] = max(candidates, key=image_count)

    missing_classes = [name for name in CLASS_NAMES if name not in class_dirs]
    if missing_classes:
        raise FileNotFoundError(
            "Missing class folders: " + ", ".join(missing_classes)
        )
    return class_dirs


def scan_dataset(
    raw_dir: Path,
    class_dirs: dict[str, Path],
) -> tuple[list[ImageRecord], list[dict[str, str]], Counter[str]]:
    """Validate every supported image and collect corrupted-file details."""
    records: list[ImageRecord] = []
    corrupted_images: list[dict[str, str]] = []
    raw_counts: Counter[str] = Counter()

    for class_name in CLASS_NAMES:
        class_dir = class_dirs[class_name]
        image_files = sorted(
            file_path
            for file_path in class_dir.iterdir()
            if file_path.is_file()
            and file_path.suffix.lower() in SUPPORTED_IMAGE_EXTENSIONS
        )
        raw_counts[class_name] = len(image_files)

        for image_path in tqdm(
            image_files,
            desc=f"Validating {class_name:<9}",
            unit="img",
            leave=False,
        ):
            try:
                records.append(inspect_image(image_path, class_name))
            except ValueError as exc:
                corrupted_images.append(
                    {
                        "path": relative_path(image_path, raw_dir),
                        "class_name": class_name,
                        "error": str(exc),
                    }
                )

    return records, corrupted_images, raw_counts


def group_records_by_hash(
    records: list[ImageRecord],
) -> dict[str, list[ImageRecord]]:
    """Group records that point to byte-for-byte identical images."""
    groups: dict[str, list[ImageRecord]] = defaultdict(list)
    for record in records:
        groups[record.sha256].append(record)
    return dict(groups)


def analyze_duplicates(
    records: list[ImageRecord],
    raw_dir: Path,
) -> tuple[list[dict[str, Any]], set[str]]:
    """Report duplicate groups and identify label conflicts.

    If the same image appears in two different class folders, its label is
    ambiguous. Excluding all copies prevents both label noise and leakage.
    """
    duplicate_groups: list[dict[str, Any]] = []
    conflicting_hashes: set[str] = set()

    for digest, group in sorted(group_records_by_hash(records).items()):
        if len(group) <= 1:
            continue

        classes = sorted({record.class_name for record in group})
        is_conflict = len(classes) > 1
        if is_conflict:
            conflicting_hashes.add(digest)

        duplicate_groups.append(
            {
                "sha256": digest,
                "files": sorted(
                    relative_path(record.source_path, raw_dir) for record in group
                ),
                "classes": classes,
                "conflict": is_conflict,
                "action": "excluded" if is_conflict else "kept in one split",
            }
        )

    return duplicate_groups, conflicting_hashes


def target_split_counts(
    class_size: int,
    ratios: dict[str, float],
) -> dict[str, int]:
    """Calculate split counts while guaranteeing at least one image per split."""
    if class_size < 3:
        raise DatasetPreparationError(
            "Each class needs at least three usable images for train/val/test."
        )

    train_count = int(round(class_size * ratios["train"]))
    val_count = int(round(class_size * ratios["val"]))
    test_count = class_size - train_count - val_count

    # The dataset is large enough that these adjustments are rarely needed,
    # but they keep the function safe for small future datasets.
    if val_count < 1:
        train_count -= 1
        val_count += 1
    if test_count < 1:
        train_count -= 1
        test_count += 1
    if train_count < 1:
        train_count = 1
        test_count = class_size - train_count - val_count

    return {
        "train": train_count,
        "val": val_count,
        "test": test_count,
    }


def build_splits(
    records: list[ImageRecord],
    seed: int,
    ratios: dict[str, float],
) -> dict[str, list[ImageRecord]]:
    """Create stratified splits while keeping duplicate groups together."""
    rng = random.Random(seed)
    splits: dict[str, list[ImageRecord]] = {name: [] for name in SPLIT_NAMES}
    split_order = {"train": 0, "val": 1, "test": 2}

    for class_name in CLASS_NAMES:
        class_records = [
            record for record in records if record.class_name == class_name
        ]
        if len(class_records) < 3:
            raise DatasetPreparationError(
                f"Not enough usable images for class '{class_name}'."
            )

        groups: dict[str, list[ImageRecord]] = defaultdict(list)
        for record in class_records:
            groups[record.sha256].append(record)

        group_keys = list(groups.keys())
        rng.shuffle(group_keys)

        targets = target_split_counts(len(class_records), ratios)
        assigned_counts = {name: 0 for name in SPLIT_NAMES}

        for digest in group_keys:
            group = groups[digest]

            # Give the group to the split that is furthest below its target.
            # This keeps duplicate groups intact and produces a stratified split.
            split_name = max(
                SPLIT_NAMES,
                key=lambda name: (
                    targets[name] - assigned_counts[name],
                    -split_order[name],
                ),
            )
            splits[split_name].extend(group)
            assigned_counts[split_name] += len(group)

        for split_name in SPLIT_NAMES:
            if not any(
                record.class_name == class_name
                for record in splits[split_name]
            ):
                raise DatasetPreparationError(
                    f"Split '{split_name}' has no '{class_name}' images. "
                    "The class may be too small or contain duplicate groups."
                )

    return splits


def verify_splits(
    splits: dict[str, list[ImageRecord]],
) -> dict[str, Any]:
    """Check uniqueness, class coverage, and duplicate leakage."""
    all_records = [
        record for split_name in SPLIT_NAMES for record in splits[split_name]
    ]
    source_paths = [record.source_path for record in all_records]

    if len(source_paths) != len(set(source_paths)):
        raise DatasetPreparationError("An image appears in more than one split.")

    hash_splits: dict[str, set[str]] = defaultdict(set)
    for split_name in SPLIT_NAMES:
        for record in splits[split_name]:
            hash_splits[record.sha256].add(split_name)

    leaking_hashes = {
        digest: sorted(names)
        for digest, names in hash_splits.items()
        if len(names) > 1
    }
    if leaking_hashes:
        raise DatasetPreparationError(
            f"Duplicate leakage detected in {len(leaking_hashes)} image groups."
        )

    split_counts: dict[str, dict[str, int]] = {}
    for split_name in SPLIT_NAMES:
        counts = Counter(record.class_name for record in splits[split_name])
        missing_classes = [
            class_name for class_name in CLASS_NAMES if counts[class_name] == 0
        ]
        if missing_classes:
            raise DatasetPreparationError(
                f"Split '{split_name}' is missing: {', '.join(missing_classes)}"
            )
        split_counts[split_name] = {
            class_name: counts[class_name] for class_name in CLASS_NAMES
        }

    return {
        "total_images": len(all_records),
        "split_totals": {
            split_name: len(splits[split_name]) for split_name in SPLIT_NAMES
        },
        "split_counts": split_counts,
    }


def clear_generated_split_files(split_dir: Path) -> None:
    """Remove old generated files but keep the .gitkeep placeholder."""
    split_dir.mkdir(parents=True, exist_ok=True)
    for child in split_dir.iterdir():
        if child.name == ".gitkeep":
            continue
        if child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()


def prepare_destination_dirs(overwrite: bool) -> None:
    """Check output folders and remove old generated splits when allowed."""
    for split_name, split_dir in SPLIT_DIRS.items():
        split_dir.mkdir(parents=True, exist_ok=True)
        existing_entries = [
            child for child in split_dir.iterdir() if child.name != ".gitkeep"
        ]
        if existing_entries and not overwrite:
            raise FileExistsError(
                f"{split_name} output folder is not empty: {split_dir}\n"
                "Re-run with --overwrite to rebuild the splits."
            )
        if overwrite:
            clear_generated_split_files(split_dir)

        for class_name in CLASS_NAMES:
            (split_dir / class_name).mkdir(parents=True, exist_ok=True)


def copy_splits(
    splits: dict[str, list[ImageRecord]],
    raw_dir: Path,
) -> list[dict[str, Any]]:
    """Copy selected images into the processed folders and build a manifest."""
    manifest_rows: list[dict[str, Any]] = []

    for split_name in SPLIT_NAMES:
        for record in tqdm(
            splits[split_name],
            desc=f"Copying {split_name:<5}",
            unit="img",
            leave=False,
        ):
            destination_dir = SPLIT_DIRS[split_name] / record.class_name
            destination_path = destination_dir / record.source_path.name
            if destination_path.exists():
                destination_path = (
                    destination_dir
                    / f"{record.sha256[:8]}_{record.source_path.name}"
                )

            shutil.copy2(record.source_path, destination_path)
            manifest_rows.append(
                {
                    "split": split_name,
                    "class_name": record.class_name,
                    "source_path": relative_path(record.source_path, raw_dir),
                    "destination_path": relative_path(
                        destination_path, PROJECT_ROOT
                    ),
                    "sha256": record.sha256,
                    "width": record.width,
                    "height": record.height,
                    "mode": record.mode,
                }
            )

    return manifest_rows


def save_dataset_distribution_plot(
    raw_counts: Counter[str],
    split_counts: dict[str, dict[str, int]],
) -> None:
    """Create a professional class-distribution and split chart."""
    classes = list(CLASS_NAMES)
    raw_values = [raw_counts.get(name, 0) for name in classes]
    train_values = [split_counts["train"].get(name, 0) for name in classes]
    val_values = [split_counts["val"].get(name, 0) for name in classes]
    test_values = [split_counts["test"].get(name, 0) for name in classes]

    fig, (axis_raw, axis_split) = plt.subplots(
        1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 1.35]}
    )

    axis_raw.barh(classes, raw_values, color="#2E7D32")
    axis_raw.invert_yaxis()
    axis_raw.set_title("Raw images per class", fontweight="bold")
    axis_raw.set_xlabel("Image count")
    axis_raw.set_xlim(0, max(raw_values) * 1.18 if raw_values else 1)
    for index, value in enumerate(raw_values):
        axis_raw.text(value + 5, index, str(value), va="center", fontsize=9)

    axis_split.bar(
        classes,
        train_values,
        label="Train (70%)",
        color="#1B5E20",
    )
    axis_split.bar(
        classes,
        val_values,
        bottom=train_values,
        label="Validation (15%)",
        color="#66BB6A",
    )
    test_bottom = [
        train_value + val_value
        for train_value, val_value in zip(train_values, val_values)
    ]
    axis_split.bar(
        classes,
        test_values,
        bottom=test_bottom,
        label="Test (15%)",
        color="#C8E6C9",
        edgecolor="#2E7D32",
    )
    axis_split.set_title("Processed split per class", fontweight="bold")
    axis_split.set_ylabel("Image count")
    axis_split.tick_params(axis="x", rotation=20)
    axis_split.legend(frameon=False, fontsize=9)

    for index, class_name in enumerate(classes):
        total = (
            train_values[index] + val_values[index] + test_values[index]
        )
        axis_split.text(
            index,
            total + 5,
            str(total),
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.suptitle(
        "EcoVision AI - Dataset Distribution",
        fontsize=15,
        fontweight="bold",
    )
    fig.text(
        0.5,
        0.01,
        "Exact cross-class duplicates are excluded before splitting.",
        ha="center",
        fontsize=9,
        color="#555555",
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(DATASET_DISTRIBUTION_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_sample_images(
    records: list[ImageRecord],
    conflicting_hashes: set[str],
) -> None:
    """Show one clean sample image per class in a 2x3 grid."""
    fig, axes = plt.subplots(2, 3, figsize=(12, 8))
    for axis, class_name in zip(axes.flat, CLASS_NAMES):
        candidates = sorted(
            (
                record
                for record in records
                if record.class_name == class_name
                and record.sha256 not in conflicting_hashes
            ),
            key=lambda record: record.source_path.name,
        )
        if not candidates:
            axis.text(0.5, 0.5, "No image", ha="center", va="center")
            axis.set_title(class_name.title())
            axis.axis("off")
            continue

        record = candidates[0]
        try:
            with Image.open(record.source_path) as image:
                axis.imshow(image.convert("RGB"))
            axis.set_title(class_name.title(), fontweight="bold")
            axis.set_xlabel(record.source_path.name, fontsize=8)
        except Exception:
            axis.text(0.5, 0.5, "Preview failed", ha="center", va="center")
            axis.set_title(class_name.title())
        axis.axis("off")

    fig.suptitle(
        "EcoVision AI - Sample Images",
        fontsize=15,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(SAMPLE_IMAGES_PATH, dpi=150, bbox_inches="tight")
    plt.close(fig)


def build_summary(
    raw_dir: Path,
    records: list[ImageRecord],
    usable_records: list[ImageRecord],
    corrupted_images: list[dict[str, str]],
    raw_counts: Counter[str],
    duplicate_groups: list[dict[str, Any]],
    split_summary: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Assemble all measured Stage 2 information into one JSON object."""
    valid_counts = Counter(record.class_name for record in records)
    used_counts = Counter(record.class_name for record in usable_records)
    excluded_counts = {
        class_name: valid_counts[class_name] - used_counts[class_name]
        for class_name in CLASS_NAMES
    }

    train_counts = split_summary["split_counts"]["train"]
    total_train = split_summary["split_totals"]["train"]
    class_weights = {
        class_name: round(
            total_train / (NUM_CLASSES * train_counts[class_name]), 4
        )
        for class_name in CLASS_NAMES
    }

    used_values = [used_counts[class_name] for class_name in CLASS_NAMES]
    imbalance_ratio = round(max(used_values) / min(used_values), 2)

    image_sizes = Counter(
        f"{record.width}x{record.height}" for record in records
    )
    modes = Counter(record.mode for record in records)

    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_root": str(raw_dir.resolve()),
        "seed": seed,
        "split_ratios_requested": SPLIT_RATIOS,
        "class_names": list(CLASS_NAMES),
        "totals": {
            "discovered": sum(raw_counts.values()),
            "valid": len(records),
            "used": len(usable_records),
            "excluded_cross_class_duplicates": len(records)
            - len(usable_records),
            "corrupted": len(corrupted_images),
        },
        "raw_counts": {
            class_name: raw_counts[class_name] for class_name in CLASS_NAMES
        },
        "valid_counts": {
            class_name: valid_counts[class_name] for class_name in CLASS_NAMES
        },
        "used_counts": {
            class_name: used_counts[class_name] for class_name in CLASS_NAMES
        },
        "excluded_duplicate_counts": excluded_counts,
        "split_totals": split_summary["split_totals"],
        "split_counts": split_summary["split_counts"],
        "actual_split_percentages": {
            split_name: round(
                100 * split_summary["split_totals"][split_name]
                / split_summary["total_images"],
                2,
            )
            for split_name in SPLIT_NAMES
        },
        "class_imbalance_ratio": imbalance_ratio,
        "train_class_weights": class_weights,
        "image_sizes": dict(sorted(image_sizes.items())),
        "modes": dict(sorted(modes.items())),
        "duplicate_groups": duplicate_groups,
        "corrupted_images": corrupted_images,
        "policies": {
            "split": "Stratified per class with a fixed random seed.",
            "duplicates": (
                "Exact duplicates stay in one split. Cross-class duplicate "
                "groups are excluded because their labels are ambiguous."
            ),
            "augmentation": (
                "Augmentation will be applied to the training split only "
                "in the PyTorch training stage."
            ),
            "imbalance": (
                "Use the saved training class weights with CrossEntropyLoss."
            ),
        },
        "recommendation": (
            "The dataset is imbalanced. Use class weights and training-only "
            "augmentation, and report macro-averaged metrics."
            if imbalance_ratio > 1.5
            else "Class balance is acceptable; still report per-class metrics."
        ),
        "reports": {
            "summary_json": relative_path(DATASET_SUMMARY_PATH, PROJECT_ROOT),
            "split_manifest_csv": relative_path(
                SPLIT_MANIFEST_PATH, PROJECT_ROOT
            ),
            "distribution_png": relative_path(
                DATASET_DISTRIBUTION_PATH, PROJECT_ROOT
            ),
            "sample_images_png": relative_path(
                SAMPLE_IMAGES_PATH, PROJECT_ROOT
            ),
        },
    }


def write_reports(
    summary: dict[str, Any],
    manifest_rows: list[dict[str, Any]],
) -> None:
    """Write JSON, CSV, and PNG artifacts."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with DATASET_SUMMARY_PATH.open("w", encoding="utf-8") as file_handle:
        json.dump(summary, file_handle, indent=2)

    manifest_columns = [
        "split",
        "class_name",
        "source_path",
        "destination_path",
        "sha256",
        "width",
        "height",
        "mode",
    ]
    pd.DataFrame(manifest_rows, columns=manifest_columns).to_csv(
        SPLIT_MANIFEST_PATH, index=False
    )


def print_summary(summary: dict[str, Any]) -> None:
    """Print a concise table so the terminal output is useful on its own."""
    print("\nClass counts (raw -> used)")
    for class_name in CLASS_NAMES:
        print(
            f"  {class_name:<10} "
            f"{summary['raw_counts'][class_name]:>5} -> "
            f"{summary['used_counts'][class_name]:>5}"
        )

    print("\nSplit totals")
    for split_name in SPLIT_NAMES:
        print(
            f"  {split_name:<5} "
            f"{summary['split_totals'][split_name]:>5} "
            f"({summary['actual_split_percentages'][split_name]:.2f}%)"
        )

    print("\nClass imbalance ratio:", summary["class_imbalance_ratio"])
    print("Training class weights:")
    for class_name, weight in summary["train_class_weights"].items():
        print(f"  {class_name:<10} {weight:.4f}")

    print("\nDuplicate groups:", len(summary["duplicate_groups"]))
    for duplicate in summary["duplicate_groups"]:
        print(
            f"  conflict={duplicate['conflict']} "
            f"classes={duplicate['classes']} files={duplicate['files']}"
        )
    print("Corrupted images:", len(summary["corrupted_images"]))


def parse_args() -> argparse.Namespace:
    """Read command-line options."""
    parser = argparse.ArgumentParser(
        description="Validate EcoVision AI data and create 70/15/15 splits."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=RAW_DATA_DIR,
        help="Folder containing the raw class folders.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete old generated split files before copying new ones.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=RANDOM_SEED,
        help="Random seed used for reproducible splits.",
    )
    return parser.parse_args()


def main() -> int:
    """Run the complete Stage 2 pipeline."""
    args = parse_args()
    ensure_project_directories()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 66)
    print("EcoVision AI - Stage 2 dataset preparation")
    print("=" * 66)
    print(f"Raw directory: {args.raw_dir}")
    print(f"Seed: {args.seed}")
    print(f"Split ratios: {SPLIT_RATIOS}")

    try:
        class_dirs = find_raw_class_dirs(args.raw_dir)
    except FileNotFoundError as exc:
        print(f"\n[ERROR] {exc}")
        print("Download the dataset as described in README.md.")
        return 1

    print("\nClass folders found:")
    for class_name, class_dir in class_dirs.items():
        print(f"  {class_name:<10} {class_dir}")

    records, corrupted_images, raw_counts = scan_dataset(
        args.raw_dir, class_dirs
    )
    if not records:
        print("\n[ERROR] No valid images were found.")
        return 1

    duplicate_groups, conflicting_hashes = analyze_duplicates(
        records, args.raw_dir
    )
    usable_records = [
        record for record in records if record.sha256 not in conflicting_hashes
    ]

    print(
        f"\nValid images: {len(records)} | "
        f"corrupted: {len(corrupted_images)} | "
        f"excluded ambiguous duplicates: {len(records) - len(usable_records)}"
    )

    try:
        splits = build_splits(usable_records, args.seed, SPLIT_RATIOS)
        split_summary = verify_splits(splits)
        prepare_destination_dirs(overwrite=args.overwrite)
    except (DatasetPreparationError, FileExistsError) as exc:
        print(f"\n[ERROR] {exc}")
        return 1

    manifest_rows = copy_splits(splits, args.raw_dir)
    summary = build_summary(
        raw_dir=args.raw_dir,
        records=records,
        usable_records=usable_records,
        corrupted_images=corrupted_images,
        raw_counts=raw_counts,
        duplicate_groups=duplicate_groups,
        split_summary=split_summary,
        seed=args.seed,
    )

    save_dataset_distribution_plot(raw_counts, split_summary["split_counts"])
    save_sample_images(records, conflicting_hashes)
    write_reports(summary, manifest_rows)

    print_summary(summary)
    print("\nFiles written:")
    print(f"  {DATASET_SUMMARY_PATH}")
    print(f"  {SPLIT_MANIFEST_PATH}")
    print(f"  {DATASET_DISTRIBUTION_PATH}")
    print(f"  {SAMPLE_IMAGES_PATH}")
    print("\n[SUCCESS] Stage 2 splits are ready for model training.")
    print("The raw dataset was not modified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
