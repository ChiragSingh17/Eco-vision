"""Stage 5: reusable inference and OpenCV webcam prediction."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.models import resnet18

from src.config import (
    CLASS_NAMES,
    CLASS_NAMES_PATH,
    IMAGE_SIZE,
    LOW_CONFIDENCE_THRESHOLD,
    MODEL_PATH,
    NUM_CLASSES,
    REPORTS_DIR,
)
from src.model_download import ModelDownloadError, maybe_download_model
from src.preprocessing import (
    ImageValidationError,
    get_eval_transform,
    load_image_from_bgr,
    load_image_from_bytes,
    load_image_from_file,
    load_image_from_path,
    prepare_pil_image,
)


class ModelLoadError(RuntimeError):
    """Raised when the trained classifier cannot be loaded safely."""


class WebcamError(RuntimeError):
    """Raised when the webcam cannot be opened or read."""


try:
    import cv2
except Exception as error:  # pragma: no cover - depends on host libraries
    # Image upload inference does not need OpenCV. Keep module import working on
    # minimal Linux hosts where the GUI OpenCV wheel cannot load libGL.
    cv2 = None  # type: ignore[assignment]
    CV2_IMPORT_ERROR: Exception | None = error
else:
    CV2_IMPORT_ERROR = None


def _require_cv2():
    """Return the cv2 module or raise a clear webcam-specific error."""
    if cv2 is None:
        raise WebcamError(
            "OpenCV is unavailable in this environment. Image upload still "
            "works; install opencv-python-headless on Linux for webcam support. "
            f"Import error: {CV2_IMPORT_ERROR}"
        )
    return cv2


@dataclass(frozen=True)
class ClassProbability:
    class_name: str
    probability: float


@dataclass(frozen=True)
class PredictionResult:
    predicted_class: str
    predicted_index: int
    confidence: float
    top_predictions: tuple[ClassProbability, ...]
    probabilities: dict[str, float]
    low_confidence: bool
    threshold: float
    model_name: str
    image_size: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_class": self.predicted_class,
            "predicted_index": self.predicted_index,
            "confidence": round(self.confidence, 6),
            "low_confidence": self.low_confidence,
            "threshold": round(self.threshold, 6),
            "model_name": self.model_name,
            "image_size": self.image_size,
            "top_predictions": [
                {
                    "class_name": item.class_name,
                    "probability": round(item.probability, 6),
                }
                for item in self.top_predictions
            ],
            "probabilities": {
                class_name: round(probability, 6)
                for class_name, probability in self.probabilities.items()
            },
        }


class WasteClassifier:
    """Load the ResNet18 checkpoint once and reuse it for predictions."""

    def __init__(
        self,
        model_path: str | Path = MODEL_PATH,
        class_names_path: str | Path = CLASS_NAMES_PATH,
        device: str | torch.device | None = None,
        threshold: float = LOW_CONFIDENCE_THRESHOLD,
    ) -> None:
        self.model_path = Path(model_path)
        self.class_names_path = Path(class_names_path)
        self.threshold = float(threshold)
        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("threshold must be between 0 and 1.")

        if device is None:
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)

        checkpoint = self._load_checkpoint()
        self.class_names = self._resolve_class_names(checkpoint)
        self.image_size = int(checkpoint.get("image_size", IMAGE_SIZE))
        if self.image_size < 32:
            raise ModelLoadError(
                f"Invalid checkpoint image size: {self.image_size}"
            )
        self.model_name = str(checkpoint.get("architecture", "resnet18"))
        self.transform = get_eval_transform(self.image_size)
        self.model = self._build_model()
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

    def _load_checkpoint(self) -> dict[str, Any]:
        try:
            maybe_download_model(self.model_path)
        except ModelDownloadError as error:
            raise ModelLoadError(str(error)) from error
        if not self.model_path.exists():
            raise ModelLoadError(
                f"Model checkpoint not found: {self.model_path}\n"
                "Run: python -m src.train"
            )
        try:
            checkpoint = torch.load(
                self.model_path,
                map_location="cpu",
                weights_only=False,
            )
        except Exception as error:
            raise ModelLoadError(
                f"Could not load checkpoint: {self.model_path}. {error}"
            ) from error
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ModelLoadError("Checkpoint is missing model_state_dict.")
        return checkpoint

    def _resolve_class_names(
        self,
        checkpoint: dict[str, Any],
    ) -> tuple[str, ...]:
        checkpoint_names = checkpoint.get("class_names")
        if checkpoint_names:
            if isinstance(checkpoint_names, str) or not isinstance(
                checkpoint_names, (list, tuple)
            ):
                raise ModelLoadError(
                    "Checkpoint class_names must be a list or tuple."
                )
            names = tuple(str(name) for name in checkpoint_names)
        elif self.class_names_path.exists():
            try:
                payload = json.loads(
                    self.class_names_path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError) as error:
                raise ModelLoadError(
                    f"Could not read class names: {self.class_names_path}. "
                    f"{error}"
                ) from error
            if not isinstance(payload, dict):
                raise ModelLoadError(
                    f"Invalid class-name file: {self.class_names_path}"
                )
            names = tuple(str(name) for name in payload.get("class_names", []))
        else:
            raise ModelLoadError(
                "Class names are missing from the checkpoint and "
                f"{self.class_names_path} does not exist."
            )

        if names != CLASS_NAMES:
            raise ModelLoadError(
                "Class names do not match the expected EcoVision order: "
                f"{names}"
            )
        return names

    def _build_model(self) -> nn.Module:
        model = resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, NUM_CLASSES)
        return model

    def predict_pil(
        self,
        image: Image.Image,
        top_k: int = 3,
        threshold: float | None = None,
    ) -> PredictionResult:
        """Predict from a PIL image."""
        rgb_image = prepare_pil_image(image)
        tensor = self.transform(rgb_image).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits, dim=1).squeeze(0).cpu()

        return self._build_result(probabilities, top_k, threshold)

    def predict_path(
        self,
        path: str | Path,
        top_k: int = 3,
        threshold: float | None = None,
    ) -> PredictionResult:
        return self.predict_pil(
            load_image_from_path(path),
            top_k=top_k,
            threshold=threshold,
        )

    def predict_bytes(
        self,
        data: bytes | bytearray,
        top_k: int = 3,
        threshold: float | None = None,
    ) -> PredictionResult:
        return self.predict_pil(
            load_image_from_bytes(data),
            top_k=top_k,
            threshold=threshold,
        )

    def predict_file(
        self,
        file_object: BinaryIO,
        top_k: int = 3,
        threshold: float | None = None,
    ) -> PredictionResult:
        return self.predict_pil(
            load_image_from_file(file_object),
            top_k=top_k,
            threshold=threshold,
        )

    def predict_bgr_frame(
        self,
        frame: np.ndarray,
        top_k: int = 3,
        threshold: float | None = None,
    ) -> PredictionResult:
        return self.predict_pil(
            load_image_from_bgr(frame),
            top_k=top_k,
            threshold=threshold,
        )

    def predict(
        self,
        source: Any,
        top_k: int = 3,
        threshold: float | None = None,
    ) -> PredictionResult:
        return predict_image(
            source,
            top_k=top_k,
            threshold=threshold,
            classifier=self,
        )

    def _build_result(
        self,
        probabilities: torch.Tensor,
        top_k: int,
        threshold: float | None,
    ) -> PredictionResult:
        values = [float(value) for value in probabilities.tolist()]
        if len(values) != NUM_CLASSES:
            raise RuntimeError(
                f"Expected {NUM_CLASSES} probabilities, got {len(values)}."
            )

        bounded_top_k = max(1, min(int(top_k), NUM_CLASSES))
        ranked_indices = sorted(
            range(NUM_CLASSES),
            key=lambda index: values[index],
            reverse=True,
        )
        predicted_index = ranked_indices[0]
        effective_threshold = (
            self.threshold if threshold is None else float(threshold)
        )

        return PredictionResult(
            predicted_class=self.class_names[predicted_index],
            predicted_index=predicted_index,
            confidence=values[predicted_index],
            top_predictions=tuple(
                ClassProbability(
                    class_name=self.class_names[index],
                    probability=values[index],
                )
                for index in ranked_indices[:bounded_top_k]
            ),
            probabilities={
                class_name: values[index]
                for index, class_name in enumerate(self.class_names)
            },
            low_confidence=values[predicted_index] < effective_threshold,
            threshold=effective_threshold,
            model_name=self.model_name,
            image_size=self.image_size,
        )


@lru_cache(maxsize=1)
def get_classifier() -> WasteClassifier:
    """Return the process-wide cached classifier."""
    return WasteClassifier()


def clear_classifier_cache() -> None:
    """Clear the cached classifier, mainly for tests or model replacement."""
    get_classifier.cache_clear()


def predict_image(
    source: Any,
    top_k: int = 3,
    threshold: float | None = None,
    classifier: WasteClassifier | None = None,
) -> PredictionResult:
    """Predict from a path, PIL image, bytes, file object, or BGR frame."""
    model = classifier or get_classifier()

    if isinstance(source, (str, Path)):
        return model.predict_path(source, top_k=top_k, threshold=threshold)
    if isinstance(source, Image.Image):
        return model.predict_pil(source, top_k=top_k, threshold=threshold)
    if isinstance(source, (bytes, bytearray)):
        return model.predict_bytes(source, top_k=top_k, threshold=threshold)
    if isinstance(source, np.ndarray):
        return model.predict_bgr_frame(
            source,
            top_k=top_k,
            threshold=threshold,
        )
    if hasattr(source, "read"):
        return model.predict_file(
            source,
            top_k=top_k,
            threshold=threshold,
        )
    raise TypeError(
        "Unsupported image source. Use a path, PIL image, bytes, "
        "file object, or BGR numpy frame."
    )


def print_result(result: PredictionResult, image_path: Path) -> None:
    print(f"Image: {image_path}")
    print(
        f"Prediction: {result.predicted_class} "
        f"({result.confidence:.2%})"
    )
    status = "LOW - review manually" if result.low_confidence else "OK"
    print(
        f"Confidence: {status} "
        f"(threshold {result.threshold:.0%})"
    )
    print("Top predictions:")
    for rank, item in enumerate(result.top_predictions, start=1):
        print(
            f"  {rank}. {item.class_name:<10} "
            f"{item.probability:.2%}"
        )


def open_camera(index: int) -> cv2.VideoCapture:
    """Open a camera with a Windows-friendly backend and fallback."""
    cv2 = _require_cv2()
    if sys.platform.startswith("win"):
        capture = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    else:
        capture = cv2.VideoCapture(index)

    if not capture.isOpened() and sys.platform.startswith("win"):
        capture.release()
        capture = cv2.VideoCapture(index)

    if capture.isOpened():
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)

    return capture


def draw_prediction_overlay(
    frame: np.ndarray,
    result: PredictionResult,
    fps: float | None = None,
) -> np.ndarray:
    """Draw a readable prediction panel on a BGR webcam frame."""
    cv2 = _require_cv2()
    annotated = frame.copy()
    height, width = annotated.shape[:2]
    panel_height = 150 if result.low_confidence else 125

    overlay = annotated.copy()
    cv2.rectangle(
        overlay,
        (0, 0),
        (width, panel_height),
        (20, 20, 20),
        thickness=-1,
    )
    cv2.addWeighted(overlay, 0.65, annotated, 0.35, 0, annotated)

    confidence_color = (
        (0, 0, 255) if result.low_confidence else (0, 220, 0)
    )
    label = result.predicted_class.replace("_", " ").title()
    cv2.putText(
        annotated,
        f"{label}  {result.confidence:.1%}",
        (18, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.95,
        confidence_color,
        2,
        cv2.LINE_AA,
    )

    top_text = "  |  ".join(
        f"{item.class_name} {item.probability:.1%}"
        for item in result.top_predictions
    )
    cv2.putText(
        annotated,
        top_text,
        (18, 75),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )

    if result.low_confidence:
        cv2.putText(
            annotated,
            "LOW CONFIDENCE - REVIEW MANUALLY",
            (18, 108),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    if fps is not None:
        cv2.putText(
            annotated,
            f"FPS {fps:.1f}",
            (max(18, width - 150), 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        annotated,
        "q/ESC quit  |  s snapshot",
        (18, height - 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    return annotated


def save_snapshot(frame: np.ndarray) -> Path:
    """Save an annotated webcam frame and return its path."""
    cv2 = _require_cv2()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    snapshot_path = REPORTS_DIR / f"webcam_snapshot_{timestamp}.jpg"
    if not cv2.imwrite(str(snapshot_path), frame):
        raise WebcamError(f"Could not save snapshot: {snapshot_path}")
    return snapshot_path


def run_webcam(
    classifier: WasteClassifier,
    camera_index: int = 0,
    mirror: bool = True,
    predict_every: int = 3,
    threshold: float | None = None,
    max_frames: int = 0,
) -> None:
    """Run live webcam prediction until q or ESC is pressed."""
    cv2 = _require_cv2()
    if predict_every < 1:
        raise ValueError("predict_every must be at least 1.")
    if max_frames < 0:
        raise ValueError("max_frames cannot be negative.")

    capture = open_camera(camera_index)
    if not capture.isOpened():
        capture.release()
        raise WebcamError(
            f"Could not open camera index {camera_index}. "
            "Check that a webcam is connected and not used by another app."
        )

    window_name = "EcoVision AI - Waste Classifier"
    try:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    except cv2.error as error:
        capture.release()
        raise WebcamError(
            "OpenCV could not create a display window. "
            "Run the webcam demo on a machine with a graphical display."
        ) from error

    print("Webcam started. Press q or ESC to quit, s to save a snapshot.")
    frame_count = 0
    result: PredictionResult | None = None
    start_time = time.perf_counter()

    try:
        while True:
            ok, frame = capture.read()
            if not ok or frame is None:
                raise WebcamError("Could not read a frame from the webcam.")

            if mirror:
                frame = cv2.flip(frame, 1)

            frame_count += 1
            if result is None or frame_count % predict_every == 0:
                result = classifier.predict_bgr_frame(
                    frame,
                    threshold=threshold,
                )

            elapsed = max(time.perf_counter() - start_time, 1e-6)
            fps = frame_count / elapsed
            annotated = draw_prediction_overlay(frame, result, fps=fps)

            try:
                cv2.imshow(window_name, annotated)
            except cv2.error as error:
                raise WebcamError(
                    "OpenCV could not display the webcam window."
                ) from error

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("s"):
                snapshot_path = save_snapshot(annotated)
                print(f"Snapshot saved: {snapshot_path}")

            if max_frames and frame_count >= max_frames:
                break
    finally:
        capture.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict waste class from an image or webcam."
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="Path to an image file.")
    source.add_argument(
        "--webcam",
        action="store_true",
        help="Start the live OpenCV webcam demo.",
    )
    parser.add_argument("--camera-index", type=int, default=0)
    parser.add_argument("--no-mirror", action="store_true")
    parser.add_argument("--predict-every", type=int, default=3)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--threshold",
        type=float,
        default=LOW_CONFIDENCE_THRESHOLD,
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the image prediction as JSON.",
    )
    args = parser.parse_args()

    if args.camera_index < 0:
        parser.error("--camera-index cannot be negative.")
    if args.predict_every < 1:
        parser.error("--predict-every must be at least 1.")
    if args.max_frames < 0:
        parser.error("--max-frames cannot be negative.")
    if not 1 <= args.top_k <= NUM_CLASSES:
        parser.error(f"--top-k must be between 1 and {NUM_CLASSES}.")
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1.")
    return args


def main() -> int:
    args = parse_args()
    try:
        classifier = get_classifier()
        if args.image is not None:
            result = classifier.predict_path(
                args.image,
                top_k=args.top_k,
                threshold=args.threshold,
            )
            if args.json:
                print(json.dumps(result.to_dict(), indent=2))
            else:
                print_result(result, args.image)
            return 0

        run_webcam(
            classifier,
            camera_index=args.camera_index,
            mirror=not args.no_mirror,
            predict_every=args.predict_every,
            threshold=args.threshold,
            max_frames=args.max_frames,
        )
        return 0
    except (ImageValidationError, ModelLoadError, WebcamError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
