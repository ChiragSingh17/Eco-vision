"""Stage 6: supplementary Qwen Vision descriptions for classifier output."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import re
import sys
import time
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from dotenv import load_dotenv
from PIL import Image

from src.config import (
    CLASS_NAMES,
    LOW_CONFIDENCE_THRESHOLD,
    NUM_CLASSES,
    PROJECT_ROOT,
)
from src.predict import ModelLoadError, PredictionResult, predict_image
from src.preprocessing import (
    ImageValidationError,
    load_image_from_bgr,
    load_image_from_bytes,
    load_image_from_file,
    load_image_from_path,
    prepare_pil_image,
)

DEFAULT_QWEN_VISION_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"


class VisionAssistantError(RuntimeError):
    """Raised when the Qwen Vision integration cannot produce a response."""


class VisionBackend(Protocol):
    """Minimal interface implemented by Qwen API and local backends."""

    name: str

    def describe(self, image: Image.Image, prompt: str) -> str: ...


def _clean(value: str | None) -> str | None:
    cleaned = (value or "").strip()
    return cleaned or None


def _env_bool(name: str, default: bool) -> bool:
    value = _clean(os.getenv(name))
    if value is None:
        return default
    return value.lower() in {"1", "true", "yes", "on"}


def _env_float(
    name: str,
    default: float,
    minimum: float,
    maximum: float,
) -> float:
    value = _clean(os.getenv(name))
    if value is None:
        return default
    try:
        parsed = float(value)
    except ValueError as error:
        raise VisionAssistantError(f"{name} must be a number.") from error
    if not minimum <= parsed <= maximum:
        raise VisionAssistantError(
            f"{name} must be between {minimum} and {maximum}."
        )
    return parsed


def _env_int(
    name: str,
    default: int,
    minimum: int,
    maximum: int,
) -> int:
    value = _clean(os.getenv(name))
    if value is None:
        return default
    try:
        parsed = int(value)
    except ValueError as error:
        raise VisionAssistantError(f"{name} must be an integer.") from error
    if not minimum <= parsed <= maximum:
        raise VisionAssistantError(
            f"{name} must be between {minimum} and {maximum}."
        )
    return parsed


@dataclass(frozen=True)
class QwenVisionConfig:
    """Configuration read from environment variables and .env."""

    hf_token: str | None
    model_id: str
    load_locally: bool
    provider: str
    timeout_seconds: float
    max_new_tokens: int
    temperature: float
    max_image_side: int
    jpeg_quality: int

    @classmethod
    def from_env(cls) -> "QwenVisionConfig":
        load_dotenv(PROJECT_ROOT / ".env", override=False)
        return cls(
            hf_token=_clean(os.getenv("HF_TOKEN"))
            or _clean(os.getenv("HUGGINGFACEHUB_API_TOKEN")),
            model_id=_clean(os.getenv("QWEN_VISION_MODEL_ID"))
            or DEFAULT_QWEN_VISION_MODEL,
            load_locally=_env_bool("QWEN_LOAD_LOCALLY", False),
            provider=_clean(os.getenv("QWEN_VISION_PROVIDER")) or "auto",
            timeout_seconds=_env_float(
                "QWEN_VISION_TIMEOUT_SECONDS", 60.0, 1.0, 600.0
            ),
            max_new_tokens=_env_int(
                "QWEN_VISION_MAX_NEW_TOKENS", 400, 32, 2048
            ),
            temperature=_env_float("QWEN_VISION_TEMPERATURE", 0.2, 0.0, 2.0),
            max_image_side=_env_int(
                "QWEN_VISION_MAX_IMAGE_SIDE", 1024, 224, 2048
            ),
            jpeg_quality=_env_int("QWEN_VISION_JPEG_QUALITY", 88, 50, 95),
        )


@dataclass(frozen=True)
class VisionDescription:
    """Structured supplementary output from the vision-language model."""

    available: bool
    backend: str
    model_id: str
    description: str
    visible_features: tuple[str, ...]
    material_guess: str | None
    material_confidence: str | None
    notes: str | None
    classifier_agreement: bool | None
    classifier_low_confidence: bool
    warning: str | None
    error: str | None
    latency_seconds: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "backend": self.backend,
            "model_id": self.model_id,
            "description": self.description,
            "visible_features": list(self.visible_features),
            "material_guess": self.material_guess,
            "material_confidence": self.material_confidence,
            "notes": self.notes,
            "classifier_agreement": self.classifier_agreement,
            "classifier_low_confidence": self.classifier_low_confidence,
            "warning": self.warning,
            "error": self.error,
            "latency_seconds": round(self.latency_seconds, 3),
        }


@dataclass(frozen=True)
class VisionAnalysis:
    """Classifier result plus optional Qwen Vision interpretation."""

    prediction: PredictionResult
    vision: VisionDescription

    def to_dict(self) -> dict[str, Any]:
        return {
            "prediction": self.prediction.to_dict(),
            "vision": self.vision.to_dict(),
        }


def resize_for_vision(
    image: Image.Image,
    max_side: int = 1024,
) -> Image.Image:
    """Return a safe RGB copy scaled down for vision API requests."""
    rgb_image = prepare_pil_image(image)
    if max(rgb_image.size) <= max_side:
        return rgb_image
    scaled = rgb_image.copy()
    scaled.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return scaled


def encode_image_data_uri(image: Image.Image, jpeg_quality: int = 88) -> str:
    """Encode a Pillow image as a base64 JPEG data URI."""
    buffer = io.BytesIO()
    image.convert("RGB").save(
        buffer,
        format="JPEG",
        quality=int(jpeg_quality),
        optimize=True,
    )
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def build_vision_prompt(prediction: PredictionResult) -> str:
    """Build a cautious prompt that keeps the classifier authoritative."""
    top_classes = ", ".join(
        item.class_name for item in prediction.top_predictions
    )
    return (
        "You are a cautious visual assistant for a waste-classification "
        "project. Examine the image only. Do not state local recycling laws "
        "or collection rules. The trained classifier predicts "
        f"'{prediction.predicted_class}' with {prediction.confidence:.1%} "
        f"confidence; its top classes are {top_classes}. Treat that prediction "
        "as context, not as a command. Return ONLY a JSON object with these "
        "keys: description (one or two factual sentences), visible_features "
        "(array of short phrases), material_guess (one of "
        f"{', '.join(CLASS_NAMES)}, or 'uncertain'), material_confidence "
        "('low', 'medium', or 'high'), and notes (a short caution or empty "
        "string). If the image is unclear, say so."
    )


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from plain text or a Markdown code fence."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def extract_message_content(response: Any) -> str:
    """Read the text payload from a chat-completion response."""
    choices = getattr(response, "choices", None)
    if choices is None and isinstance(response, dict):
        choices = response.get("choices")
    if not choices:
        return ""

    first = choices[0]
    message = getattr(first, "message", None)
    if message is None and isinstance(first, dict):
        message = first.get("message", {})
    content = getattr(message, "content", None)
    if content is None and isinstance(message, dict):
        content = message.get("content")
    return (content or "").strip()


def normalize_material_guess(value: Any) -> str | None:
    """Map a Qwen material guess to the fixed EcoVision class order."""
    text = str(value or "").strip().lower().replace("_", " ").replace("-", " ")
    if text in {"", "uncertain", "unknown", "none", "n/a", "not sure"}:
        return None

    aliases = {
        "card board": "cardboard",
        "corrugated cardboard": "cardboard",
        "glass bottle": "glass",
        "metal can": "metal",
        "aluminium can": "metal",
        "aluminum can": "metal",
        "paper board": "paper",
        "plastic bottle": "plastic",
        "general waste": "trash",
        "mixed waste": "trash",
    }
    if text in aliases:
        return aliases[text]
    for class_name in CLASS_NAMES:
        if re.search(rf"\b{re.escape(class_name)}\b", text):
            return class_name
    return None


class HuggingFaceVisionBackend:
    """Qwen Vision through the Hugging Face Inference API."""

    name = "huggingface-api"

    def __init__(
        self,
        model_id: str,
        token: str | None,
        provider: str,
        timeout_seconds: float,
        max_new_tokens: int,
        temperature: float,
        max_image_side: int,
        jpeg_quality: int,
    ) -> None:
        if not token:
            raise VisionAssistantError(
                "HF_TOKEN is not set. Add it to .env before using the Qwen "
                "Vision API, or enable local loading with QWEN_LOAD_LOCALLY=true."
            )
        if not model_id:
            raise VisionAssistantError("QWEN_VISION_MODEL_ID is empty.")

        try:
            from huggingface_hub import InferenceClient
        except ImportError as error:
            raise VisionAssistantError(
                "huggingface_hub is not installed. Run "
                "pip install -r requirements.txt."
            ) from error

        try:
            self.client = InferenceClient(
                model=model_id,
                provider=provider or "auto",
                token=token,
                timeout=timeout_seconds,
            )
        except Exception as error:
            raise VisionAssistantError(
                f"Could not create the Hugging Face inference client: {error}"
            ) from error

        self.model_id = model_id
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)
        self.max_image_side = int(max_image_side)
        self.jpeg_quality = int(jpeg_quality)

    def describe(self, image: Image.Image, prompt: str) -> str:
        prepared = resize_for_vision(image, self.max_image_side)
        data_uri = encode_image_data_uri(prepared, self.jpeg_quality)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        try:
            response = self.client.chat_completion(
                model=self.model_id,
                messages=messages,
                max_tokens=self.max_new_tokens,
                temperature=self.temperature,
                top_p=0.9,
            )
        except Exception as error:
            raise VisionAssistantError(
                f"Qwen Vision API request failed: {error}"
            ) from error

        content = extract_message_content(response)
        if not content:
            raise VisionAssistantError(
                "Qwen Vision API returned an empty response."
            )
        return content


class LocalQwenVisionBackend:
    """Qwen Vision loaded locally with Transformers."""

    name = "local-transformers"

    def __init__(
        self,
        model_id: str,
        max_new_tokens: int,
        temperature: float,
    ) -> None:
        if not model_id:
            raise VisionAssistantError("QWEN_VISION_MODEL_ID is empty.")
        try:
            from qwen_vl_utils import process_vision_info
            from transformers import (
                AutoProcessor,
                Qwen2_5_VLForConditionalGeneration,
            )
        except ImportError as error:
            raise VisionAssistantError(
                "Local Qwen Vision requires transformers, accelerate, and "
                "qwen-vl-utils. Run pip install -r requirements.txt."
            ) from error

        try:
            self.processor = AutoProcessor.from_pretrained(model_id)
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                model_id,
                dtype="auto",
                device_map="auto",
            )
        except Exception as error:
            raise VisionAssistantError(
                f"Could not load Qwen Vision locally: {error}"
            ) from error

        self.process_vision_info = process_vision_info
        self.model_id = model_id
        self.max_new_tokens = int(max_new_tokens)
        self.temperature = float(temperature)

    def describe(self, image: Image.Image, prompt: str) -> str:
        prepared = prepare_pil_image(image)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": prepared},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        try:
            text = self.processor.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            image_inputs, video_inputs = self.process_vision_info(messages)
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(self.model.device)
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=self.temperature > 0,
                temperature=self.temperature,
                top_p=0.9,
            )
            trimmed = [
                output[len(input_ids) :]
                for input_ids, output in zip(inputs.input_ids, generated_ids)
            ]
            return self.processor.batch_decode(
                trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )[0].strip()
        except Exception as error:
            raise VisionAssistantError(
                f"Local Qwen Vision generation failed: {error}"
            ) from error


class VisionAssistant:
    """Combine Qwen Vision output with the authoritative classifier result."""

    def __init__(
        self,
        config: QwenVisionConfig | None = None,
        backend: VisionBackend | None = None,
    ) -> None:
        self.config = config or QwenVisionConfig.from_env()
        self.backend_error: str | None = None
        self.backend = backend

        if self.backend is None:
            try:
                self.backend = self._create_backend()
            except VisionAssistantError as error:
                self.backend_error = str(error)

        self.backend_name = (
            getattr(self.backend, "name", None)
            or ("local-transformers" if self.config.load_locally else "huggingface-api")
        )

    def _create_backend(self) -> VisionBackend:
        if self.config.load_locally:
            return LocalQwenVisionBackend(
                model_id=self.config.model_id,
                max_new_tokens=self.config.max_new_tokens,
                temperature=self.config.temperature,
            )
        return HuggingFaceVisionBackend(
            model_id=self.config.model_id,
            token=self.config.hf_token,
            provider=self.config.provider,
            timeout_seconds=self.config.timeout_seconds,
            max_new_tokens=self.config.max_new_tokens,
            temperature=self.config.temperature,
            max_image_side=self.config.max_image_side,
            jpeg_quality=self.config.jpeg_quality,
        )

    def describe(
        self,
        image: Image.Image,
        prediction: PredictionResult,
    ) -> VisionDescription:
        """Return a structured Qwen interpretation of the given image."""
        started = time.perf_counter()
        if self.backend is None:
            return self._unavailable(
                error=self.backend_error or "No Qwen backend is configured.",
                prediction=prediction,
                started=started,
            )

        try:
            rgb_image = prepare_pil_image(image)
            raw_text = self.backend.describe(
                rgb_image,
                build_vision_prompt(prediction),
            )
        except Exception as error:
            return self._unavailable(
                error=str(error),
                prediction=prediction,
                started=started,
            )

        parsed = extract_json_object(raw_text)
        warnings: list[str] = []

        if parsed is None:
            description = raw_text.strip()[:1200]
            visible_features: tuple[str, ...] = ()
            material_guess = None
            material_confidence = None
            notes = None
            warnings.append(
                "Qwen returned unstructured text; it is shown as a note only."
            )
        else:
            description = str(parsed.get("description", "")).strip()
            visible_features = _parse_features(parsed.get("visible_features"))
            material_guess = normalize_material_guess(
                parsed.get("material_guess")
            )
            material_confidence = _parse_confidence(
                parsed.get("material_confidence")
            )
            notes = _parse_notes(parsed.get("notes"))
            if not description:
                warnings.append(
                    "Qwen response did not include a description."
                )

        agreement = _agreement(material_guess, prediction, warnings)
        if prediction.low_confidence:
            warnings.append(
                "Classifier confidence is below the configured threshold; "
                "review manually."
            )

        return VisionDescription(
            available=True,
            backend=self.backend_name,
            model_id=self.config.model_id,
            description=description,
            visible_features=visible_features,
            material_guess=material_guess,
            material_confidence=material_confidence,
            notes=notes,
            classifier_agreement=agreement,
            classifier_low_confidence=prediction.low_confidence,
            warning=" ".join(warnings) if warnings else None,
            error=None,
            latency_seconds=time.perf_counter() - started,
        )

    def _unavailable(
        self,
        error: str,
        prediction: PredictionResult,
        started: float,
    ) -> VisionDescription:
        warning = "Qwen Vision is unavailable; classifier-only result shown."
        if prediction.low_confidence:
            warning += " Classifier confidence is low; review manually."
        return VisionDescription(
            available=False,
            backend=self.backend_name,
            model_id=self.config.model_id,
            description="",
            visible_features=(),
            material_guess=None,
            material_confidence=None,
            notes=None,
            classifier_agreement=None,
            classifier_low_confidence=prediction.low_confidence,
            warning=warning,
            error=error,
            latency_seconds=time.perf_counter() - started,
        )


def _parse_features(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        candidates: list[Any] = [value]
    elif isinstance(value, (list, tuple)):
        candidates = list(value)
    else:
        candidates = []
    features = []
    for item in candidates:
        text = str(item).strip()
        if text and text not in features:
            features.append(text)
        if len(features) == 6:
            break
    return tuple(features)


def _parse_confidence(value: Any) -> str | None:
    text = str(value or "").strip().lower()
    return text if text in {"low", "medium", "high"} else None


def _parse_notes(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        text = "; ".join(str(item).strip() for item in value if str(item).strip())
    else:
        text = str(value).strip()
    return text or None


def _agreement(
    material_guess: str | None,
    prediction: PredictionResult,
    warnings: list[str],
) -> bool | None:
    if material_guess is None:
        return None
    if material_guess == prediction.predicted_class:
        return True
    warnings.append(
        f"Qwen suggests '{material_guess}', but the classifier predicts "
        f"'{prediction.predicted_class}'. The classifier remains authoritative; "
        "review manually."
    )
    return False


@lru_cache(maxsize=1)
def get_vision_assistant() -> VisionAssistant:
    """Return the process-wide cached Qwen Vision assistant."""
    return VisionAssistant()


def clear_vision_assistant_cache() -> None:
    """Clear the cached assistant, mainly for tests or configuration changes."""
    get_vision_assistant.cache_clear()


def _source_to_image(source: Any) -> Image.Image:
    if isinstance(source, (str, Path)):
        return load_image_from_path(source)
    if isinstance(source, Image.Image):
        return prepare_pil_image(source)
    if isinstance(source, (bytes, bytearray)):
        return load_image_from_bytes(source)
    if isinstance(source, np.ndarray):
        return load_image_from_bgr(source)
    if hasattr(source, "read"):
        return load_image_from_file(source)
    raise TypeError(
        "Unsupported image source. Use a path, PIL image, bytes, "
        "file object, or BGR numpy frame."
    )


def analyze_image(
    source: Any,
    assistant: VisionAssistant | None = None,
    classifier: Any | None = None,
    top_k: int = 3,
    threshold: float | None = None,
) -> VisionAnalysis:
    """Classify an image and add an optional Qwen Vision interpretation."""
    model = assistant or get_vision_assistant()
    prediction = predict_image(
        source,
        top_k=top_k,
        threshold=threshold,
        classifier=classifier,
    )
    image = _source_to_image(source)
    return VisionAnalysis(
        prediction=prediction,
        vision=model.describe(image, prediction),
    )


def print_analysis(analysis: VisionAnalysis, image_path: Path) -> None:
    """Print a combined classifier/Qwen result for the CLI."""
    prediction = analysis.prediction
    vision = analysis.vision
    status = "LOW - review manually" if prediction.low_confidence else "OK"
    print(f"Image: {image_path}")
    print(
        f"Classifier: {prediction.predicted_class} "
        f"({prediction.confidence:.2%}), confidence {status}"
    )
    print(f"Qwen Vision: {'available' if vision.available else 'unavailable'}")
    print(f"Backend: {vision.backend}")
    print(f"Model: {vision.model_id}")

    if vision.available:
        print(f"Description: {vision.description or '(no description)'}")
        if vision.visible_features:
            print(
                "Visible features: " + ", ".join(vision.visible_features)
            )
        print(f"Material guess: {vision.material_guess or 'uncertain'}")
        if vision.material_confidence:
            print(f"Material confidence: {vision.material_confidence}")
        if vision.notes:
            print(f"Notes: {vision.notes}")
        if vision.classifier_agreement is True:
            print("Agreement: agrees with classifier")
        elif vision.classifier_agreement is False:
            print("Agreement: disagrees with classifier")
        else:
            print("Agreement: unknown")
    else:
        print(f"Reason: {vision.error or 'unknown error'}")

    if vision.warning:
        print(f"Warning: {vision.warning}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify an image and add a supplementary Qwen Vision description."
    )
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print the combined analysis as JSON.",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--threshold",
        type=float,
        default=LOW_CONFIDENCE_THRESHOLD,
    )
    parser.add_argument(
        "--model",
        help="Override QWEN_VISION_MODEL_ID for this run.",
    )
    parser.add_argument(
        "--provider",
        help="Override QWEN_VISION_PROVIDER for this run.",
    )
    parser.add_argument(
        "--local",
        action="store_true",
        help="Force local Transformers loading for this run.",
    )
    args = parser.parse_args()

    if not 1 <= args.top_k <= NUM_CLASSES:
        parser.error(f"--top-k must be between 1 and {NUM_CLASSES}.")
    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1.")
    return args


def main() -> int:
    args = parse_args()
    try:
        config = QwenVisionConfig.from_env()
        if args.model:
            config = replace(config, model_id=args.model)
        if args.provider:
            config = replace(config, provider=args.provider)
        if args.local:
            config = replace(config, load_locally=True)

        assistant = VisionAssistant(config=config)
        analysis = analyze_image(
            args.image,
            assistant=assistant,
            top_k=args.top_k,
            threshold=args.threshold,
        )
        if args.json:
            print(json.dumps(analysis.to_dict(), indent=2))
        else:
            print_analysis(analysis, args.image)
        return 0
    except (
        ImageValidationError,
        ModelLoadError,
        VisionAssistantError,
        ValueError,
        TypeError,
    ) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
