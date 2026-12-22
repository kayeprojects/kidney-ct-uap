"""Inference engine and Grad-CAM service for Kidney CT classification.

TensorFlow/Keras is imported lazily inside ``KerasModelRunner`` so pure-Python
utilities and FastAPI API tests run cleanly even when TensorFlow is absent.
"""

from __future__ import annotations

import io
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.config import (
    CLASS_DESCRIPTIONS,
    CLASS_NAMES,
    EDUCATIONAL_DISCLAIMER,
    IMAGE_SIZE,
    MODEL_SPECS,
)
from src.gradcam_utils import (
    image_to_base64_png,
    normalize_heatmap,
    overlay_gradcam,
    render_heatmap_image,
    resize_with_pad_pil,
)

MAX_IMAGE_BYTES = 10 * 1024 * 1024  # 10 MB upload cap
_RESNET_CAFFE_MEAN_BGR = np.array([103.939, 116.779, 123.68], dtype=np.float32)


class InvalidImageError(ValueError):
    """Raised when uploaded bytes are empty, too large, or not a valid image."""


class ModelsUnavailableError(RuntimeError):
    """Raised when inference is requested before both `.keras` models are loaded."""


def validate_image_bytes(data: bytes) -> Image.Image:
    """Decode and validate raw image bytes, returning an RGB PIL image."""
    if not data:
        raise InvalidImageError("Uploaded image file is empty.")
    if len(data) > MAX_IMAGE_BYTES:
        raise InvalidImageError(
            f"Image exceeds {MAX_IMAGE_BYTES // (1024 * 1024)} MB limit."
        )
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            rgb = im.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise InvalidImageError("File is not a readable image (JPG/PNG/BMP).") from exc

    if rgb.width < 16 or rgb.height < 16:
        raise InvalidImageError("Image dimensions are too small (minimum 16x16).")
    return rgb


def preprocess_for_model(image: Image.Image, preprocess_mode: str) -> np.ndarray:
    """Aspect-ratio-preserving resize+pad to (224, 224) and exact Keras preprocessing.

    Returns a float32 batch tensor of shape (1, 224, 224, 3).
    """
    resized = resize_with_pad_pil(image, IMAGE_SIZE)
    arr = np.asarray(resized, dtype=np.float32)

    if preprocess_mode == "mobilenet_v2":
        # Exact parity with tf.keras.applications.mobilenet_v2.preprocess_input
        arr = (arr / 127.5) - 1.0
    elif preprocess_mode == "resnet50":
        # Exact parity with tf.keras.applications.resnet50.preprocess_input (caffe mode)
        arr = arr[..., ::-1] - _RESNET_CAFFE_MEAN_BGR
    else:
        raise ValueError(f"Unsupported preprocess_mode: {preprocess_mode}")

    return np.expand_dims(arr, axis=0).astype(np.float32)


@dataclass(frozen=True)
class RawModelOutput:
    """Low-level output returned by a single model runner."""

    probabilities: np.ndarray  # shape (4,), float32 summing to ~1.0
    heatmap: np.ndarray  # shape (H_feat, W_feat), raw or normalized 2D float array


class ModelRunner(Protocol):
    """Minimal protocol for a single loaded model (Keras or test double)."""

    def predict_and_gradcam(self, preprocessed_batch: np.ndarray) -> RawModelOutput:
        ...


class KerasModelRunner:
    """TensorFlow/Keras runner caching the Grad-CAM sub-model once at load time."""

    def __init__(self, model_path: Path, last_conv_layer: str) -> None:
        import tensorflow as tf
        from tensorflow import keras

        self._tf = tf
        self._model = keras.models.load_model(model_path, safe_mode=True)
        # Cache grad_model once to avoid graph-rebuilding memory leaks per request.
        self._grad_model = keras.Model(
            inputs=self._model.inputs,
            outputs=[
                self._model.get_layer(last_conv_layer).output,
                self._model.output,
            ],
        )

    def predict_and_gradcam(self, preprocessed_batch: np.ndarray) -> RawModelOutput:
        tf = self._tf
        input_tensor = tf.convert_to_tensor(preprocessed_batch, dtype=tf.float32)
        with tf.GradientTape() as tape:
            conv_outputs, predictions = self._grad_model(input_tensor, training=False)
            if isinstance(predictions, (list, tuple)):
                predictions = predictions[0]
            pred_index = int(tf.argmax(predictions[0]))
            class_channel = predictions[:, pred_index]

        grads = tape.gradient(class_channel, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_map = conv_outputs[0]
        heatmap = tf.squeeze(conv_map @ pooled_grads[..., tf.newaxis]).numpy()
        probs = predictions[0].numpy().astype(np.float32)
        return RawModelOutput(probabilities=probs, heatmap=normalize_heatmap(heatmap))


class KidneyInferenceService:
    """Coordinates MobileNetV2 & ResNet50 loading, prediction, and Grad-CAM formatting."""

    def __init__(
        self,
        models_dir: Path | None = None,
        runners: dict[str, ModelRunner] | None = None,
    ) -> None:
        default_dir = Path(
            os.environ.get(
                "MODEL_DIR",
                Path(__file__).resolve().parent.parent / "models",
            )
        )
        self.models_dir = models_dir or default_dir
        self._runners: dict[str, ModelRunner] = dict(runners) if runners else {}
        self.load_errors: dict[str, str] = {}

    @property
    def loaded_models(self) -> list[str]:
        return [key for key in MODEL_SPECS if key in self._runners]

    @property
    def missing_models(self) -> list[str]:
        return [key for key in MODEL_SPECS if key not in self._runners]

    @property
    def is_ready(self) -> bool:
        return len(self.missing_models) == 0

    def load(self) -> None:
        """Load any un-loaded `.keras` models from ``models_dir`` without crashing startup."""
        self.load_errors.clear()
        for model_key, spec in MODEL_SPECS.items():
            if model_key in self._runners:
                continue
            model_path = self.models_dir / spec["filename"]
            if not model_path.is_file():
                self.load_errors[model_key] = f"Missing model weights: {model_path.name}"
                continue
            try:
                self._runners[model_key] = KerasModelRunner(
                    model_path=model_path,
                    last_conv_layer=spec["last_conv_layer"],
                )
            except Exception as exc:  # pragma: no cover - requires TF runtime
                self.load_errors[model_key] = f"Failed to load {model_path.name}: {exc}"

    def health_status(self) -> dict[str, Any]:
        return {
            "status": "ok" if self.is_ready else "degraded",
            "models_loaded": self.is_ready,
            "loaded_models": self.loaded_models,
            "missing_models": self.missing_models,
            "load_errors": self.load_errors,
            "class_names": list(CLASS_NAMES),
            "disclaimer": EDUCATIONAL_DISCLAIMER,
        }

    def predict(self, image: Image.Image, alpha: float = 0.4) -> dict[str, Any]:
        """Run both MobileNetV2 and ResNet50 on an RGB image and return structured results."""
        if not self.is_ready:
            missing_str = ", ".join(self.missing_models)
            raise ModelsUnavailableError(
                f"Model weights not loaded ({missing_str}). Run the Colab notebook and "
                "extract kidney_ct_artifacts.zip into the project root."
            )

        rgb_image = image.convert("RGB")
        # Resize preview once to a crisp display size while keeping aspect ratio.
        display_image = rgb_image.copy()
        display_image.thumbnail((512, 512), Image.Resampling.BILINEAR)
        original_b64 = image_to_base64_png(display_image)

        results: dict[str, dict[str, Any]] = {}
        for model_key, spec in MODEL_SPECS.items():
            batch = preprocess_for_model(rgb_image, spec["preprocess_mode"])
            t0 = time.perf_counter()
            raw = self._runners[model_key].predict_and_gradcam(batch)
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            probs = np.asarray(raw.probabilities, dtype=np.float32).reshape(-1)
            if probs.shape[0] != len(CLASS_NAMES):
                raise RuntimeError(
                    f"Model {model_key} returned {probs.shape[0]} probabilities, expected {len(CLASS_NAMES)}"
                )
            pred_idx = int(np.argmax(probs))
            pred_class = CLASS_NAMES[pred_idx]
            confidence = round(float(probs[pred_idx]), 4)

            overlay_img = overlay_gradcam(
                display_image, raw.heatmap, alpha=alpha, unpad_from_square=True
            )
            heatmap_only_img = render_heatmap_image(
                raw.heatmap, display_image.size, unpad_from_square=True
            )

            results[model_key] = {
                "display_name": spec["display_name"],
                "last_conv_layer": spec["last_conv_layer"],
                "predicted_class": pred_class,
                "predicted_class_id": CLASS_DESCRIPTIONS[pred_class]["label_id"],
                "visual_cue": CLASS_DESCRIPTIONS[pred_class]["visual_cue"],
                "clinical_note": CLASS_DESCRIPTIONS[pred_class]["clinical_note"],
                "confidence": confidence,
                "inference_ms": latency_ms,
                "probabilities": {
                    cls_name: round(float(probs[idx]), 4)
                    for idx, cls_name in enumerate(CLASS_NAMES)
                },
                "gradcam_overlay_b64": image_to_base64_png(overlay_img),
                "gradcam_heatmap_b64": image_to_base64_png(heatmap_only_img),
            }

        mob_cls = results["mobilenetv2"]["predicted_class"]
        res_cls = results["resnet50"]["predicted_class"]
        models_agree = mob_cls == res_cls

        return {
            "image_size": {"width": rgb_image.width, "height": rgb_image.height},
            "original_image_b64": original_b64,
            "agreement": models_agree,
            "consensus_class": mob_cls if models_agree else None,
            "models": results,
            "disclaimer": EDUCATIONAL_DISCLAIMER,
        }
