"""Unit tests for app.inference (pure Python + numpy/PIL, zero TensorFlow required)."""

from __future__ import annotations

import base64
import io
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from app.inference import (
    InvalidImageError,
    KidneyInferenceService,
    MAX_IMAGE_BYTES,
    ModelsUnavailableError,
    RawModelOutput,
    preprocess_for_model,
    validate_image_bytes,
)


class _StubRunner:
    def __init__(self, probs: list[float]) -> None:
        self._probs = np.array(probs, dtype=np.float32)

    def predict_and_gradcam(self, preprocessed_batch: np.ndarray) -> RawModelOutput:
        assert preprocessed_batch.shape == (1, 224, 224, 3)
        assert preprocessed_batch.dtype == np.float32
        heatmap = np.linspace(0.0, 1.0, 49, dtype=np.float32).reshape(7, 7)
        return RawModelOutput(probabilities=self._probs, heatmap=heatmap)


def _make_png_bytes(size: tuple[int, int] = (128, 96), color=(120, 120, 120)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=color).save(buf, format="PNG")
    return buf.getvalue()


class TestValidationAndPreprocessing(unittest.TestCase):
    def test_validate_image_bytes_valid_rgb_and_grayscale(self) -> None:
        img = validate_image_bytes(_make_png_bytes((64, 48)))
        self.assertEqual(img.mode, "RGB")
        self.assertEqual(img.size, (64, 48))

        buf = io.BytesIO()
        Image.new("L", (40, 40), color=200).save(buf, format="PNG")
        gray_rgb = validate_image_bytes(buf.getvalue())
        self.assertEqual(gray_rgb.mode, "RGB")

    def test_validate_image_bytes_rejects_bad_inputs(self) -> None:
        with self.assertRaises(InvalidImageError):
            validate_image_bytes(b"")
        with self.assertRaises(InvalidImageError):
            validate_image_bytes(b"not an image")
        with self.assertRaises(InvalidImageError):
            validate_image_bytes(_make_png_bytes((8, 8)))
        with self.assertRaises(InvalidImageError):
            validate_image_bytes(b"x" * (MAX_IMAGE_BYTES + 1))

    def test_preprocess_mobilenetv2_range(self) -> None:
        black = Image.new("RGB", (300, 300), color=(0, 0, 0))
        white = Image.new("RGB", (300, 300), color=(255, 255, 255))
        b_arr = preprocess_for_model(black, "mobilenet_v2")
        w_arr = preprocess_for_model(white, "mobilenet_v2")
        self.assertEqual(b_arr.shape, (1, 224, 224, 3))
        self.assertAlmostEqual(float(b_arr.min()), -1.0, places=5)
        self.assertAlmostEqual(float(w_arr.max()), 1.0, places=5)

    def test_preprocess_resnet50_caffe_bgr_zero_centering(self) -> None:
        # RGB = (10, 20, 30) -> BGR = (30, 20, 10) minus (103.939, 116.779, 123.68)
        img = Image.new("RGB", (64, 64), color=(10, 20, 30))
        arr = preprocess_for_model(img, "resnet50")
        self.assertEqual(arr.shape, (1, 224, 224, 3))
        np.testing.assert_allclose(
            arr[0, 0, 0],
            np.array([30.0 - 103.939, 20.0 - 116.779, 10.0 - 123.68], dtype=np.float32),
            rtol=1e-4,
            atol=1e-4,
        )

    def test_preprocess_unknown_mode_raises(self) -> None:
        with self.assertRaises(ValueError):
            preprocess_for_model(Image.new("RGB", (32, 32)), "unknown_backbone")

    def test_preprocess_letterbox_preserves_aspect_ratio(self) -> None:
        # Wide 400x200 white image -> centered 224x112 white band with black bars top/bottom
        wide_white = Image.new("RGB", (400, 200), color=(255, 255, 255))
        arr = preprocess_for_model(wide_white, "mobilenet_v2")
        self.assertEqual(arr.shape, (1, 224, 224, 3))
        # Top row is black letterbox padding (-1.0), center pixel is white (+1.0)
        self.assertAlmostEqual(float(arr[0, 0, 112, 0]), -1.0, places=5)
        self.assertAlmostEqual(float(arr[0, 112, 112, 0]), 1.0, places=5)


class TestKidneyInferenceService(unittest.TestCase):
    def test_degraded_when_weights_missing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            svc = KidneyInferenceService(models_dir=Path(tmp))
            svc.load()
            self.assertFalse(svc.is_ready)
            health = svc.health_status()
            self.assertEqual(health["status"], "degraded")
            self.assertEqual(set(health["missing_models"]), {"mobilenetv2", "resnet50"})
            with self.assertRaises(ModelsUnavailableError):
                svc.predict(Image.new("RGB", (64, 64)))

    def test_predict_consensus_and_gradcam_payload(self) -> None:
        # Both predict index 3 ("Tumor")
        svc = KidneyInferenceService(
            runners={
                "mobilenetv2": _StubRunner([0.05, 0.05, 0.10, 0.80]),
                "resnet50": _StubRunner([0.02, 0.03, 0.05, 0.90]),
            }
        )
        self.assertTrue(svc.is_ready)
        out = svc.predict(Image.new("RGB", (320, 240), color=(90, 90, 90)), alpha=0.4)
        self.assertTrue(out["agreement"])
        self.assertEqual(out["consensus_class"], "Tumor")
        self.assertEqual(out["image_size"], {"width": 320, "height": 240})

        for key in ("mobilenetv2", "resnet50"):
            model_res = out["models"][key]
            self.assertEqual(model_res["predicted_class"], "Tumor")
            self.assertGreaterEqual(model_res["inference_ms"], 0.0)
            for b64_field in ("gradcam_overlay_b64", "gradcam_heatmap_b64"):
                decoded = Image.open(io.BytesIO(base64.b64decode(model_res[b64_field])))
                self.assertEqual(decoded.format, "PNG")
                self.assertEqual(decoded.size, (320, 240))

    def test_predict_disagreement(self) -> None:
        svc = KidneyInferenceService(
            runners={
                "mobilenetv2": _StubRunner([0.85, 0.05, 0.05, 0.05]),  # Cyst
                "resnet50": _StubRunner([0.10, 0.05, 0.80, 0.05]),  # Stone
            }
        )
        out = svc.predict(Image.new("RGB", (64, 64)))
        self.assertFalse(out["agreement"])
        self.assertIsNone(out["consensus_class"])
        self.assertEqual(out["models"]["mobilenetv2"]["predicted_class"], "Cyst")
        self.assertEqual(out["models"]["resnet50"]["predicted_class"], "Stone")


if __name__ == "__main__":
    unittest.main()
