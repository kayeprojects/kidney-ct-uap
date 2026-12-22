"""FastAPI endpoint tests using TestClient and injected stub runners."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from app.inference import KidneyInferenceService, RawModelOutput
from app.main import PROJECT_ROOT, create_app


class _StubRunner:
    def __init__(self, probs: list[float]) -> None:
        self._probs = np.array(probs, dtype=np.float32)

    def predict_and_gradcam(self, preprocessed_batch: np.ndarray) -> RawModelOutput:
        return RawModelOutput(
            probabilities=self._probs,
            heatmap=np.linspace(0.0, 1.0, 49, dtype=np.float32).reshape(7, 7),
        )


def _png_bytes(size: tuple[int, int] = (96, 96)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color=(70, 70, 70)).save(buf, format="PNG")
    return buf.getvalue()


class TestFastApiEndpoints(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.artifacts_dir = self.tmp_path / "artifacts"
        self.plots_dir = self.artifacts_dir / "plots"
        self.samples_dir = self.tmp_path / "samples"
        self.plots_dir.mkdir(parents=True)
        self.samples_dir.mkdir(parents=True)

        # Create one sample image and one dummy plot
        Image.new("RGB", (80, 80), color=(110, 110, 110)).save(
            self.samples_dir / "stone_sample.jpg", format="JPEG"
        )
        Image.new("RGB", (64, 64), color=(255, 255, 255)).save(
            self.plots_dir / "01_class_distribution.png", format="PNG"
        )

        self.ready_service = KidneyInferenceService(
            runners={
                "mobilenetv2": _StubRunner([0.05, 0.05, 0.85, 0.05]),
                "resnet50": _StubRunner([0.03, 0.02, 0.90, 0.05]),
            }
        )
        self.app = create_app(
            service=self.ready_service,
            artifacts_dir=self.artifacts_dir,
            samples_dir=self.samples_dir,
            static_dir=PROJECT_ROOT / "app" / "static",
        )
        self.client = TestClient(self.app)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_index_serves_html(self) -> None:
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("KidneyCT", resp.text)

    def test_health_ready(self) -> None:
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["models_loaded"])
        self.assertEqual(body["class_names"], ["Cyst", "Normal", "Stone", "Tumor"])

    def test_samples_discovery(self) -> None:
        resp = self.client.get("/api/samples")
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["count"], 1)
        self.assertEqual(body["samples"][0]["id"], "stone_sample")
        self.assertEqual(body["samples"][0]["label"], "Stone")

    def test_metrics_missing_then_present(self) -> None:
        resp_missing = self.client.get("/api/metrics")
        self.assertEqual(resp_missing.status_code, 200)
        self.assertFalse(resp_missing.json()["available"])
        self.assertEqual(len(resp_missing.json()["plots"]), 1)

        sample_metrics = {
            "dataset": {"total_raw": 12446, "total_clean": 12000},
            "models": {"mobilenetv2": {"accuracy": 0.97}},
        }
        (self.artifacts_dir / "metrics.json").write_text(
            json.dumps(sample_metrics), encoding="utf-8"
        )
        resp_ok = self.client.get("/api/metrics")
        self.assertEqual(resp_ok.status_code, 200)
        body = resp_ok.json()
        self.assertTrue(body["available"])
        self.assertEqual(body["dataset"]["total_raw"], 12446)

    def test_predict_via_file_upload(self) -> None:
        resp = self.client.post(
            "/api/predict",
            files={"file": ("ct_slice.png", _png_bytes(), "image/png")},
            data={"alpha": "0.5"},
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["source"], "upload:ct_slice.png")
        self.assertTrue(body["agreement"])
        self.assertEqual(body["consensus_class"], "Stone")
        self.assertIn("gradcam_heatmap_b64", body["models"]["mobilenetv2"])

    def test_predict_via_sample_id(self) -> None:
        resp = self.client.post("/api/predict", data={"sample_id": "stone_sample"})
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["source"], "sample:stone_sample")

    def test_predict_error_cases(self) -> None:
        # Neither file nor sample_id
        self.assertEqual(self.client.post("/api/predict").status_code, 400)
        # Invalid alpha
        self.assertEqual(
            self.client.post(
                "/api/predict", data={"sample_id": "stone_sample", "alpha": "1.5"}
            ).status_code,
            400,
        )
        # Path traversal rejected
        self.assertEqual(
            self.client.post("/api/predict", data={"sample_id": "../secret"}).status_code,
            400,
        )
        # Non-existent sample
        self.assertEqual(
            self.client.post("/api/predict", data={"sample_id": "does_not_exist"}).status_code,
            404,
        )
        # Corrupt file bytes
        self.assertEqual(
            self.client.post(
                "/api/predict",
                files={"file": ("bad.png", b"not-a-valid-png", "image/png")},
            ).status_code,
            400,
        )

    def test_predict_returns_503_when_models_missing(self) -> None:
        degraded_service = KidneyInferenceService(models_dir=self.tmp_path / "empty_models")
        degraded_app = create_app(
            service=degraded_service,
            artifacts_dir=self.artifacts_dir,
            samples_dir=self.samples_dir,
            static_dir=PROJECT_ROOT / "app" / "static",
        )
        client = TestClient(degraded_app)
        self.assertEqual(client.get("/api/health").json()["status"], "degraded")
        resp = client.post("/api/predict", data={"sample_id": "stone_sample"})
        self.assertEqual(resp.status_code, 503)


if __name__ == "__main__":
    unittest.main()
