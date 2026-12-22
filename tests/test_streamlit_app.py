"""Tests for HuggingFace model hub weight loader and Streamlit Cloud entrypoint."""

from __future__ import annotations

import ast
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from app.inference import KidneyInferenceService, RawModelOutput
from app.model_hub import ensure_model_weights, resolve_hf_model_repo
from src.config import MODEL_SPECS

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _StubRunner:
    def __init__(self, probs: list[float]) -> None:
        self._probs = np.array(probs, dtype=np.float32)

    def predict_and_gradcam(self, preprocessed_batch: np.ndarray) -> RawModelOutput:
        return RawModelOutput(
            probabilities=self._probs,
            heatmap=np.linspace(0.0, 1.0, 49, dtype=np.float32).reshape(7, 7),
        )


class TestModelHubAndStreamlitApp(unittest.TestCase):
    def test_resolve_hf_model_repo_precedence(self) -> None:
        with patch.dict(os.environ, {"HF_MODEL_REPO": "env_user/repo"}, clear=False):
            self.assertEqual(resolve_hf_model_repo(None), "env_user/repo")
            self.assertEqual(resolve_hf_model_repo("secret_user/repo"), "secret_user/repo")
        with patch.dict(os.environ, {}, clear=True):
            self.assertIsNone(resolve_hf_model_repo(None))

    def test_ensure_model_weights_skips_when_present(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for spec in MODEL_SPECS.values():
                (tmp_dir / spec["filename"]).write_bytes(b"stub")
            errors = ensure_model_weights(tmp_dir, repo_id=None)
            self.assertEqual(errors, {})

    def test_ensure_model_weights_reports_missing_repo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            with patch.dict(os.environ, {}, clear=True):
                errors = ensure_model_weights(Path(tmp), repo_id=None)
            self.assertEqual(set(errors.keys()), set(MODEL_SPECS.keys()))

    def test_streamlit_app_parses_and_cached_inference_works(self) -> None:
        app_path = PROJECT_ROOT / "streamlit_app.py"
        ast.parse(app_path.read_text(encoding="utf-8"))

        import streamlit_app

        svc = KidneyInferenceService(
            runners={
                "mobilenetv2": _StubRunner([0.05, 0.85, 0.05, 0.05]),
                "resnet50": _StubRunner([0.02, 0.92, 0.03, 0.03]),
            }
        )
        out = streamlit_app.run_cached_inference(svc, Image.new("RGB", (96, 96)))
        self.assertTrue(out["agreement"])
        self.assertEqual(out["consensus_class"], "Normal")
        self.assertEqual(out["models"]["mobilenetv2"]["heatmap"].shape, (7, 7))
        self.assertEqual(out["models"]["resnet50"]["heatmap"].shape, (7, 7))


if __name__ == "__main__":
    unittest.main()
