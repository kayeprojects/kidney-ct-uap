"""Phase 1 unit tests (stdlib unittest + numpy/PIL/matplotlib, no TensorFlow required)."""

from __future__ import annotations

import ast
import base64
import io
import json
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from src.config import (
    CLASS_DESCRIPTIONS,
    CLASS_NAMES,
    IMAGE_SIZE,
    KAGGLE_DATASET_SLUG,
    MODEL_SPECS,
    RANDOM_SEED,
    SPLIT_RATIOS,
)
from src.gradcam_utils import image_to_base64_png, normalize_heatmap, overlay_gradcam

PROJECT_ROOT = Path(__file__).resolve().parent.parent
NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "01_train_evaluate_kidney_ct.ipynb"


class TestConfig(unittest.TestCase):
    def test_class_names_sorted_and_complete(self) -> None:
        self.assertEqual(CLASS_NAMES, ("Cyst", "Normal", "Stone", "Tumor"))
        self.assertEqual(list(CLASS_NAMES), sorted(CLASS_NAMES))
        self.assertEqual(set(CLASS_DESCRIPTIONS.keys()), set(CLASS_NAMES))

    def test_image_size_and_splits(self) -> None:
        self.assertEqual(IMAGE_SIZE, (224, 224))
        self.assertEqual(RANDOM_SEED, 42)
        self.assertAlmostEqual(sum(SPLIT_RATIOS), 1.0, places=6)
        self.assertEqual(
            KAGGLE_DATASET_SLUG,
            "nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone",
        )

    def test_model_specs(self) -> None:
        self.assertIn("mobilenetv2", MODEL_SPECS)
        self.assertIn("resnet50", MODEL_SPECS)
        self.assertEqual(MODEL_SPECS["mobilenetv2"]["last_conv_layer"], "out_relu")
        self.assertEqual(MODEL_SPECS["resnet50"]["last_conv_layer"], "conv5_block3_out")


class TestGradcamUtils(unittest.TestCase):
    def test_normalize_heatmap_relu_and_range(self) -> None:
        raw = np.array([[-5.0, 0.0], [2.0, 10.0]], dtype=np.float32)
        norm = normalize_heatmap(raw)
        self.assertEqual(norm.shape, (2, 2))
        self.assertTrue(np.isfinite(norm).all())
        self.assertAlmostEqual(float(norm.min()), 0.0, places=5)
        self.assertAlmostEqual(float(norm.max()), 1.0, places=5)
        self.assertEqual(float(norm[0, 0]), 0.0)

    def test_normalize_heatmap_all_zeros_or_negative(self) -> None:
        zeros = np.zeros((7, 7), dtype=np.float32)
        negatives = np.full((7, 7), -3.0, dtype=np.float32)
        for arr in (zeros, negatives):
            norm = normalize_heatmap(arr)
            self.assertTrue(np.isfinite(norm).all())
            self.assertTrue(np.allclose(norm, 0.0))

    def test_overlay_gradcam_rgb_and_grayscale_nonsquare(self) -> None:
        heatmap = np.linspace(-1.0, 5.0, 49, dtype=np.float32).reshape(7, 7)

        rgb_img = Image.new("RGB", (320, 200), color=(40, 80, 120))
        out_rgb = overlay_gradcam(rgb_img, heatmap, alpha=0.4)
        self.assertEqual(out_rgb.mode, "RGB")
        self.assertEqual(out_rgb.size, (320, 200))

        gray_img = Image.new("L", (180, 240), color=128)
        out_gray = overlay_gradcam(gray_img, heatmap, alpha=0.4)
        self.assertEqual(out_gray.mode, "RGB")
        self.assertEqual(out_gray.size, (180, 240))

    def test_overlay_gradcam_invalid_alpha_raises(self) -> None:
        img = Image.new("RGB", (64, 64))
        heatmap = np.ones((7, 7), dtype=np.float32)
        with self.assertRaises(ValueError):
            overlay_gradcam(img, heatmap, alpha=1.5)

    def test_image_to_base64_png_roundtrip(self) -> None:
        img = Image.new("RGB", (32, 24), color=(12, 34, 56))
        encoded = image_to_base64_png(img)
        decoded = Image.open(io.BytesIO(base64.b64decode(encoded)))
        self.assertEqual(decoded.format, "PNG")
        self.assertEqual(decoded.size, (32, 24))


class TestColabNotebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
        cls.code_cells = [
            "".join(c["source"])
            for c in cls.nb["cells"]
            if c.get("cell_type") == "code"
        ]
        cls.full_code = "\n\n".join(cls.code_cells)

    def test_valid_nbformat_and_nonempty_cells(self) -> None:
        self.assertEqual(self.nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(self.nb.get("cells", [])), 10)
        self.assertGreaterEqual(len(self.code_cells), 8)
        for idx, src in enumerate(self.code_cells):
            self.assertTrue(src.strip(), f"Code cell {idx} is empty")

    def test_all_code_cells_parse_as_valid_python(self) -> None:
        for idx, src in enumerate(self.code_cells):
            try:
                ast.parse(src)
            except SyntaxError as exc:
                self.fail(f"SyntaxError in code cell {idx}: {exc}")

    def test_required_engineering_invariants(self) -> None:
        self.assertIn("include_optimizer=False", self.full_code)
        self.assertIn("safe_mode=True", self.full_code)
        self.assertIn("BatchNormalization", self.full_code)
        self.assertIn("compute_class_weight", self.full_code)
        self.assertIn("group_to_split", self.full_code)
        self.assertIn("max_splits_per_group == 1", self.full_code)
        self.assertIn("resize_with_pad", self.full_code)
        self.assertIn("label_smoothing", self.full_code)
        self.assertIn("RandomTranslation", self.full_code)
        self.assertIn("out_relu", self.full_code)
        self.assertIn("conv5_block3_out", self.full_code)
        for cls_name in CLASS_NAMES:
            self.assertIn(cls_name, self.full_code)

        # Ensure Keras Lambda layer is never used inside saved models
        self.assertNotIn("layers.Lambda", self.full_code)
        self.assertNotIn("keras.layers.Lambda", self.full_code)

        # Regression guard: IDX_PATTERN in notebook must parse '(1362)' -> 1362
        import re as _re

        match_line = [
            line for line in self.full_code.splitlines() if "IDX_PATTERN =" in line
        ]
        self.assertEqual(len(match_line), 1)
        ns: dict = {"re": _re}
        exec(match_line[0], ns)
        m = ns["IDX_PATTERN"].search("Tumor- (1362).jpg")
        self.assertIsNotNone(m)
        self.assertEqual(int(m.group(1)), 1362)


if __name__ == "__main__":
    unittest.main()
