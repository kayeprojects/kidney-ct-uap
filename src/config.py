"""Shared constants and model specifications for Kidney CT classification."""

from __future__ import annotations

# Alphabetical order matches Keras image_dataset_from_directory / sorted folder labels.
CLASS_NAMES: tuple[str, ...] = ("Cyst", "Normal", "Stone", "Tumor")

CLASS_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "Cyst": {
        "label_id": "Kista Ginjal",
        "visual_cue": "Round, well-circumscribed fluid-filled hypodense sac.",
        "clinical_note": "Commonly benign; requires radiological confirmation for complex septations.",
    },
    "Normal": {
        "label_id": "Ginjal Normal",
        "visual_cue": "Uniform renal parenchyma without focal masses or calculi.",
        "clinical_note": "No overt cystic, stone, or neoplastic lesion detected in slice.",
    },
    "Stone": {
        "label_id": "Batu Ginjal (Nefrolitiasis)",
        "visual_cue": "Sharp, high-attenuation (bright) focus within the renal collecting system.",
        "clinical_note": "High clinical recall is critical to prevent urinary obstruction.",
    },
    "Tumor": {
        "label_id": "Tumor Ginjal",
        "visual_cue": "Irregular, heterogeneous soft-tissue mass distorting renal contour.",
        "clinical_note": "Highest false-negative risk; educational prototype only — not for diagnosis.",
    },
}

IMAGE_SIZE: tuple[int, int] = (224, 224)
RANDOM_SEED: int = 42
SPLIT_RATIOS: tuple[float, float, float] = (0.70, 0.15, 0.15)

KAGGLE_DATASET_SLUG: str = "nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone"

MODEL_SPECS: dict[str, dict[str, str]] = {
    "mobilenetv2": {
        "display_name": "MobileNetV2",
        "last_conv_layer": "out_relu",
        "filename": "mobilenetv2_kidney_ct.keras",
        "preprocess_mode": "mobilenet_v2",
    },
    "resnet50": {
        "display_name": "ResNet50",
        "last_conv_layer": "conv5_block3_out",
        "filename": "resnet50_kidney_ct.keras",
        "preprocess_mode": "resnet50",
    },
}

EDUCATIONAL_DISCLAIMER: str = (
    "Educational ML prototype for UAP Machine Learning (Class C #10). "
    "Predictions and Grad-CAM overlays are not medical advice or clinical diagnosis."
)
