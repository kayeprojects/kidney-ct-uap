"""Shared constants and model specifications for Kidney CT classification."""

from __future__ import annotations

# Alphabetical order matches Keras image_dataset_from_directory / sorted folder labels.
CLASS_NAMES: tuple[str, ...] = ("Cyst", "Normal", "Stone", "Tumor")

CLASS_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "Cyst": {
        "label_id": "Kista Ginjal",
        "visual_cue": "Kantung berisi cairan hipodens berbentuk bulat dengan batas tegas.",
        "clinical_note": "Umumnya jinak; tetap memerlukan konfirmasi radiologis bila terdapat septasi kompleks.",
    },
    "Normal": {
        "label_id": "Ginjal Normal",
        "visual_cue": "Parenkim ginjal tampak seragam tanpa massa fokal maupun kalkuli.",
        "clinical_note": "Tidak terdeteksi lesi kistik, batu ginjal, maupun massa neoplastik pada irisan ini.",
    },
    "Stone": {
        "label_id": "Batu Ginjal (Nefrolitiasis)",
        "visual_cue": "Fokus hiperdens (terang tajam) di dalam sistem pengumpul ginjal.",
        "clinical_note": "Sensitivitas (recall) tinggi penting untuk mencegah obstruksi saluran kemih.",
    },
    "Tumor": {
        "label_id": "Tumor Ginjal",
        "visual_cue": "Massa jaringan lunak heterogen tidak beraturan yang mengubah kontur ginjal.",
        "clinical_note": "Risiko false-negative paling kritis; prototipe edukasi semata — bukan diagnosis klinis.",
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
    "Prototipe edukasi UAP Machine Learning (Kelas C #10). "
    "Prediksi dan peta panas Grad-CAM bukan merupakan saran medis maupun diagnosis klinis."
)
