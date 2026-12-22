"""FastAPI application for Kidney CT Scan classification with Grad-CAM XAI."""

from __future__ import annotations

import json
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.inference import (
    InvalidImageError,
    KidneyInferenceService,
    ModelsUnavailableError,
    validate_image_bytes,
)
from src.config import CLASS_NAMES, EDUCATIONAL_DISCLAIMER

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_ALLOWED_SAMPLE_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
_SAMPLE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")

_PLOT_TITLES: dict[str, str] = {
    "01_class_distribution.png": "Distribusi Kelas Bersih (Pasca-Deduplikasi MD5)",
    "02_sample_ct_grid.png": "Sampel Irisan CT Ginjal pada 4 Kelas",
    "03_training_curves.png": "Kurva Pelatihan & Fine-Tuning Dua Tahap",
    "04_confusion_matrices.png": "Perbandingan Confusion Matrix Data Uji",
    "05_per_class_f1_comparison.png": "Perbandingan Recall & F1 Per Kelas",
    "06_gradcam_comparison.png": "Perbandingan Visual Grad-CAM (MobileNetV2 vs ResNet50)",
    "07_misclassified_examples.png": "Analisis Kasus Kesalahan Prediksi + Grad-CAM",
}


def _discover_samples(samples_dir: Path) -> list[dict[str, str]]:
    if not samples_dir.is_dir():
        return []
    class_lookup = {name.lower(): name for name in CLASS_NAMES}
    samples: list[dict[str, str]] = []
    for path in sorted(samples_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in _ALLOWED_SAMPLE_EXTS:
            continue
        stem = path.stem
        prefix = stem.split("_")[0].lower()
        label = class_lookup.get(prefix, stem.replace("_", " ").title())
        samples.append(
            {
                "id": stem,
                "label": label,
                "filename": path.name,
                "url": f"/static/samples/{path.name}",
            }
        )
    return samples


def _discover_plots(plots_dir: Path) -> list[dict[str, str]]:
    if not plots_dir.is_dir():
        return []
    plots: list[dict[str, str]] = []
    for path in sorted(plots_dir.glob("*.png")):
        plots.append(
            {
                "filename": path.name,
                "title": _PLOT_TITLES.get(
                    path.name, path.stem.replace("_", " ").title()
                ),
                "url": f"/plots/{path.name}",
            }
        )
    return plots


def _resolve_sample_file(samples_dir: Path, sample_id: str) -> Path:
    if not _SAMPLE_ID_RE.match(sample_id):
        raise HTTPException(status_code=400, detail="Invalid sample_id format.")
    for ext in _ALLOWED_SAMPLE_EXTS:
        candidate = samples_dir / f"{sample_id}{ext}"
        if candidate.is_file():
            return candidate
    raise HTTPException(
        status_code=404, detail=f"Sample preset '{sample_id}' not found."
    )


def create_app(
    service: KidneyInferenceService | None = None,
    artifacts_dir: Path | None = None,
    samples_dir: Path | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application (dependency-injectable for tests)."""
    resolved_static = static_dir or (PROJECT_ROOT / "app" / "static")
    resolved_samples = samples_dir or (resolved_static / "samples")
    resolved_artifacts = artifacts_dir or (PROJECT_ROOT / "artifacts")
    resolved_plots = resolved_artifacts / "plots"

    resolved_static.mkdir(parents=True, exist_ok=True)
    resolved_samples.mkdir(parents=True, exist_ok=True)
    resolved_plots.mkdir(parents=True, exist_ok=True)

    inference_service = service or KidneyInferenceService()
    auto_load = service is None

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        if auto_load:
            inference_service.load()
        yield

    application = FastAPI(
        title="Kidney CT Scan Classification API",
        description=(
            "Web-Based Kidney CT Scan Classification (Cyst, Normal, Stone, Tumor) "
            "comparing MobileNetV2 and ResNet50 with Grad-CAM Explainability."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    application.mount("/static", StaticFiles(directory=str(resolved_static)), name="static")
    application.mount("/plots", StaticFiles(directory=str(resolved_plots)), name="plots")

    @application.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        index_file = resolved_static / "index.html"
        if not index_file.is_file():
            raise HTTPException(status_code=404, detail="Frontend index.html missing.")
        return FileResponse(index_file)

    @application.get("/api/health")
    async def health() -> dict[str, Any]:
        return inference_service.health_status()

    @application.get("/api/samples")
    async def list_samples() -> dict[str, Any]:
        samples = _discover_samples(resolved_samples)
        return {"count": len(samples), "samples": samples}

    @application.get("/api/metrics")
    async def get_metrics() -> dict[str, Any]:
        metrics_path = resolved_artifacts / "metrics.json"
        plots = _discover_plots(resolved_plots)
        if not metrics_path.is_file():
            return {
                "available": False,
                "message": (
                    "Evaluation metrics not found yet. Run the Colab training notebook "
                    "and extract kidney_ct_artifacts.zip into the project root."
                ),
                "plots": plots,
                "disclaimer": EDUCATIONAL_DISCLAIMER,
            }
        try:
            payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise HTTPException(
                status_code=500, detail=f"Failed to parse metrics.json: {exc}"
            ) from exc

        return {
            "available": True,
            **payload,
            "plots": plots,
            "disclaimer": EDUCATIONAL_DISCLAIMER,
        }

    @application.post("/api/predict")
    async def predict(
        file: UploadFile | None = File(default=None),
        sample_id: str | None = Form(default=None),
        alpha: float = Form(default=0.4),
    ) -> dict[str, Any]:
        if not 0.0 <= alpha <= 1.0:
            raise HTTPException(
                status_code=400, detail="alpha must be between 0.0 and 1.0."
            )

        if file is not None and file.filename:
            raw_bytes = await file.read()
            source = f"upload:{Path(file.filename).name}"
        elif sample_id:
            sample_path = _resolve_sample_file(resolved_samples, sample_id.strip())
            raw_bytes = sample_path.read_bytes()
            source = f"sample:{sample_id.strip()}"
        else:
            raise HTTPException(
                status_code=400,
                detail="Provide either an uploaded CT image file or a sample_id.",
            )

        try:
            image = validate_image_bytes(raw_bytes)
            result = inference_service.predict(image, alpha=alpha)
        except InvalidImageError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ModelsUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        return {"source": source, **result}

    return application


app = create_app()
