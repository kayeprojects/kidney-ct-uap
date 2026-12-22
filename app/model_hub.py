"""Download trained `.keras` weights from a free HuggingFace Model Repo when missing locally."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from src.config import MODEL_SPECS


def resolve_hf_model_repo(secrets_repo: str | None = None) -> str | None:
    """Return configured HuggingFace model repo ID (e.g. 'username/kidney-ct-uap-models')."""
    candidate = (secrets_repo or os.environ.get("HF_MODEL_REPO") or "").strip()
    return candidate or None


def ensure_model_weights(
    models_dir: Path,
    repo_id: str | None = None,
    hf_token: str | None = None,
) -> dict[str, str]:
    """Ensure all `.keras` files in MODEL_SPECS exist in `models_dir`.

    Returns a dict of `{model_key: error_message}` for any model that could not be fetched.
    """
    models_dir.mkdir(parents=True, exist_ok=True)
    missing = [
        (key, spec["filename"])
        for key, spec in MODEL_SPECS.items()
        if not (models_dir / spec["filename"]).is_file()
    ]
    if not missing:
        return {}

    resolved_repo = resolve_hf_model_repo(repo_id)
    if not resolved_repo:
        return {
            key: (
                f"Bobot {fname} tidak ditemukan di models/. "
                "Atur secret HF_MODEL_REPO di Streamlit Cloud (repo Model HuggingFace gratis)."
            )
            for key, fname in missing
        }

    errors: dict[str, str] = {}
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover
        return {
            key: f"huggingface-hub belum terpasang untuk mengunduh {fname}: {exc}"
            for key, fname in missing
        }

    token = (hf_token or os.environ.get("HF_TOKEN") or "").strip() or None
    for key, fname in missing:
        target = models_dir / fname
        try:
            cached_path = Path(
                hf_hub_download(
                    repo_id=resolved_repo,
                    filename=fname,
                    repo_type="model",
                    token=token,
                )
            )
            shutil.copy2(cached_path, target)
        except Exception as exc:
            errors[key] = f"Gagal mengunduh {fname} dari {resolved_repo}: {exc}"
    return errors
