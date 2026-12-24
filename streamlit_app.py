"""Streamlit Community Cloud dashboard — Industrial Hardware UI (Teenage Engineering / Lab Instrument).

Reuses `app.inference.KidneyInferenceService` and `src.gradcam_utils` without altering
any core inference, model loading, or metrics logic.
"""

from __future__ import annotations

import gc
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import numpy as np
import streamlit as st
from PIL import Image

from app.inference import (
    InvalidImageError,
    KidneyInferenceService,
    preprocess_for_model,
    validate_image_bytes,
)
from app.model_hub import ensure_model_weights, resolve_hf_model_repo
from src.config import (
    CLASS_DESCRIPTIONS,
    CLASS_NAMES,
    EDUCATIONAL_DISCLAIMER,
    MODEL_SPECS,
)
from src.gradcam_utils import overlay_gradcam

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
PLOTS_DIR = ARTIFACTS_DIR / "plots"
SAMPLES_DIR = PROJECT_ROOT / "app" / "static" / "samples"

CLASS_STYLE: dict[str, tuple[str, str, str, str]] = {
    # (label_id, bg, text, border)
    "Cyst": ("Kista", "#E5E9F0", "#1C3D5A", "#B8C4D4"),
    "Normal": ("Normal", "#E3ECE6", "#164A32", "#AEC7B6"),
    "Stone": ("Batu", "#EFE6D8", "#6E3B0A", "#D4BE9E"),
    "Tumor": ("Tumor", "#F3E1DF", "#8C1D18", "#D9ADA8"),
}

PLOT_ORDER: list[tuple[str, str]] = [
    ("01_class_distribution.png", "01 // DISTRIBUSI KELAS BERSIH (PASCA-DEDUPLIKASI MD5)"),
    ("03_training_curves.png", "02 // KURVA PELATIHAN & FINE-TUNING (GROUPED SPLIT)"),
    ("04_confusion_matrices.png", "03 // CONFUSION MATRIX DATA UJI (UNSEEN PATIENTS)"),
    ("05_per_class_f1_comparison.png", "04 // PERBANDINGAN RECALL & F1 PER KELAS"),
    ("02_sample_ct_grid.png", "05 // SAMPEL IRISAN CT GINJAL PADA 4 KELAS"),
    ("06_gradcam_comparison.png", "06 // VISUALISASI GRAD-CAM (MOBILENETV2 VS RESNET50)"),
    ("07_misclassified_examples.png", "07 // ANALISIS KASUS KESALAHAN PREDIKSI + GRAD-CAM"),
]


def _fmt_int(value: int) -> str:
    return f"{int(value):,}".replace(",", ".")


def _fmt_pct(value: float, decimals: int = 2) -> str:
    return f"{value * 100:.{decimals}f}%".replace(".", ",")


def _fmt_num(value: float, decimals: int = 1) -> str:
    return f"{value:.{decimals}f}".replace(".", ",")


def _read_secret(key: str) -> str | None:
    try:
        val = st.secrets.get(key)
        return str(val).strip() if val else None
    except Exception:
        return None


def _inject_industrial_hardware_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600;700&family=IBM+Plex+Sans:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600;700&display=swap');

        :root {
          --hw-bg: #E8E7E3;
          --hw-cement: #D9D7D2;
          --hw-panel: #F2F1ED;
          --hw-border: #BDBBB5;
          --hw-border-dark: #9A9891;
          --hw-ink: #1C1C1C;
          --hw-muted: #5A5A58;
          --hw-orange: #FF4B00;
          --hw-orange-dark: #D93F00;
          --hw-ct-screen: #111210;
        }

        html, body, [class*="css"] {
          font-family: 'IBM Plex Sans', -apple-system, BlinkMacSystemFont, sans-serif;
          color: var(--hw-ink);
        }

        /* Warm matte off-white canvas with perforated dot-grid texture */
        .stApp {
          background-color: var(--hw-bg);
          background-image: radial-gradient(rgba(90, 90, 88, 0.24) 1px, transparent 1px);
          background-size: 16px 16px;
        }

        /* Clean up default Streamlit chrome */
        #MainMenu, footer, [data-testid="stToolbar"], [data-testid="stDecoration"] {
          visibility: hidden;
          height: 0;
        }

        .block-container {
          max-width: 1320px;
          padding-top: 1.15rem;
          padding-bottom: 2.2rem;
          padding-left: 1.5rem;
          padding-right: 1.5rem;
        }

        /* Sidebar as tactile hardware control module */
        [data-testid="stSidebar"] {
          background-color: var(--hw-cement) !important;
          border-right: 1px solid var(--hw-border) !important;
        }

        [data-testid="stSidebar"] > div:first-child {
          padding-top: 1.1rem;
          padding-left: 1rem;
          padding-right: 1rem;
        }

        [data-testid="stSidebar"] hr {
          border-color: var(--hw-border);
          margin: 0.75rem 0;
        }

        /* Hardware panel containers */
        [data-testid="stVerticalBlockBorderWrapper"] {
          background-color: var(--hw-panel);
          border: 1px solid var(--hw-border) !important;
          border-radius: 6px !important;
          box-shadow:
            inset 0 1px 0 rgba(255, 255, 255, 0.72),
            0 1px 2px rgba(28, 28, 28, 0.06);
          padding: 0.35rem 0.45rem;
        }

        /* Segmented hardware rocker tabs */
        .stTabs [data-baseweb="tab-list"] {
          gap: 4px;
          background-color: var(--hw-cement);
          padding: 4px;
          border-radius: 6px;
          width: fit-content;
          border: 1px solid var(--hw-border);
          box-shadow: inset 0 1px 2px rgba(28, 28, 28, 0.08);
        }

        .stTabs [data-baseweb="tab"] {
          font-family: 'JetBrains Mono', 'IBM Plex Mono', monospace;
          text-transform: uppercase;
          letter-spacing: 0.06em;
          font-size: 0.75rem;
          font-weight: 600;
          height: 34px;
          padding: 0 14px;
          border-radius: 4px;
          color: var(--hw-muted);
          background-color: transparent;
        }

        .stTabs [aria-selected="true"] {
          background-color: var(--hw-ink) !important;
          color: #F2F1ED !important;
          box-shadow: 0 1px 2px rgba(0, 0, 0, 0.18);
        }

        .stTabs [data-baseweb="tab-highlight"] {
          display: none;
        }

        /* Safety-orange tactile primary hardware button */
        .stButton > button[kind="primary"] {
          font-family: 'JetBrains Mono', 'IBM Plex Mono', monospace;
          text-transform: uppercase;
          letter-spacing: 0.06em;
          font-size: 0.78rem;
          font-weight: 700;
          background-color: var(--hw-orange);
          color: #FFFFFF;
          border: 1px solid #C73A00;
          border-radius: 6px;
          min-height: 42px;
          box-shadow:
            0 2px 0 #B33400,
            inset 0 1px 0 rgba(255, 255, 255, 0.28);
          transition: transform 90ms ease, box-shadow 90ms ease, background-color 120ms ease;
        }

        .stButton > button[kind="primary"]:hover:not(:disabled) {
          background-color: var(--hw-orange-dark);
          border-color: #A63100;
          color: #FFFFFF;
        }

        .stButton > button[kind="primary"]:active:not(:disabled) {
          transform: translateY(2px);
          box-shadow:
            0 0 0 #B33400,
            inset 0 1px 2px rgba(0, 0, 0, 0.22);
        }

        .stButton > button[kind="primary"]:disabled {
          background-color: #C7C5BF;
          border-color: var(--hw-border);
          color: #6B6A66;
          box-shadow: none;
        }

        /* Secondary tactile keycap buttons */
        .stButton > button[kind="secondary"] {
          font-family: 'JetBrains Mono', 'IBM Plex Mono', monospace;
          text-transform: uppercase;
          letter-spacing: 0.05em;
          font-size: 0.72rem;
          font-weight: 600;
          background-color: var(--hw-panel);
          color: var(--hw-ink);
          border: 1px solid var(--hw-border);
          border-radius: 6px;
          box-shadow:
            0 2px 0 var(--hw-border),
            inset 0 1px 0 rgba(255, 255, 255, 0.8);
          transition: transform 90ms ease, box-shadow 90ms ease, border-color 120ms ease;
        }

        .stButton > button[kind="secondary"]:hover:not(:disabled) {
          border-color: var(--hw-ink);
          color: var(--hw-ink);
          background-color: #F7F6F2;
        }

        .stButton > button[kind="secondary"]:active:not(:disabled) {
          transform: translateY(2px);
          box-shadow: 0 0 0 var(--hw-border);
        }

        /* Slider track & thumb safety orange */
        [data-testid="stSlider"] [role="slider"] {
          background-color: var(--hw-orange) !important;
          border: 2px solid #FFFFFF !important;
          box-shadow: 0 1px 3px rgba(0, 0, 0, 0.3) !important;
        }

        /* File uploader recessed bay */
        [data-testid="stFileUploaderDropzone"] {
          background-color: var(--hw-bg);
          border: 1px dashed var(--hw-border-dark);
          border-radius: 6px;
          padding: 0.75rem;
        }

        /* Dataframes clean instrument grid */
        [data-testid="stDataFrame"] {
          border: 1px solid var(--hw-border);
          border-radius: 6px;
          overflow: hidden;
        }

        /* Custom industrial typography & modules */
        .hw-mono {
          font-family: 'JetBrains Mono', 'IBM Plex Mono', ui-monospace, monospace;
          font-variant-numeric: tabular-nums;
        }

        .hw-label {
          font-family: 'JetBrains Mono', 'IBM Plex Mono', monospace;
          font-size: 0.68rem;
          font-weight: 600;
          text-transform: uppercase;
          letter-spacing: 0.06em;
          color: var(--hw-muted);
        }

        .hw-topbar {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 12px;
          background-color: var(--hw-panel);
          border: 1px solid var(--hw-border);
          border-radius: 6px;
          padding: 12px 16px;
          margin-bottom: 14px;
          box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.8), 0 1px 2px rgba(28, 28, 28, 0.05);
        }

        .hw-title {
          font-family: 'JetBrains Mono', 'IBM Plex Mono', monospace;
          font-size: 1.05rem;
          font-weight: 700;
          letter-spacing: 0.04em;
          text-transform: uppercase;
          color: var(--hw-ink);
          margin: 0;
        }

        .hw-sub {
          font-family: 'IBM Plex Sans', sans-serif;
          font-size: 0.78rem;
          color: var(--hw-muted);
          margin: 2px 0 0 0;
        }

        .hw-led-pill {
          display: inline-flex;
          align-items: center;
          gap: 8px;
          padding: 5px 10px;
          border-radius: 4px;
          border: 1px solid var(--hw-border);
          background-color: var(--hw-cement);
          font-family: 'JetBrains Mono', 'IBM Plex Mono', monospace;
          font-size: 0.7rem;
          font-weight: 600;
          text-transform: uppercase;
          letter-spacing: 0.06em;
          color: var(--hw-ink);
        }

        .hw-rank1-wrap {
          border: 2px solid var(--hw-orange);
          border-radius: 6px;
          background-color: #F7F5F0;
          padding: 12px 14px;
          box-shadow: 0 2px 0 rgba(255, 75, 0, 0.14);
        }

        .hw-rank2-wrap {
          border: 1px solid var(--hw-border);
          border-radius: 6px;
          background-color: var(--hw-panel);
          padding: 12px 14px;
        }

        .hw-rank-tag {
          display: inline-flex;
          align-items: center;
          padding: 2px 7px;
          border-radius: 3px;
          font-family: 'JetBrains Mono', 'IBM Plex Mono', monospace;
          font-size: 0.65rem;
          font-weight: 700;
          text-transform: uppercase;
          letter-spacing: 0.06em;
        }

        .hw-rank-tag-1 {
          background-color: var(--hw-orange);
          color: #FFFFFF;
        }

        .hw-rank-tag-2 {
          background-color: var(--hw-cement);
          color: var(--hw-muted);
          border: 1px solid var(--hw-border);
        }

        .hw-kpi-num {
          font-family: 'JetBrains Mono', 'IBM Plex Mono', monospace;
          font-variant-numeric: tabular-nums;
          font-size: 1.55rem;
          font-weight: 700;
          color: var(--hw-ink);
          line-height: 1.15;
        }

        .hw-badge {
          display: inline-flex;
          align-items: center;
          padding: 3px 8px;
          border-radius: 4px;
          font-family: 'JetBrains Mono', 'IBM Plex Mono', monospace;
          font-size: 0.72rem;
          font-weight: 600;
          text-transform: uppercase;
          letter-spacing: 0.04em;
        }

        .hw-prob-row {
          margin-bottom: 8px;
        }

        .hw-prob-head {
          display: flex;
          justify-content: space-between;
          font-size: 0.75rem;
          margin-bottom: 3px;
        }

        .hw-prob-track {
          width: 100%;
          height: 7px;
          border-radius: 2px;
          background-color: var(--hw-cement);
          border: 1px solid var(--hw-border);
          overflow: hidden;
        }

        .hw-prob-bar {
          height: 100%;
        }

        .hw-sidebar-module {
          background-color: var(--hw-panel);
          border: 1px solid var(--hw-border);
          border-radius: 6px;
          padding: 10px 12px;
          margin-bottom: 10px;
          box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.7);
        }

        .hw-footer {
          margin-top: 1.5rem;
          padding: 10px 14px;
          border: 1px solid var(--hw-border);
          border-radius: 6px;
          background-color: var(--hw-cement);
          font-size: 0.74rem;
          color: var(--hw-muted);
          display: flex;
          flex-wrap: wrap;
          justify-content: space-between;
          gap: 8px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Memuat model MobileNetV2 & ResNet50…")
def get_inference_service(
    hf_repo: str | None, hf_token: str | None
) -> tuple[KidneyInferenceService, dict[str, str]]:
    download_errors = ensure_model_weights(
        MODELS_DIR, repo_id=hf_repo, hf_token=hf_token
    )
    service = KidneyInferenceService(models_dir=MODELS_DIR)
    service.load()
    gc.collect()
    return service, download_errors


@st.cache_data(show_spinner=False)
def load_metrics_payload() -> dict[str, Any] | None:
    metrics_path = ARTIFACTS_DIR / "metrics.json"
    if not metrics_path.is_file():
        return None
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def list_sample_files() -> list[tuple[str, str, Path]]:
    if not SAMPLES_DIR.is_dir():
        return []
    lookup = {name.lower(): name for name in CLASS_NAMES}
    items: list[tuple[str, str, Path]] = []
    for path in sorted(SAMPLES_DIR.iterdir()):
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}:
            cls_name = lookup.get(path.stem.split("_")[0].lower(), path.stem)
            items.append((path.stem, cls_name, path))
    return items


def run_cached_inference(
    service: KidneyInferenceService, image: Image.Image
) -> dict[str, Any]:
    """Run both models once and return raw probabilities + 2D heatmaps for instant opacity updates."""
    rgb = image.convert("RGB")
    display_img = rgb.copy()
    display_img.thumbnail((512, 512), Image.Resampling.BILINEAR)

    model_outputs: dict[str, dict[str, Any]] = {}
    for model_key, spec in MODEL_SPECS.items():
        batch = preprocess_for_model(rgb, spec["preprocess_mode"])
        t0 = time.perf_counter()
        raw = service._runners[model_key].predict_and_gradcam(batch)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        probs = np.asarray(raw.probabilities, dtype=np.float32).reshape(-1)
        pred_idx = int(np.argmax(probs))
        pred_class = CLASS_NAMES[pred_idx]
        model_outputs[model_key] = {
            "display_name": spec["display_name"],
            "last_conv_layer": spec["last_conv_layer"],
            "predicted_class": pred_class,
            "confidence": float(probs[pred_idx]),
            "latency_ms": latency_ms,
            "probabilities": {
                cls_name: float(probs[idx]) for idx, cls_name in enumerate(CLASS_NAMES)
            },
            "heatmap": raw.heatmap,
        }

    mob_cls = model_outputs["mobilenetv2"]["predicted_class"]
    res_cls = model_outputs["resnet50"]["predicted_class"]
    return {
        "display_image": display_img,
        "width": rgb.width,
        "height": rgb.height,
        "agreement": mob_cls == res_cls,
        "consensus_class": mob_cls if mob_cls == res_cls else None,
        "models": model_outputs,
    }


def render_sidebar_controls(service: KidneyInferenceService) -> int:
    """Hardware control module sidebar returning Grad-CAM opacity percentage (0-85)."""
    with st.sidebar:
        st.markdown(
            """
            <div style="margin-bottom:10px;">
              <div class="hw-label">UNIT // CTRL-01</div>
              <div class="hw-mono" style="font-size:0.95rem;font-weight:700;color:#1C1C1C;letter-spacing:0.04em;">
                KIDNEY-CT CONSOLE
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        led_hex = "#16A34A" if service.is_ready else "#FF4B00"
        state_txt = "ONLINE · 2/2 MODEL" if service.is_ready else f"STANDBY · {len(service.loaded_models)}/2"
        st.markdown(
            f"""
            <div class="hw-sidebar-module">
              <div class="hw-label" style="margin-bottom:5px;">SYSTEM TELEMETRY</div>
              <div style="display:flex;align-items:center;gap:8px;font-size:0.74rem;font-weight:600;" class="hw-mono">
                <span style="width:8px;height:8px;border-radius:50%;background:{led_hex};display:inline-block;"></span>
                <span>{state_txt}</span>
              </div>
              <div class="hw-mono" style="font-size:0.68rem;color:#5A5A58;margin-top:6px;">
                SPLIT: GROUPED 0% LEAKAGE<br/>
                INPUT: 224×224 LETTERBOX
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="hw-label" style="margin:6px 0 2px 0;">GRAD-CAM ATTENUATOR</div>', unsafe_allow_html=True)
        opacity_pct = st.slider(
            "Opasitas Grad-CAM (%)",
            min_value=0,
            max_value=85,
            value=45,
            step=5,
            label_visibility="collapsed",
        )
        st.markdown(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:center;margin-top:-6px;margin-bottom:8px;">
              <span class="hw-label">0% RAW</span>
              <span class="hw-mono" style="font-size:0.74rem;font-weight:700;color:#FF4B00;">GAIN {opacity_pct}%</span>
              <span class="hw-label">85% MAX</span>
            </div>
            <div style="height:6px;border-radius:2px;border:1px solid #BDBBB5;background:linear-gradient(90deg,#1D4ED8,#10B981,#FACC15,#FF4B00);margin-bottom:8px;"></div>
            """,
            unsafe_allow_html=True,
        )

        st.divider()

        samples = list_sample_files()
        st.markdown('<div class="hw-label" style="margin-bottom:6px;">SAMPLE CARTRIDGES (TEST SPLIT)</div>', unsafe_allow_html=True)
        if samples:
            s_cols = st.columns(2, gap="small")
            for idx, (stem, cls_name, path) in enumerate(samples):
                if s_cols[idx % 2].button(
                    cls_name.upper(),
                    key=f"sb_sample_{stem}",
                    use_container_width=True,
                ):
                    st.session_state["active_bytes"] = path.read_bytes()
                    st.session_state["active_source"] = f"CARTRIDGE // {cls_name.upper()}"
        else:
            st.caption("Tidak ada sampel uji di direktori sampel.")

        st.divider()
        metrics = load_metrics_payload()
        if metrics:
            ds = metrics["dataset"]
            st.markdown(
                f"""
                <div class="hw-sidebar-module">
                  <div class="hw-label" style="margin-bottom:4px;">DATASET SPEC</div>
                  <div class="hw-mono" style="font-size:0.7rem;color:#1C1C1C;line-height:1.55;">
                    CLEAN SLICES : {_fmt_int(ds['total_clean'])}<br/>
                    MD5 REMOVED  : −{_fmt_int(ds['duplicates_removed'])}<br/>
                    TEST SLICES  : {_fmt_int(ds['split_counts']['test'])}
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    return opacity_pct


def render_model_hardware_card(
    model_data: dict[str, Any],
    display_image: Image.Image,
    alpha: float,
    is_rank1: bool,
) -> None:
    pred_cls = model_data["predicted_class"]
    _, bg, fg, border = CLASS_STYLE.get(
        pred_cls, (pred_cls, "#E8E7E3", "#1C1C1C", "#BDBBB5")
    )
    desc = CLASS_DESCRIPTIONS[pred_cls]
    rank_badge = (
        '<span class="hw-rank-tag hw-rank-tag-1">RANK #1 · TOP CONFIDENCE</span>'
        if is_rank1
        else '<span class="hw-rank-tag hw-rank-tag-2">RANK #2 · COMPARISON</span>'
    )
    frame_border = "2px solid #FF4B00" if is_rank1 else "1px solid #BDBBB5"

    with st.container(border=True):
        st.markdown(
            f"""
            <div style="border-top:3px solid {'#FF4B00' if is_rank1 else '#BDBBB5'};padding-top:8px;margin-bottom:8px;">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:6px;">
                {rank_badge}
                <span class="hw-mono" style="font-size:0.72rem;padding:2px 7px;border-radius:3px;background:#D9D7D2;border:1px solid #BDBBB5;color:#1C1C1C;">
                  {_fmt_num(model_data['latency_ms'])} ms
                </span>
              </div>
              <div style="display:flex;justify-content:space-between;align-items:baseline;">
                <span class="hw-mono" style="font-size:0.95rem;font-weight:700;color:#1C1C1C;text-transform:uppercase;">
                  {model_data['display_name']}
                </span>
                <span class="hw-label">LAYER: {model_data['last_conv_layer']}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        blended = (
            display_image
            if alpha <= 0.001
            else overlay_gradcam(
                display_image,
                model_data["heatmap"],
                alpha=alpha,
                unpad_from_square=True,
            )
        )
        st.image(
            blended,
            use_container_width=True,
            caption=f"GRAD-CAM // {model_data['display_name'].upper()} (GAIN {int(round(alpha * 100))}%)",
        )

        st.markdown(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:center;padding:8px 10px;border:{frame_border};border-radius:4px;background:#E8E7E3;margin:8px 0 10px 0;">
              <span class="hw-badge" style="background:{bg};color:{fg};border:1px solid {border};">
                {pred_cls} · {desc['label_id']}
              </span>
              <span class="hw-mono" style="font-size:1.15rem;font-weight:700;color:{'#FF4B00' if is_rank1 else '#1C1C1C'};">
                {_fmt_pct(model_data['confidence'], 1)}
              </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        rows_html = []
        for idx, (cls_name, prob) in enumerate(
            sorted(model_data["probabilities"].items(), key=lambda kv: kv[1], reverse=True)
        ):
            lbl_id = CLASS_STYLE[cls_name][0]
            pct_width = max(0.0, min(100.0, prob * 100.0))
            bar_color = "#FF4B00" if idx == 0 else "#5A5A58"
            rows_html.append(
                f"""
                <div class="hw-prob-row">
                  <div class="hw-prob-head">
                    <span class="hw-mono" style="color:#5A5A58;"><strong style="color:#1C1C1C;">{cls_name.upper()}</strong> ({lbl_id})</span>
                    <span class="hw-mono" style="color:#1C1C1C;font-weight:{'700' if idx == 0 else '500'};">{_fmt_pct(prob, 1)}</span>
                  </div>
                  <div class="hw-prob-track">
                    <div class="hw-prob-bar" style="width:{pct_width:.1f}%;background:{bar_color};"></div>
                  </div>
                </div>
                """
            )
        st.markdown("".join(rows_html), unsafe_allow_html=True)
        st.markdown(
            f'<p style="font-size:0.74rem;color:#5A5A58;border-top:1px solid #D9D7D2;padding-top:8px;margin:8px 0 0 0;line-height:1.45;">{desc["clinical_note"]}</p>',
            unsafe_allow_html=True,
        )


def render_inference_tab(service: KidneyInferenceService, opacity_pct: int) -> None:
    left_col, right_col = st.columns([4, 8], gap="medium")

    with left_col:
        with st.container(border=True):
            st.markdown(
                """
                <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:6px;">
                  <span class="hw-label" style="color:#1C1C1C;">INPUT BAY // CITRA CT</span>
                  <span class="hw-label">JPG/PNG ≤10MB</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

            uploaded = st.file_uploader(
                "Unggah irisan CT ginjal",
                type=["jpg", "jpeg", "png", "bmp"],
                label_visibility="collapsed",
            )
            if uploaded is not None:
                st.session_state["active_bytes"] = uploaded.getvalue()
                st.session_state["active_source"] = f"UPLOAD // {uploaded.name}"

            active_bytes = st.session_state.get("active_bytes")
            active_source = st.session_state.get("active_source")
            if active_bytes:
                try:
                    preview_img = validate_image_bytes(active_bytes)
                    st.image(preview_img, caption=active_source, use_container_width=True)
                except InvalidImageError as exc:
                    st.error(str(exc))
                    active_bytes = None
            else:
                st.markdown(
                    """
                    <div style="background:#E8E7E3;border:1px solid #BDBBB5;border-radius:4px;padding:18px 12px;text-align:center;margin:8px 0;">
                      <div class="hw-label">NO SIGNAL LOADED</div>
                      <div style="font-size:0.76rem;color:#5A5A58;margin-top:4px;">
                        Unggah CT di atas atau pilih <strong>Sample Cartridge</strong> di panel sidebar kiri.
                      </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            run_clicked = st.button(
                "EXECUTE INFERENCE // RUN GRAD-CAM",
                type="primary",
                disabled=(not active_bytes) or (not service.is_ready),
                use_container_width=True,
            )

            if run_clicked and active_bytes:
                try:
                    img = validate_image_bytes(active_bytes)
                    with st.spinner("Menjalankan MobileNetV2, ResNet50 & Grad-CAM…"):
                        st.session_state["last_prediction"] = run_cached_inference(
                            service, img
                        )
                        st.session_state["last_source"] = active_source
                except Exception as exc:
                    st.error(f"Gagal menjalankan inferensi: {exc}")

    with right_col:
        pred = st.session_state.get("last_prediction")

        with st.container(border=True):
            if pred is None:
                st.markdown(
                    """
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                      <span class="hw-rank-tag hw-rank-tag-2">STATUS // IDLE</span>
                      <span class="hw-label">DUAL BACKBONE READY</span>
                    </div>
                    <div class="hw-mono" style="font-size:0.92rem;font-weight:700;color:#1C1C1C;margin-top:6px;">
                      SIAP MEMBANDINGKAN MOBILENETV2 &amp; RESNET50
                    </div>
                    <p style="font-size:0.78rem;color:#5A5A58;margin:4px 0 0 0;">
                      Muat irisan CT atau tekan salah satu cartridge sampel di sidebar, lalu klik <strong>EXECUTE INFERENCE</strong>.
                    </p>
                    """,
                    unsafe_allow_html=True,
                )
            elif pred["agreement"]:
                cls = pred["consensus_class"]
                desc = CLASS_DESCRIPTIONS[cls]
                st.markdown(
                    f"""
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                      <span class="hw-rank-tag hw-rank-tag-1">CONSENSUS // MATCH</span>
                      <span class="hw-mono" style="font-size:0.72rem;color:#5A5A58;">{pred['width']}×{pred['height']}PX</span>
                    </div>
                    <div class="hw-mono" style="font-size:0.95rem;font-weight:700;color:#1C1C1C;margin-top:6px;">
                      SEPAKAT: {cls.upper()} ({desc['label_id']})
                    </div>
                    <p style="font-size:0.78rem;color:#5A5A58;margin:3px 0 0 0;">{desc['visual_cue']}</p>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                m_cls = pred["models"]["mobilenetv2"]["predicted_class"]
                r_cls = pred["models"]["resnet50"]["predicted_class"]
                st.markdown(
                    f"""
                    <div style="display:flex;justify-content:space-between;align-items:center;">
                      <span class="hw-rank-tag hw-rank-tag-1">DIVERGENCE // CHECK XAI</span>
                      <span class="hw-mono" style="font-size:0.72rem;color:#5A5A58;">{pred['width']}×{pred['height']}PX</span>
                    </div>
                    <div class="hw-mono" style="font-size:0.95rem;font-weight:700;color:#1C1C1C;margin-top:6px;">
                      MOBILENETV2 → {m_cls.upper()} &nbsp;|&nbsp; RESNET50 → {r_cls.upper()}
                    </div>
                    <p style="font-size:0.78rem;color:#5A5A58;margin:3px 0 0 0;">
                      Inspeksi peta panas Grad-CAM di bawah untuk meninjau area fokus kedua model.
                    </p>
                    """,
                    unsafe_allow_html=True,
                )

        if pred is None:
            with st.container(border=True):
                st.markdown(
                    """
                    <div style="text-align:center;padding:2.2rem 1rem;">
                      <div class="hw-label">DIAGNOSTIC OUTPUT MONITOR</div>
                      <div class="hw-mono" style="font-size:0.9rem;font-weight:600;color:#1C1C1C;margin-top:6px;">
                        AWAITING CT INPUT SIGNAL
                      </div>
                      <p style="font-size:0.78rem;color:#5A5A58;max-width:460px;margin:6px auto 0 auto;line-height:1.5;">
                        Model dengan kepercayaan tertinggi otomatis disorot sebagai <strong>RANK #1</strong> dengan bingkai safety-orange.
                      </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            alpha = opacity_pct / 100.0
            mob_d = pred["models"]["mobilenetv2"]
            res_d = pred["models"]["resnet50"]
            res_is_rank1 = res_d["confidence"] >= mob_d["confidence"]

            c1, c2 = st.columns(2, gap="medium")
            with c1:
                render_model_hardware_card(
                    res_d if res_is_rank1 else mob_d,
                    pred["display_image"],
                    alpha,
                    is_rank1=True,
                )
            with c2:
                render_model_hardware_card(
                    mob_d if res_is_rank1 else res_d,
                    pred["display_image"],
                    alpha,
                    is_rank1=False,
                )


def render_benchmark_tab() -> None:
    metrics = load_metrics_payload()
    if metrics is None:
        st.info("Berkas `artifacts/metrics.json` belum ditemukan.")
        return

    ds = metrics["dataset"]
    mob = metrics["models"]["mobilenetv2"]
    res = metrics["models"]["resnet50"]
    audit = ds.get("leakage_audit") or {}
    naive = audit.get("naive_split_baseline") or {}
    res_wins = res["macro_f1"] >= mob["macro_f1"]
    winner = res if res_wins else mob
    runner_up = mob if res_wins else res
    f1_delta = (winner["macro_f1"] - runner_up["macro_f1"]) * 100.0

    # Row 1: Rank #1 Highlight Card (Safety Orange Border) + Rank #2 + Leakage Audit
    k1, k2, k3 = st.columns([4.5, 3.5, 4.0], gap="medium")

    with k1:
        st.markdown(
            f"""
            <div class="hw-rank1-wrap">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                <span class="hw-rank-tag hw-rank-tag-1">RANK #1 · TOP MODEL</span>
                <span class="hw-mono" style="font-size:0.72rem;font-weight:700;color:#FF4B00;">
                  +{_fmt_num(f1_delta, 2)}% MACRO-F1
                </span>
              </div>
              <div class="hw-mono" style="font-size:1.05rem;font-weight:700;color:#1C1C1C;text-transform:uppercase;">
                {winner['display_name']}
              </div>
              <div style="display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px;margin-top:10px;">
                <div style="background:#E8E7E3;border:1px solid #BDBBB5;border-radius:4px;padding:8px;">
                  <div class="hw-label">AKURASI</div>
                  <div class="hw-kpi-num" style="font-size:1.25rem;color:#FF4B00;">{_fmt_pct(winner['accuracy'])}</div>
                </div>
                <div style="background:#E8E7E3;border:1px solid #BDBBB5;border-radius:4px;padding:8px;">
                  <div class="hw-label">MACRO-F1</div>
                  <div class="hw-kpi-num" style="font-size:1.25rem;">{_fmt_pct(winner['macro_f1'])}</div>
                </div>
                <div style="background:#E8E7E3;border:1px solid #BDBBB5;border-radius:4px;padding:8px;">
                  <div class="hw-label">ROC-AUC</div>
                  <div class="hw-kpi-num" style="font-size:1.25rem;">{_fmt_num(winner['macro_roc_auc'], 3)}</div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with k2:
        st.markdown(
            f"""
            <div class="hw-rank2-wrap" style="height:100%;">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                <span class="hw-rank-tag hw-rank-tag-2">RANK #2 · LIGHTWEIGHT</span>
                <span class="hw-mono" style="font-size:0.72rem;color:#5A5A58;">{_fmt_num(runner_up['model_size_mb'])} MB</span>
              </div>
              <div class="hw-mono" style="font-size:1.05rem;font-weight:700;color:#1C1C1C;text-transform:uppercase;">
                {runner_up['display_name']}
              </div>
              <div style="display:grid;grid-template-columns:1fr 1fr;gap:8px;margin-top:10px;">
                <div style="background:#E8E7E3;border:1px solid #BDBBB5;border-radius:4px;padding:8px;">
                  <div class="hw-label">AKURASI</div>
                  <div class="hw-kpi-num" style="font-size:1.25rem;">{_fmt_pct(runner_up['accuracy'])}</div>
                </div>
                <div style="background:#E8E7E3;border:1px solid #BDBBB5;border-radius:4px;padding:8px;">
                  <div class="hw-label">ROC-AUC</div>
                  <div class="hw-kpi-num" style="font-size:1.25rem;">{_fmt_num(runner_up['macro_roc_auc'], 3)}</div>
                </div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with k3:
        split = ds["split_counts"]
        naive_res = naive.get("resnet50", {}).get("accuracy")
        audit_line = (
            f"V1 RANDOM (BOCOR): {_fmt_pct(naive_res)} → V2 GROUPED (JUJUR): {_fmt_pct(res['accuracy'])}"
            if naive_res is not None
            else "EVALUASI GROUPED SPLIT"
        )
        st.markdown(
            f"""
            <div class="hw-rank2-wrap" style="height:100%;">
              <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                <span class="hw-label" style="color:#1C1C1C;">LEAKAGE AUDIT // 0% OVERLAP</span>
                <span class="hw-mono" style="font-size:0.68rem;padding:2px 6px;border-radius:3px;background:#D9D7D2;border:1px solid #BDBBB5;">
                  {audit.get('total_patient_groups', 88)} GRUP PASIEN
                </span>
              </div>
              <div class="hw-mono" style="font-size:0.74rem;font-weight:700;color:#FF4B00;margin-bottom:6px;">
                {audit_line}
              </div>
              <div class="hw-mono" style="font-size:0.7rem;color:#5A5A58;line-height:1.5;">
                SPLIT: {_fmt_int(split['train'])} TRN / {_fmt_int(split['val'])} VAL / {_fmt_int(split['test'])} TST<br/>
                MAX SPLIT/GRUP: {audit.get('max_splits_per_group', 1)} · NON-512 OVERLAP: {audit.get('non512_cross_split_overlap', 0)}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)

    # Row 2: Comparison Tables
    t1, t2 = st.columns([7, 5], gap="medium")
    with t1:
        with st.container(border=True):
            st.markdown('<div class="hw-label" style="margin-bottom:6px;color:#1C1C1C;">PERBANDINGAN PERFORMA &amp; EFISIENSI (UNSEEN PATIENTS)</div>', unsafe_allow_html=True)
            st.dataframe(
                [
                    {
                        "Model": m["display_name"],
                        "Akurasi": _fmt_pct(m["accuracy"]),
                        "Macro-F1": _fmt_pct(m["macro_f1"]),
                        "Recall": _fmt_pct(m["macro_recall"]),
                        "ROC-AUC": _fmt_num(m["macro_roc_auc"], 4),
                        "Ukuran": f"{_fmt_num(m['model_size_mb'])} MB",
                        "Latensi": f"{_fmt_num(m['inference_ms_mean'])} ms",
                    }
                    for m in (res, mob)
                ],
                use_container_width=True,
                hide_index=True,
            )

    with t2:
        with st.container(border=True):
            st.markdown(
                f'<div class="hw-label" style="margin-bottom:6px;color:#1C1C1C;">RECALL &amp; F1 PER KELAS (N = {_fmt_int(ds["split_counts"]["test"])})</div>',
                unsafe_allow_html=True,
            )
            st.dataframe(
                [
                    {
                        "Kelas": cls,
                        "Support": mob["per_class"][cls]["support"],
                        "Mob. F1": _fmt_pct(mob["per_class"][cls]["f1"]),
                        "Res. Recall": _fmt_pct(res["per_class"][cls]["recall"]),
                        "Res. F1": _fmt_pct(res["per_class"][cls]["f1"]),
                    }
                    for cls in ds["class_names"]
                ],
                use_container_width=True,
                hide_index=True,
            )

    # Row 3: 7-Plot Hardware Telemetry Gallery
    available_plots = [
        (PLOTS_DIR / fname, title)
        for fname, title in PLOT_ORDER
        if (PLOTS_DIR / fname).is_file()
    ]
    if available_plots:
        st.markdown('<div class="hw-label" style="margin:12px 0 6px 0;color:#1C1C1C;">TELEMETRY ARTIFACTS // 7 GRAFIK EVALUASI &amp; GRAD-CAM</div>', unsafe_allow_html=True)
        row_layouts = [
            (available_plots[0:2], [2, 4]),
            (available_plots[2:4], [3, 3]),
            (available_plots[4:7], [2, 2, 2]),
        ]
        for items, weights in row_layouts:
            if not items:
                continue
            cols = st.columns(weights[: len(items)], gap="medium")
            for col, (p_path, p_title) in zip(cols, items):
                with col:
                    with st.container(border=True):
                        st.markdown(f'<div class="hw-label" style="margin-bottom:6px;">{p_title}</div>', unsafe_allow_html=True)
                        st.image(str(p_path), use_container_width=True)


def main() -> None:
    st.set_page_config(
        page_title="KIDNEY-CT LAB // Industrial XAI Console",
        page_icon="🟠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_industrial_hardware_css()

    hf_repo = resolve_hf_model_repo(_read_secret("HF_MODEL_REPO"))
    hf_token = _read_secret("HF_TOKEN")
    service, download_errors = get_inference_service(hf_repo, hf_token)

    opacity_pct = render_sidebar_controls(service)

    dot_color = "#16A34A" if service.is_ready else "#FF4B00"
    status_label = (
        "MODELS READY · 2/2"
        if service.is_ready
        else f"WEIGHTS STANDBY · {len(service.loaded_models)}/2"
    )

    st.markdown(
        f"""
        <div class="hw-topbar">
          <div>
            <div class="hw-label">UNIT // UAP-ML-7C-HEALTH-10</div>
            <h1 class="hw-title">KIDNEY-CT DIAGNOSTIC INSTRUMENT</h1>
            <p class="hw-sub">Komparasi MobileNetV2 &amp; ResNet50 · Grad-CAM XAI · Evaluasi Patient-Grouped Anti-Leakage</p>
          </div>
          <div class="hw-led-pill">
            <span style="width:8px;height:8px;border-radius:50%;background:{dot_color};display:inline-block;"></span>
            <span>{status_label}</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not service.is_ready:
        details = "; ".join(
            list(download_errors.values()) + list(service.load_errors.values())
        )
        st.warning(
            f"**BOBOT MODEL BELUM TERMUAT.** {details or 'Pastikan models/*.keras tersedia atau atur secret HF_MODEL_REPO di Streamlit Community Cloud.'}"
        )

    tab_inf, tab_eval = st.tabs(["01 // INFERENSI CT", "02 // EVALUASI & GRAFIK"])
    with tab_inf:
        render_inference_tab(service, opacity_pct)
    with tab_eval:
        render_benchmark_tab()

    st.markdown(
        f"""
        <div class="hw-footer">
          <span><strong>DISCLAIMER:</strong> {EDUCATIONAL_DISCLAIMER}</span>
          <span class="hw-mono">CT KIDNEY DATASET · MOBILENETV2 &amp; RESNET50</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
