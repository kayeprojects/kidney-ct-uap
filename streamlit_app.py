"""Streamlit Community Cloud dashboard — Scientific Minimalism + Bento (Bahasa Indonesia).

Reuses `app.inference.KidneyInferenceService` and `src.gradcam_utils` as the single
source of truth for MobileNetV2 & ResNet50 inference and Grad-CAM explainability.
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
    "Cyst": ("Kista", "#EFF6FF", "#1E40AF", "#BFDBFE"),
    "Normal": ("Normal", "#ECFDF5", "#065F46", "#A7F3D0"),
    "Stone": ("Batu", "#FFFBEB", "#92400E", "#FDE68A"),
    "Tumor": ("Tumor", "#FFF1F2", "#9F1239", "#FECDD3"),
}

PLOT_ORDER: list[tuple[str, str]] = [
    ("01_class_distribution.png", "Distribusi Kelas Bersih (Pasca-Deduplikasi MD5)"),
    ("03_training_curves.png", "Kurva Pelatihan & Fine-Tuning Dua Tahap"),
    ("04_confusion_matrices.png", "Perbandingan Confusion Matrix Data Uji"),
    ("05_per_class_f1_comparison.png", "Perbandingan Recall & F1 Per Kelas"),
    ("02_sample_ct_grid.png", "Sampel Irisan CT Ginjal pada 4 Kelas"),
    ("06_gradcam_comparison.png", "Perbandingan Visual Grad-CAM (MobileNetV2 vs ResNet50)"),
    ("07_misclassified_examples.png", "Analisis Kasus Kesalahan Prediksi + Grad-CAM"),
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


def _inject_scientific_bento_css() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500;600&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

        :root {
          --canvas: #F5F7FA;
          --surface: #FFFFFF;
          --hairline: #E2E8F0;
          --ink: #0F172A;
          --muted: #475569;
          --accent: #0F4C81;
        }

        html, body, [class*="css"] {
          font-family: 'IBM Plex Sans', system-ui, -apple-system, sans-serif;
          color: var(--ink);
        }

        .stApp {
          background-color: var(--canvas);
        }

        #MainMenu, footer, [data-testid="stToolbar"] {
          visibility: hidden;
        }

        .block-container {
          max-width: 1280px;
          padding-top: 1.5rem;
          padding-bottom: 2.5rem;
        }

        /* Crisp Scientific Bento Containers */
        [data-testid="stVerticalBlockBorderWrapper"] {
          background-color: var(--surface);
          border: 1px solid var(--hairline) !important;
          border-radius: 16px !important;
          box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
          padding: 0.25rem 0.35rem;
        }

        /* Tabs styling */
        .stTabs [data-baseweb="tab-list"] {
          gap: 6px;
          background-color: #E2E8F0;
          padding: 4px;
          border-radius: 12px;
          width: fit-content;
          border: 1px solid #CBD5E1;
        }

        .stTabs [data-baseweb="tab"] {
          height: 36px;
          padding: 0 16px;
          border-radius: 9px;
          font-size: 0.875rem;
          font-weight: 500;
          color: var(--muted);
          background-color: transparent;
        }

        .stTabs [aria-selected="true"] {
          background-color: #FFFFFF !important;
          color: var(--ink) !important;
          font-weight: 600;
          box-shadow: 0 1px 2px rgba(15, 23, 42, 0.06);
        }

        .stTabs [data-baseweb="tab-highlight"] {
          display: none;
        }

        /* Primary buttons */
        .stButton > button[kind="primary"] {
          background-color: var(--accent);
          border: 1px solid var(--accent);
          border-radius: 10px;
          font-weight: 600;
          min-height: 44px;
          transition: transform 150ms cubic-bezier(0.23, 1, 0.32, 1), background-color 150ms ease;
        }

        .stButton > button[kind="primary"]:hover {
          background-color: #0B3A63;
          border-color: #0B3A63;
        }

        .stButton > button {
          border-radius: 10px;
          border-color: var(--hairline);
          transition: transform 150ms cubic-bezier(0.23, 1, 0.32, 1), border-color 150ms ease;
        }

        .stButton > button:active {
          transform: scale(0.98);
        }

        .sci-header {
          display: flex;
          flex-wrap: wrap;
          align-items: center;
          justify-content: space-between;
          gap: 12px;
          padding-bottom: 14px;
          margin-bottom: 14px;
          border-bottom: 1px solid var(--hairline);
        }

        .sci-title {
          font-size: 1.25rem;
          font-weight: 700;
          letter-spacing: -0.02em;
          color: var(--ink);
          margin: 0;
        }

        .sci-subtitle {
          font-size: 0.82rem;
          color: var(--muted);
          margin: 2px 0 0 0;
        }

        .sci-pill {
          display: inline-flex;
          align-items: center;
          gap: 7px;
          padding: 5px 12px;
          border-radius: 999px;
          font-size: 0.78rem;
          font-weight: 600;
          border: 1px solid var(--hairline);
          background: #FFFFFF;
          color: var(--muted);
        }

        .sci-mono {
          font-family: 'IBM Plex Mono', ui-monospace, monospace;
          font-variant-numeric: tabular-nums;
        }

        .sci-kpi-val {
          font-family: 'IBM Plex Mono', ui-monospace, monospace;
          font-variant-numeric: tabular-nums;
          font-size: 1.65rem;
          font-weight: 600;
          color: var(--ink);
          line-height: 1.2;
        }

        .sci-badge {
          display: inline-flex;
          align-items: center;
          padding: 3px 10px;
          border-radius: 8px;
          font-size: 0.78rem;
          font-weight: 600;
        }

        .sci-prob-row {
          margin-bottom: 8px;
        }

        .sci-prob-head {
          display: flex;
          justify-content: space-between;
          font-size: 0.78rem;
          margin-bottom: 3px;
        }

        .sci-prob-track {
          width: 100%;
          height: 6px;
          border-radius: 999px;
          background: #F1F5F9;
          overflow: hidden;
        }

        .sci-prob-bar {
          height: 100%;
          border-radius: 999px;
        }

        .sci-ct-frame {
          background: #0B0E14;
          border-radius: 12px;
          padding: 8px;
          border: 1px solid #CBD5E1;
        }

        .sci-disclaimer {
          margin-top: 1.5rem;
          padding-top: 0.9rem;
          border-top: 1px solid var(--hairline);
          font-size: 0.78rem;
          color: var(--muted);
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


def render_model_bento_card(
    model_data: dict[str, Any], display_image: Image.Image, alpha: float
) -> None:
    pred_cls = model_data["predicted_class"]
    id_label, bg, fg, border = CLASS_STYLE.get(
        pred_cls, (pred_cls, "#F1F5F9", "#0F172A", "#CBD5E1")
    )
    desc = CLASS_DESCRIPTIONS[pred_cls]

    with st.container(border=True):
        st.markdown(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:10px;">
              <div>
                <div style="font-size:0.95rem;font-weight:700;color:#0F172A;">{model_data['display_name']}</div>
                <div class="sci-mono" style="font-size:0.72rem;color:#475569;">Lapisan: {model_data['last_conv_layer']}</div>
              </div>
              <span class="sci-mono" style="font-size:0.74rem;padding:2px 8px;border-radius:6px;background:#F1F5F9;border:1px solid #E2E8F0;color:#0F172A;">
                {_fmt_num(model_data['latency_ms'])}&nbsp;ms
              </span>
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
            caption=f"Grad-CAM {model_data['display_name']} (opasitas {int(round(alpha * 100))}%)",
        )

        st.markdown(
            f"""
            <div style="display:flex;justify-content:space-between;align-items:center;margin:10px 0 12px 0;">
              <span class="sci-badge" style="background:{bg};color:{fg};border:1px solid {border};">
                {pred_cls}&nbsp;·&nbsp;{desc['label_id']}
              </span>
              <span class="sci-mono" style="font-size:1.15rem;font-weight:700;color:#0F172A;">
                {_fmt_pct(model_data['confidence'], 1)}
              </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        bar_colors = {
            "Cyst": "#2563EB",
            "Normal": "#059669",
            "Stone": "#D97706",
            "Tumor": "#E11D48",
        }
        rows_html = []
        for cls_name, prob in sorted(
            model_data["probabilities"].items(), key=lambda kv: kv[1], reverse=True
        ):
            lbl_id = CLASS_STYLE[cls_name][0]
            pct_width = max(0.0, min(100.0, prob * 100.0))
            rows_html.append(
                f"""
                <div class="sci-prob-row">
                  <div class="sci-prob-head">
                    <span style="color:#475569;"><strong style="color:#0F172A;">{cls_name}</strong> ({lbl_id})</span>
                    <span class="sci-mono" style="color:#0F172A;">{_fmt_pct(prob, 1)}</span>
                  </div>
                  <div class="sci-prob-track">
                    <div class="sci-prob-bar" style="width:{pct_width:.1f}%;background:{bar_colors[cls_name]};"></div>
                  </div>
                </div>
                """
            )
        st.markdown("".join(rows_html), unsafe_allow_html=True)
        st.markdown(
            f'<p style="font-size:0.75rem;color:#475569;border-top:1px solid #F1F5F9;padding-top:8px;margin:8px 0 0 0;">{desc["clinical_note"]}</p>',
            unsafe_allow_html=True,
        )


def render_inference_tab(service: KidneyInferenceService) -> None:
    left_col, right_col = st.columns([4, 8], gap="medium")

    with left_col:
        with st.container(border=True):
            st.markdown(
                """
                <div style="display:flex;justify-content:space-between;align-items:baseline;margin-bottom:6px;">
                  <span style="font-size:0.98rem;font-weight:600;color:#0F172A;">Citra CT Masukan</span>
                  <span class="sci-mono" style="font-size:0.72rem;color:#475569;">JPG/PNG · ≤10&nbsp;MB</span>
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
                st.session_state["active_source"] = f"Unggahan: {uploaded.name}"

            samples = list_sample_files()
            if samples:
                st.markdown(
                    '<p style="font-size:0.78rem;font-weight:600;color:#475569;margin:10px 0 6px 0;">Sampel uji cepat (data uji)</p>',
                    unsafe_allow_html=True,
                )
                s_cols = st.columns(2, gap="small")
                for idx, (stem, cls_name, path) in enumerate(samples):
                    lbl_id = CLASS_STYLE.get(cls_name, (cls_name,))[0]
                    if s_cols[idx % 2].button(
                        f"{cls_name} ({lbl_id})",
                        key=f"sample_{stem}",
                        use_container_width=True,
                    ):
                        st.session_state["active_bytes"] = path.read_bytes()
                        st.session_state["active_source"] = f"Sampel uji: {cls_name}"

            active_bytes = st.session_state.get("active_bytes")
            active_source = st.session_state.get("active_source")
            if active_bytes:
                try:
                    preview_img = validate_image_bytes(active_bytes)
                    st.image(preview_img, caption=active_source, use_container_width=True)
                except InvalidImageError as exc:
                    st.error(str(exc))
                    active_bytes = None

            run_clicked = st.button(
                "Analisis CT Scan",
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
        top_left, top_right = st.columns([7, 5], gap="medium")
        pred = st.session_state.get("last_prediction")

        with top_right:
            with st.container(border=True):
                opacity_pct = st.slider(
                    "Opasitas Grad-CAM (%)",
                    min_value=0,
                    max_value=85,
                    value=45,
                    step=5,
                )
                st.markdown(
                    """
                    <div style="display:flex;align-items:center;justify-content:space-between;font-size:0.72rem;color:#475569;margin-top:-4px;">
                      <span>Asli (0%)</span>
                      <span style="display:inline-block;width:96px;height:7px;border-radius:999px;background:linear-gradient(90deg,#2563EB,#34D399,#FACC15,#DC2626);"></span>
                      <span>Tinggi (85%)</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with top_left:
            with st.container(border=True):
                if pred is None:
                    st.markdown(
                        """
                        <span class="sci-badge" style="background:#F1F5F9;color:#475569;border:1px solid #E2E8F0;">Menunggu citra</span>
                        <div style="font-size:0.98rem;font-weight:600;color:#0F172A;margin-top:8px;">
                          Siap membandingkan MobileNetV2 &amp; ResNet50
                        </div>
                        <p style="font-size:0.78rem;color:#475569;margin:4px 0 0 0;">
                          Pilih salah satu sampel uji di sebelah kiri atau unggah citra CT lalu klik <strong>Analisis CT Scan</strong>.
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
                          <span class="sci-badge" style="background:#ECFDF5;color:#065F46;border:1px solid #A7F3D0;">Konsensus model</span>
                          <span class="sci-mono" style="font-size:0.74rem;color:#475569;">{pred['width']}×{pred['height']}px</span>
                        </div>
                        <div style="font-size:0.98rem;font-weight:700;color:#0F172A;margin-top:8px;">
                          Kedua model sepakat: {cls} ({desc['label_id']})
                        </div>
                        <p style="font-size:0.78rem;color:#475569;margin:4px 0 0 0;">{desc['visual_cue']}</p>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    m_cls = pred["models"]["mobilenetv2"]["predicted_class"]
                    r_cls = pred["models"]["resnet50"]["predicted_class"]
                    st.markdown(
                        f"""
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                          <span class="sci-badge" style="background:#FFFBEB;color:#92400E;border:1px solid #FDE68A;">Perbedaan prediksi</span>
                          <span class="sci-mono" style="font-size:0.74rem;color:#475569;">{pred['width']}×{pred['height']}px</span>
                        </div>
                        <div style="font-size:0.98rem;font-weight:700;color:#0F172A;margin-top:8px;">
                          MobileNetV2 → {m_cls} · ResNet50 → {r_cls}
                        </div>
                        <p style="font-size:0.78rem;color:#475569;margin:4px 0 0 0;">
                          Bandingkan peta panas Grad-CAM di bawah untuk meninjau area fokus masing-masing arsitektur.
                        </p>
                        """,
                        unsafe_allow_html=True,
                    )

        if pred is None:
            with st.container(border=True):
                st.markdown(
                    """
                    <div style="text-align:center;padding:2.2rem 1rem;">
                      <div style="font-size:0.95rem;font-weight:600;color:#0F172A;">Area Inspeksi Diagnostik Berdampingan</div>
                      <p style="font-size:0.8rem;color:#475569;max-width:480px;margin:6px auto 0 auto;line-height:1.5;">
                        Setiap kartu akan menampilkan overlay Grad-CAM interaktif, waktu inferensi, serta distribusi probabilitas kelas Cyst, Normal, Stone, dan Tumor.
                      </p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            alpha = opacity_pct / 100.0
            c1, c2 = st.columns(2, gap="medium")
            with c1:
                render_model_bento_card(
                    pred["models"]["mobilenetv2"], pred["display_image"], alpha
                )
            with c2:
                render_model_bento_card(
                    pred["models"]["resnet50"], pred["display_image"], alpha
                )


def render_benchmark_tab() -> None:
    metrics = load_metrics_payload()
    if metrics is None:
        st.info("Berkas `artifacts/metrics.json` belum ditemukan.")
        return

    ds = metrics["dataset"]
    mob = metrics["models"]["mobilenetv2"]
    res = metrics["models"]["resnet50"]
    acc_delta = (res["accuracy"] - mob["accuracy"]) * 100.0
    size_ratio = res["model_size_mb"] / max(0.1, mob["model_size_mb"])

    # Row 1: Asymmetric Bento KPI Row (5 + 3 + 4)
    k1, k2, k3 = st.columns([5, 3, 4], gap="medium")
    with k1:
        with st.container(border=True):
            st.markdown(
                f"""
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;">
                  <span style="font-size:0.82rem;font-weight:600;color:#0F172A;">Ringkasan Komparasi Model</span>
                  <span class="sci-badge" style="background:#ECFDF5;color:#065F46;border:1px solid #A7F3D0;">
                    ResNet50 unggul +{_fmt_num(acc_delta, 2)}%
                  </span>
                </div>
                <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;">
                  <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:12px;padding:10px 12px;">
                    <div class="sci-mono" style="font-size:0.72rem;color:#475569;">ResNet50 · Macro-F1</div>
                    <div class="sci-kpi-val" style="color:#0F4C81;margin-top:2px;">{_fmt_pct(res['macro_f1'])}</div>
                    <div style="font-size:0.73rem;color:#475569;margin-top:3px;">Akurasi {_fmt_pct(res['accuracy'])}</div>
                  </div>
                  <div style="background:#F8FAFC;border:1px solid #E2E8F0;border-radius:12px;padding:10px 12px;">
                    <div class="sci-mono" style="font-size:0.72rem;color:#475569;">MobileNetV2 · Efisiensi</div>
                    <div class="sci-kpi-val" style="margin-top:2px;">{_fmt_num(size_ratio, 1)}×</div>
                    <div style="font-size:0.73rem;color:#475569;margin-top:3px;">Lebih ringkas ({_fmt_num(mob['model_size_mb'])}&nbsp;MB)</div>
                  </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with k2:
        with st.container(border=True):
            st.markdown(
                f"""
                <div style="font-size:0.82rem;font-weight:600;color:#0F172A;margin-bottom:8px;">Integritas Dataset</div>
                <div class="sci-kpi-val">{_fmt_int(ds['total_clean'])}</div>
                <div style="font-size:0.76rem;color:#475569;margin-top:2px;">Irisan CT unik pasca-deduplikasi</div>
                <div style="display:flex;justify-content:space-between;align-items:center;margin-top:12px;padding-top:8px;border-top:1px solid #F1F5F9;font-size:0.74rem;">
                  <span style="color:#475569;">Mentah: {_fmt_int(ds['total_raw'])}</span>
                  <span class="sci-mono" style="background:#FFFBEB;color:#92400E;border:1px solid #FDE68A;padding:1px 6px;border-radius:6px;">
                    −{_fmt_int(ds['duplicates_removed'])} MD5
                  </span>
                </div>
                """,
                unsafe_allow_html=True,
            )

    with k3:
        with st.container(border=True):
            split = ds["split_counts"]
            st.markdown(
                f"""
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
                  <span style="font-size:0.82rem;font-weight:600;color:#0F172A;">Pembagian &amp; Catatan Metodologis</span>
                  <span class="sci-mono" style="font-size:0.72rem;background:#EFF6FF;color:#0F4C81;border:1px solid #DBEAFE;padding:2px 7px;border-radius:6px;">
                    {_fmt_int(split['train'])} / {_fmt_int(split['val'])} / {_fmt_int(split['test'])}
                  </span>
                </div>
                <p style="font-size:0.76rem;color:#475569;line-height:1.5;margin:0;">
                  Dataset tidak menyertakan ID pasien. Penghapusan {_fmt_int(ds['duplicates_removed'])} duplikat eksak MD5 mencegah kebocoran citra identik, namun irisan berdekatan dari pasien yang sama masih dapat berada di split berbeda sehingga metrik mencerminkan generalisasi tingkat irisan (<em>slice-level</em>).
                </p>
                """,
                unsafe_allow_html=True,
            )

    # Row 2: Comparison Tables
    t1, t2 = st.columns([7, 5], gap="medium")
    with t1:
        with st.container(border=True):
            st.markdown("**Perbandingan Performa & Efisiensi Data Uji**")
            st.dataframe(
                [
                    {
                        "Model": m["display_name"],
                        "Akurasi": _fmt_pct(m["accuracy"]),
                        "Macro-F1": _fmt_pct(m["macro_f1"]),
                        "Recall": _fmt_pct(m["macro_recall"]),
                        "ROC-AUC": _fmt_pct(m["macro_roc_auc"]),
                        "Ukuran": f"{_fmt_num(m['model_size_mb'])} MB",
                        "Latensi": f"{_fmt_num(m['inference_ms_mean'])} ms",
                    }
                    for m in (mob, res)
                ],
                use_container_width=True,
                hide_index=True,
            )

    with t2:
        with st.container(border=True):
            st.markdown("**Recall & F1 Per Kelas (`n = 1.790`)**")
            st.dataframe(
                [
                    {
                        "Kelas": cls,
                        "Data": mob["per_class"][cls]["support"],
                        "Mob. F1": _fmt_pct(mob["per_class"][cls]["f1"]),
                        "Res. Recall": _fmt_pct(res["per_class"][cls]["recall"]),
                        "Res. F1": _fmt_pct(res["per_class"][cls]["f1"]),
                    }
                    for cls in ds["class_names"]
                ],
                use_container_width=True,
                hide_index=True,
            )

    # Row 3: 7-Plot Bento Gallery (2+4, 3+3, 2+2+2)
    available_plots = [
        (PLOTS_DIR / fname, title)
        for fname, title in PLOT_ORDER
        if (PLOTS_DIR / fname).is_file()
    ]
    if available_plots:
        st.markdown("**Galeri Artefak Evaluasi & Explainability**")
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
                        st.image(str(p_path), use_container_width=True)
                        st.caption(p_title)


def main() -> None:
    st.set_page_config(
        page_title="KidneyCT Lab — Klasifikasi CT Ginjal & Grad-CAM",
        page_icon="🩺",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_scientific_bento_css()

    hf_repo = resolve_hf_model_repo(_read_secret("HF_MODEL_REPO"))
    hf_token = _read_secret("HF_TOKEN")
    service, download_errors = get_inference_service(hf_repo, hf_token)

    dot_color = "#059669" if service.is_ready else "#D97706"
    status_label = (
        "Model siap (2/2)"
        if service.is_ready
        else f"Bobot belum siap ({len(service.loaded_models)}/2)"
    )

    st.markdown(
        f"""
        <div class="sci-header">
          <div>
            <h1 class="sci-title">KidneyCT Lab</h1>
            <p class="sci-subtitle">Klasifikasi CT Ginjal (MobileNetV2 vs ResNet50) &amp; Explainable AI Grad-CAM · UAP ML 7C</p>
          </div>
          <div class="sci-pill">
            <span style="width:8px;height:8px;border-radius:999px;background:{dot_color};display:inline-block;"></span>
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
            f"**Bobot model belum termuat.** {details or 'Pastikan models/*.keras tersedia atau atur secret HF_MODEL_REPO di Streamlit Community Cloud.'}"
        )

    tab_inf, tab_eval = st.tabs(["Inferensi CT", "Evaluasi & Grafik"])
    with tab_inf:
        render_inference_tab(service)
    with tab_eval:
        render_benchmark_tab()

    st.markdown(
        f"""
        <div class="sci-disclaimer">
          <span><strong>Penyangkalan:</strong> {EDUCATIONAL_DISCLAIMER}</span>
          <span class="sci-mono">CT Kidney Dataset · MobileNetV2 &amp; ResNet50</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
