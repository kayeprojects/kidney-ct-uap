# Kidney CT Scan Classification Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and deploy a web-based Kidney CT Scan 4-class classifier (`Cyst`, `Normal`, `Stone`, `Tumor`) comparing `MobileNetV2` and `ResNet50` with `Grad-CAM` XAI, satisfying all UAP Machine Learning Class C #10 requirements.

**Architecture:** Three-phase workflow: (1) Colab Pro/Ultra GPU notebook trains both un-nested Keras 3-safe models and exports lightweight `.keras` weights + `metrics.json` + comparison plots + sample CT images; (2) FastAPI backend and custom HTML/Tailwind/JS frontend serve side-by-side predictions, Grad-CAM heatmaps, and evaluation metrics; (3) Dockerized HuggingFace Spaces deployment + complete `README.md` and oral defense guide.

**Tech Stack:** TensorFlow/Keras (Colab GPU), NumPy, Pillow, Matplotlib, Scikit-learn, FastAPI, Uvicorn, HTML/Tailwind/JS, Docker (Python 3.11-slim).

## Global Constraints
- Alphabetical class order MUST remain `("Cyst", "Normal", "Stone", "Tumor")` everywhere.
- Never nest `base_model` inside another `Model`/`Sequential` call; always construct from `base_model.input` for Keras 3 Grad-CAM compatibility.
- Never embed `Lambda` layers in `.keras` models (`safe_mode=True` requirement); run model-specific `preprocess_input` in `tf.data` and inference code.
- Always save models with `include_optimizer=False` and keep `BatchNormalization` frozen during Stage 2 fine-tuning.
- Local Windows environment runs Python 3.14 without TensorFlow/pytest; local tests use stdlib `unittest` + `numpy`/`PIL`/`matplotlib`.

---

## Phase 1: Project Scaffold, Shared Core & Colab Training Pipeline

### Task 1: Project Scaffold & Git Initialization
- [x] Create `.gitignore`, `requirements.txt`, placeholder `.gitkeep` directories (`models/`, `artifacts/plots/`, `app/static/samples/`).
- [x] Run `git init` inside `kidney-ct-uap/`.

### Task 2: Design Spec & Plan Documentation
- [x] Write `docs/superpowers/specs/2026-12-16-kidney-ct-uap-design.md`.
- [x] Write `docs/superpowers/plans/2026-12-16-kidney-ct-uap-plan.md`.

### Task 3: Shared Configuration & Pure-NumPy Grad-CAM Utilities
**Files:** `src/__init__.py`, `src/config.py`, `src/gradcam_utils.py`
- [x] Define locked `CLASS_NAMES`, `CLASS_DESCRIPTIONS`, `IMAGE_SIZE`, `RANDOM_SEED`, `SPLIT_RATIOS`, `MODEL_SPECS`, and `KAGGLE_DATASET_SLUG` in `src/config.py`.
- [x] Implement `normalize_heatmap`, `overlay_gradcam`, and `image_to_base64_png` in `src/gradcam_utils.py` with zero TensorFlow import.

### Task 4: Self-Contained Colab Training & Evaluation Notebook
**Files:** `notebooks/01_train_evaluate_kidney_ct.ipynb`
- [x] Build pure-Python notebook (zero shell `!` magics) covering Kaggle download, nested folder auto-discovery, MD5 exact-duplicate removal, EDA plots, stratified 70/15/15 split, class weights, model-specific `tf.data` pipelines, un-nested `MobileNetV2` & `ResNet50` two-stage training, `include_optimizer=False` export + `safe_mode=True` reload check, comprehensive metrics/plots, Grad-CAM & misclassified grids, `metrics.json` export, and `kidney_ct_artifacts.zip` packaging.

### Task 5: Phase 1 Unit Tests & Commit
**Files:** `tests/test_phase1.py`
- [x] Verify `src/config.py` constants, `src/gradcam_utils.py` edge cases, and static AST + invariant checks on `notebooks/01_train_evaluate_kidney_ct.ipynb`.
- [x] Run `python -m unittest discover -s tests -v` and commit Phase 1.

---

## Phase 2: FastAPI Backend, Custom Web UI & Local Verification (Unlocked after Colab Export)

### Task 6: Inference Engine (`app/inference.py`)
**Files:** Create `app/__init__.py`, `app/inference.py`, `tests/test_inference.py`
- [ ] Load `mobilenetv2_kidney_ct.keras` and `resnet50_kidney_ct.keras` with `safe_mode=True` at FastAPI lifespan startup.
- [ ] Implement model-specific preprocessing (`mobilenet_v2.preprocess_input` vs `resnet50.preprocess_input`), prediction timing (`time.perf_counter()`), and Keras 3-safe Grad-CAM extraction paired with `src.gradcam_utils.overlay_gradcam` + `image_to_base64_png`.
- [ ] Write unit/mock tests verifying input validation, response schema, and Grad-CAM output shapes.

### Task 7: FastAPI Endpoints (`app/main.py`)
**Files:** Create `app/main.py`, `tests/test_api.py`
- [ ] Serve static frontend (`app/static/`) and plots (`artifacts/plots/`).
- [ ] Implement `GET /api/health`, `GET /api/metrics`, `GET /api/samples`, and `POST /api/predict` (handling file upload or `sample_id` selection, invalid MIME/corrupt image 400 errors, and non-diagnostic disclaimer).
- [ ] Write FastAPI `TestClient` tests for all endpoints.

### Task 8: Custom Web Frontend (`app/static/index.html`, `app/static/app.js`)
**Files:** Create `app/static/index.html`, `app/static/app.js`
- [ ] Build clean, responsive medical-grade UI (drag-and-drop CT upload + 4 quick-test CT sample presets, side-by-side MobileNetV2 vs. ResNet50 prediction cards, probability bars, latency badge, interactive Grad-CAM opacity toggle/overlay, and Model Comparison & Plots modal/tab backed by `/api/metrics`).

---

## Phase 3: Deployment, Documentation & Oral Defense Prep

### Task 9: Docker & HuggingFace Spaces Deployment
**Files:** Create `Dockerfile`, `.dockerignore`
- [ ] Package FastAPI + `src/` + `app/` + `artifacts/` + `models/` on `python:3.11-slim` exposing port `7860`.
- [ ] Deploy to HuggingFace Spaces and verify live demo URL end-to-end.

### Task 10: Exam-Compliant `README.md` & Oral Defense Guide
**Files:** Create `README.md`, `docs/oral_defense_notes.md`
- [ ] Write `README.md` covering all 5 mandatory exam sections: Project Description, Installation Steps, Model Description, Results & Analysis (embedding `artifacts/plots/`), and Live Demo Link + Kaggle dataset attribution.
- [ ] Prepare concise oral defense Q&A notes (class imbalance, Macro-F1 vs accuracy, slice-level leakage caveat, MobileNetV2 depthwise separable conv vs ResNet50 skip connections, Grad-CAM mechanics).
