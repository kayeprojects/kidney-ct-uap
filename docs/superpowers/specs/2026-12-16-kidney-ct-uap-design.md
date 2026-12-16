# Design Specification — Kidney CT Scan Classification (UAP Machine Learning Class C #10)

## 1. Problem & Exam Criteria Mapping
- **Class / Slot:** Machine Learning 7C — Health No. 10
- **Title:** *Sistem Klasifikasi Kondisi Ginjal pada Citra CT Scan (Normal, Kista, Tumor, Batu) Berbasis Web Menggunakan MobileNetV2 dan ResNet50 dengan Explainable AI (Grad-CAM)*
- **Exam Rubric Alignment (`MODULE FINAL EXAM.pdf`):**
  - **Dataset Floor:** ≥ 5,000 images & ≥ 3 target classes → Satisfied natively with **12,446** CT images across **4** classes (no synthetic augmentation padding needed).
  - **Two Deep Learning Models:** **MobileNetV2** (lightweight depthwise-separable CNN) vs. **ResNet50** (deep residual CNN) trained with identical data splits and class weights.
  - **Explainable AI (XAI):** Real-time **Grad-CAM** heatmap overlay per model for visual verification of focal kidney regions.
  - **Deployment ("Recommended" Custom Web):** FastAPI backend + responsive HTML/Tailwind/JS frontend deployed via Docker on HuggingFace Spaces.
  - **Oral Defense Readiness (40% weight):** Honest treatment of 3.7:1 class imbalance (Macro-F1 & per-class Recall) and CT slice-level correlation limitation.

## 2. Dataset & Integrity Policy
- **Source:** `nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone` (`12,446` images total)
  - `Normal`: `5,077` (40.8%)
  - `Cyst`: `3,709` (29.8%)
  - `Tumor`: `2,283` (18.3%)
  - `Stone`: `1,377` (11.1%)
- **Alphabetical Class Index Mapping (Locked):** `("Cyst", "Normal", "Stone", "Tumor")` (`0: Cyst, 1: Normal, 2: Stone, 3: Tumor`).
- **Pre-Split Hygiene:**
  - Recursive discovery of class directories (handles nested Kaggle zip extraction).
  - Verify image decodability via `PIL.Image` and remove exact MD5 hash duplicates **before** splitting to eliminate exact-duplicate leakage across splits.
  - Stratified split: `70%` train / `15%` validation / `15%` test (`RANDOM_SEED = 42`).
- **Imbalance & Leakage Policy:**
  - Use `sklearn.utils.class_weight.compute_class_weight('balanced', ...)` in `model.fit()`.
  - Evaluate primarily via **Macro-F1**, **per-class Recall** (highlighting `Tumor` and `Stone` false-negative clinical risk), and **Macro ROC-AUC (OvR)** rather than raw accuracy alone.
  - Explicitly document in `README.md` and notebook analysis that multi-slice axial/coronal CT images from the same patient pool cannot be patient-grouped without patient IDs, so slice-level splits can inflate test accuracy.
- **Augmentation (Training Only):** Anatomically valid mild perturbations (`RandomFlip("horizontal")`, `RandomRotation(0.05)`, `RandomZoom(0.08)`, `RandomContrast(0.1)`). No vertical flips.

## 3. Model Architecture & Keras 3 Compatibility
- **Un-Nested Functional Graph:** Build each model directly from `base_model.input` (never `x = base_model(inputs)`), enabling direct `keras.Model(inputs=model.inputs, outputs=[model.get_layer(last_conv).output, model.output])` Grad-CAM extraction in Keras 2 & Keras 3 without `Graph disconnected` errors.
  - **MobileNetV2:** `input_shape=(224, 224, 3)`, `last_conv_layer = "out_relu"`, `mobilenet_v2.preprocess_input` (`[-1, 1]`).
  - **ResNet50:** `input_shape=(224, 224, 3)`, `last_conv_layer = "conv5_block3_out"`, `resnet50.preprocess_input` (`caffe` BGR zero-centered).
- **Shared Classification Head:** `GlobalAveragePooling2D → BatchNormalization → Dropout(0.3) → Dense(256, activation="relu") → Dropout(0.2) → Dense(4, activation="softmax")`.
- **No `Lambda` Layers:** Model-specific `preprocess_input` runs inside `tf.data.Dataset.map(...)` and inference preprocessing so `keras.models.load_model(..., safe_mode=True)` succeeds cleanly.
- **Two-Stage Training:**
  - Stage 1 (Feature Extraction): backbone frozen, `Adam(1e-3)`, max 10 epochs, `EarlyStopping(val_loss, patience=3)`.
  - Stage 2 (Fine-Tuning): top 30 non-`BatchNormalization` layers unfrozen (all `BatchNormalization` layers remain frozen), `Adam(1e-5)`, max 12 epochs, `EarlyStopping(patience=4)` + `ReduceLROnPlateau(factor=0.3, patience=2)`.
- **Serialization:** Save with `include_optimizer=False` to `models/mobilenetv2_kidney_ct.keras` (~10 MB) and `models/resnet50_kidney_ct.keras` (~94 MB).

## 4. Grad-CAM XAI Design
- Compute spatial gradient importance weights over the last convolutional layer (`out_relu` / `conv5_block3_out`) via `tf.GradientTape`.
- Shared pure-NumPy/PIL post-processing (`src/gradcam_utils.py`):
  - `normalize_heatmap`: ReLU + safe min-max `[0, 1]` normalization (returns zeros if max ≤ 1e-8).
  - `overlay_gradcam`: bilinear resize to original image size, `jet` colormap via `matplotlib`, `(1 - alpha) * img + alpha * heatmap` blend (`alpha=0.4`).
  - `image_to_base64_png`: base64 PNG encoding for FastAPI JSON payloads.

## 5. Custom Web Architecture (Phase 2 & 3)
- **Backend (`FastAPI`):**
  - `GET /` → serves custom single-page web UI (`app/static/index.html`).
  - `GET /api/health` → loaded model status & class names.
  - `GET /api/metrics` → reads `artifacts/metrics.json` + links to `artifacts/plots/*` for the comparison dashboard tab.
  - `POST /api/predict` → accepts uploaded CT image (`multipart/form-data`) or sample preset ID; runs both MobileNetV2 & ResNet50 sequentially/parallelly; returns per-model predicted class, 4-class probabilities, inference latency (ms), agreement flag, and base64 Grad-CAM overlays, plus non-diagnostic educational disclaimer.
- **Deployment:** HuggingFace Spaces (Docker `python:3.11-slim`, 16 GB free RAM) to host both TensorFlow models cleanly; `.keras` weights kept out of GitHub (`>100 MB` aggregate risk) and stored via HF Hub / Git LFS.

## 6. Artifact Contract
- `artifacts/metrics.json`:
  - `dataset`: `{ "source", "total_raw", "duplicates_removed", "total_clean", "class_names", "class_counts", "split_counts" }`
  - `models`: keyed by `"mobilenetv2"` and `"resnet50"`, each containing: `display_name`, `last_conv_layer`, `total_params`, `trainable_params_stage2`, `model_size_mb`, `inference_ms_mean`, `accuracy`, `macro_f1`, `weighted_f1`, `macro_precision`, `macro_recall`, `macro_roc_auc`, `per_class` (`{precision, recall, f1, support}` per class), `confusion_matrix` (4×4 int list), and `history` (`loss`, `val_loss`, `accuracy`, `val_accuracy`, `stage2_start_epoch`).
- `artifacts/plots/`:
  - `01_class_distribution.png`
  - `02_sample_ct_grid.png`
  - `03_training_curves.png`
  - `04_confusion_matrices.png`
  - `05_per_class_f1_comparison.png`
  - `06_gradcam_comparison.png`
  - `07_misclassified_examples.png`
- `app/static/samples/`: `cyst_sample.jpg`, `normal_sample.jpg`, `stone_sample.jpg`, `tumor_sample.jpg`.
