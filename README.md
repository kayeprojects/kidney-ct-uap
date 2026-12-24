<div align="center">

# KidneyCT Lab — Klasifikasi Citra CT Scan Ginjal & Explainable AI (Grad-CAM)

**Sistem Klasifikasi Kondisi Ginjal pada Citra CT Scan (`Cyst`, `Normal`, `Stone`, `Tumor`) Berbasis Web Menggunakan `MobileNetV2` dan `ResNet50` dengan Explainable AI (`Grad-CAM`) serta Audit Kebocoran Data (*Patient-Grouped Split*)**

*Proyek Ujian Akhir Praktikum (UAP) Machine Learning : Kelas C*  
**Rifky Rofiq — 202310370311489 · Universitas Muhammadiyah Malang** 

[![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13-1C1C1C?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.22%20%7C%20Keras%203.15-FF4B00?style=flat-square&logo=tensorflow&logoColor=white)](https://www.tensorflow.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit%20%2B%20FastAPI-0F4C81?style=flat-square&logo=streamlit&logoColor=white)](streamlit_app.py)
[![Evaluation](https://img.shields.io/badge/Split-Patient--Grouped%200%25%20Leakage-16A34A?style=flat-square)](#3-audit-kebocoran-data--perbandingan-v1-vs-v2)
[![Dataset](https://img.shields.io/badge/Dataset-CT%20Kidney%2012.446%20Slices-20BEFF?style=flat-square&logo=kaggle&logoColor=white)](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone)

[Repositori GitHub](https://github.com/kayeprojects/kidney-ct-uap) · [Live Demo](https://modul6-uap-rifkyrofiq-kidneyct.streamlit.app/) · [HF Model Hub](https://huggingface.co/kayeprojects/kidney-ct-uap) · [Notebook Pelatihan Colab](notebooks/01_train_evaluate_kidney_ct.ipynb) · [Dataset Kaggle](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone) · [Catatan Ujian Lisan](docs/oral_defense_notes.md)

</div>

> **Penyangkalan (*Disclaimer*):** Aplikasi ini adalah prototipe edukasi *deep learning* untuk keperluan praktikum/akademik. Prediksi model dan visualisasi Grad-CAM **bukan merupakan saran medis maupun diagnosis klinis**.

---

## Daftar Isi

1. [Deskripsi Proyek & Fitur Utama](#1-deskripsi-proyek--fitur-utama)
2. [Dataset & Galeri Sampel CT Uji](#2-dataset--galeri-sampel-ct-uji)
3. [Audit Kebocoran Data & Perbandingan v1 vs v2](#3-audit-kebocoran-data--perbandingan-v1-vs-v2)
4. [Arsitektur Model & Pipeline Anti-Shortcut](#4-arsitektur-model--pipeline-anti-shortcut)
5. [Hasil Evaluasi & Galeri Visual Lengkap](#5-hasil-evaluasi--galeri-visual-lengkap)
6. [Langkah Instalasi & Penggunaan](#6-langkah-instalasi--penggunaan)
7. [Tautan Live Demo & Model Hub](#7-tautan-live-demo--model-hub)
8. [Struktur Repositori](#8-struktur-repositori)

---

## 1. Deskripsi Proyek & Fitur Utama

Deteksi kelainan ginjal pada citra CT abdomen (kista, batu ginjal, dan tumor) secara visual menuntut ketelitian terhadap perbedaan densitas jaringan. Banyak implementasi klasifikasi CT publik melaporkan akurasi `98–99%` akibat *random slice splitting* yang membocorkan irisan pasien yang sama antara data latih dan uji.

Proyek ini membangun sistem klasifikasi web *end-to-end* yang **transparan secara ilmiah**:
- **Komparasi Dua Arsitektur CNN:** Membandingkan **MobileNetV2** (ringan, `2,59 Juta` parameter, `23,27 MB`) dan **ResNet50** (residual dalam, `24,12 Juta` parameter, `164,72 MB`) pada *split* dan bobot kelas identik.
- **Evaluasi Jujur Bebas Kebocoran Sesi (*0% Leakage*):** Merekonstruksi `88` grup sesi pasien (memasangkan blok aksial `512×512` + blok koronal non-`512`) dan menerapkan *per-class deterministic grouped split* agar satu pasien tidak pernah muncul di dua *split*.
- **Explainable AI (`Grad-CAM`) Interaktif:** Peta panas *real-time* dari lapisan konvolusi akhir (`out_relu` & `conv5_block3_out`) yang terselaraskan kembali terhadap *letterbox padding* (`unpad_from_square=True`) dengan penggeser opasitas `0–85%`.
- **Dual Web Interface:**
  - **Streamlit Dashboard** ([`streamlit_app.py`](streamlit_app.py)) bergaya **Industrial Hardware UI** (terinspirasi Teenage Engineering & instrumen laboratorium) dengan pemuatan bobot otomatis dari HuggingFace Model Hub untuk deployment gratis di Streamlit Community Cloud.
  - **Custom Web FastAPI** ([`app/main.py`](app/main.py) + [`app/static/`](app/static/index.html)) bergaya **Scientific Minimalism + Bento** lengkap dengan REST API (`/api/health`, `/api/samples`, `/api/metrics`, `/api/predict`) dan `Dockerfile`.

---

## 2. Dataset & Galeri Sampel CT Uji

- **Sumber Publik:** [CT Kidney Dataset: Normal-Cyst-Tumor and Stone — Kaggle (`nazmul0087`)](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone)
- **Skala Dataset:** `12.446` citra mentah → **`517` duplikat eksak MD5 dihapus** → **`11.929` irisan CT bersih unik** (melampaui batas minimum 5.000 citra & 3 kelas tanpa perlu augmentasi pengisi kuota).
- **Rekonstruksi Grup Sesi (`88` grup pasien):** `Cyst` (`29` grup · `3.284` irisan), `Normal` (`22` grup · `5.002` irisan), `Stone` (`26` grup · `1.360` irisan), `Tumor` (`11` grup · `2.283` irisan).
- **Pembagian Grouped Split Deterministik (0% Kebocoran):** `8.188` Latih (`68,6%`) · `1.873` Validasi (`15,7%`) · `1.868` Uji (`15,7%`).

### Sampel Citra CT Uji per Kelas (Tersimpan di Repositori)

| `Cyst` (Kista Ginjal) | `Normal` (Ginjal Normal) | `Stone` (Batu Ginjal) | `Tumor` (Tumor Ginjal) |
| :---: | :---: | :---: | :---: |
| ![Sampel Cyst](app/static/samples/cyst_sample.jpg) | ![Sampel Normal](app/static/samples/normal_sample.jpg) | ![Sampel Stone](app/static/samples/stone_sample.jpg) | ![Sampel Tumor](app/static/samples/tumor_sample.jpg) |

---

## 3. Audit Kebocoran Data & Perbandingan v1 vs v2

Audit forensik terhadap [`artifacts/split_manifest.csv`](artifacts/split_manifest.csv) membuktikan mengapa angka ~98% pada *random slice split* bersifat semu:
1. Sebanyak `4.594` citra (`38,5%`) memiliki resolusi non-standar (mis. `840×680`, `745×602`) yang tersusun berurutan per sesi pemindaian pasien.
2. Pada *random split* (v1), **100% (`679/679`)** citra uji non-`512` memiliki pasangan sesi beresolusi identik di data latih, dan penebakan kelas hanya dari resolusi (tanpa melihat piksel gambar) sudah mencapai akurasi `63,86%`.
3. Ketika kebocoran ditutup sepenuhnya pada **v2** (`max_splits_per_group = 1`, `non512_cross_split_overlap = 0`), performa uji pada pasien yang benar-benar belum pernah dilihat turun drastis — membuktikan bahwa generalisasi lintas pasien pada `88` sesi adalah tantangan klinis yang nyata:

| Protokol Evaluasi | Kebocoran Sesi Non-512 | Akurasi MobileNetV2 | Macro-F1 MobileNetV2 | Akurasi ResNet50 | Macro-F1 ResNet50 |
| --- | :---: | ---: | ---: | ---: | ---: |
| **v1 — Random Slice Split (Bocor)** | 679 / 679 (100%) | 96,15% | 95,42% | 98,21% | 97,73% |
| **v2 — Patient-Grouped Split (Jujur)** | **0 / 88 grup (0%)** | **45,61%** | **38,00%** | **57,12%** | **50,77%** |

---

## 4. Arsitektur Model & Pipeline Anti-Shortcut

```text
CT Image ─► Letterbox resize_with_pad (224×224) ─► Backbone Preprocess ([-1,1] / Caffe BGR)
         ─► Un-Nested Functional Backbone (MobileNetV2 / ResNet50)
         ─► GAP ─► BatchNorm ─► Dropout(0.4) ─► Dense(256, ReLU) ─► Dropout(0.3) ─► Softmax(4)
                                      │
                                      └─► Grad-CAM (out_relu / conv5_block3_out) ─► Unpad Overlay
```

| Komponen | MobileNetV2 | ResNet50 |
| --- | --- | --- |
| **Arsitektur Inti** | *Inverted residuals* + *depthwise-separable conv* | *Bottleneck residual blocks* + *skip connections* |
| **Prapemrosesan Input** | Letterbox `224×224` + skala `[-1, 1]` | Letterbox `224×224` + Caffe BGR *zero-centered* |
| **Target Grad-CAM** | `out_relu` | `conv5_block3_out` |
| **Pelatihan Tahap 1** | *Backbone* beku, `Adam(1e-3)`, `label_smoothing=0.05`, maks. 10 *epoch* | Sama |
| **Pelatihan Tahap 2** | 30 lapisan teratas non-`BatchNorm` dibuka, `Adam(1e-5)`, `ReduceLROnPlateau` | Sama |
| **Augmentasi Latih (*On-the-Fly*)** | `RandomFlip("horizontal")`, `RandomTranslation(±8%)`, `RandomZoom(±12%)`, `RandomRotation(±6%)`, `RandomBrightness(±12%)`, `RandomContrast(±15%)` | Sama |
| **Serialisasi** | `.keras` (`include_optimizer=False`, `safe_mode=True`, tanpa `Lambda`) | Sama |

---

## 5. Hasil Evaluasi & Galeri Visual Lengkap

Sumber data aktual: [`artifacts/metrics.json`](artifacts/metrics.json) (dievaluasi pada `n = 1.868` irisan uji dari grup pasien yang belum pernah dilihat saat pelatihan).

### Perbandingan Performa & Efisiensi Keseluruhan (v2 — Grouped Split Jujur)

| Peringkat | Model | Akurasi Uji | Akurasi Val | Macro-F1 | Macro-Recall | Macro ROC-AUC | Parameter | Ukuran | Latensi Rata-Rata |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **#1** | **ResNet50** | **57,12%** | **74,27%** | **50,77%** | **51,38%** | **0,8156** | 24,12 Juta | 164,72 MB | 252,71 ms |
| **#2** | **MobileNetV2** | 45,61% | 71,54% | 38,00% | 39,82% | 0,7640 | **2,59 Juta** | **23,27 MB** | **163,47 ms** |

### Performa Uji Per Kelas (`n = 1.868`)

| Kelas | Support | Precision MobileNetV2 | Recall MobileNetV2 | F1 MobileNetV2 | Precision ResNet50 | Recall ResNet50 | F1 ResNet50 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cyst** | 501 | 42,34% | 32,53% | 36,79% | 67,21% | **57,29%** | **61,85%** |
| **Normal** | 771 | 77,04% | 70,95% | 73,87% | 76,94% | **73,15%** | **75,00%** |
| **Stone** | 208 | 14,12% | 41,35% | 21,05% | 19,68% | **41,83%** | **26,77%** |
| **Tumor** | 388 | 34,15% | 14,43% | 20,29% | 48,50% | **33,25%** | **39,45%** |

### Temuan Analitis Utama
1. **Keunggulan ResNet50 pada Pasien Baru:** Setelah kebocoran ditutup, **ResNet50** unggul telak atas **MobileNetV2** (`+11,51%` Akurasi, `+12,77%` Macro-F1, `+0,0516` Macro ROC-AUC), terutama pada kelas `Cyst` (`61,85%` vs `36,79%` F1) dan `Tumor` (`39,45%` vs `20,29%` F1). MobileNetV2 tetap `7,1×` lebih kecil (`23,27 MB`) dan `~35%` lebih cepat (`163,47 ms`).
2. **Akar Kesulitan Generalisasi Pasien (*Patient-Level Overfitting*):** Kurva pelatihan (`03_training_curves.png`) memperlihatkan *train accuracy* mencapai `96–97%` sementara *validation* berhenti di `71–74%` dan *test* di `45–57%`. Hal ini disebabkan jumlah pasien efektif yang terbatas (`88` grup total; hanya `11` grup untuk `Tumor`) serta kecilnya ukuran lesi batu ginjal (`Stone`) pada irisan CT penuh tanpa *crop* ROI ginjal.
3. **Verifikasi XAI Grad-CAM:** Pada `07_misclassified_examples.png`, seluruh 4 kasus memperlihatkan ResNet50 berhasil mengklasifikasikan `Cyst` (`70,6%–89,5%`) di saat MobileNetV2 salah memprediksi sebagai `Tumor` karena fokus aktivasi yang melebar ke organ sekitar.

### Galeri 7 Grafik Evaluasi & Grad-CAM

| 01. Distribusi Kelas Bersih | 02. Sampel Irisan CT 4 Kelas |
| :---: | :---: |
| ![Distribusi Kelas](artifacts/plots/01_class_distribution.png) | ![Sampel CT Grid](artifacts/plots/02_sample_ct_grid.png) |

| 03. Kurva Pelatihan Dua Tahap (Grouped Split) | 04. Confusion Matrix Data Uji |
| :---: | :---: |
| ![Kurva Pelatihan](artifacts/plots/03_training_curves.png) | ![Confusion Matrices](artifacts/plots/04_confusion_matrices.png) |

| 05. Perbandingan Recall & F1 Per Kelas | 06. Perbandingan Grad-CAM MobileNetV2 vs ResNet50 |
| :---: | :---: |
| ![Perbandingan Per Kelas](artifacts/plots/05_per_class_f1_comparison.png) | ![Perbandingan Grad-CAM](artifacts/plots/06_gradcam_comparison.png) |

**07. Analisis Kasus Kesalahan Prediksi + Grad-CAM:**

![Kasus Kesalahan Prediksi](artifacts/plots/07_misclassified_examples.png)

---

## 6. Langkah Instalasi & Penggunaan

### A. Menjalankan Secara Lokal (Python 3.12 / 3.13)
```bash
git clone https://github.com/kayeprojects/kidney-ct-uap.git
cd kidney-ct-uap
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
pip install -r requirements.txt

# Opsi 1 — Dashboard Industrial Hardware UI (Streamlit):
streamlit run streamlit_app.py

# Opsi 2 — Dashboard Scientific Minimalism + Bento (FastAPI Custom Web):
uvicorn app.main:app --host 0.0.0.0 --port 7860 --reload
```
*(Jika berkas `.keras` belum ada di folder `models/`, atur variabel lingkungan `HF_MODEL_REPO="kayeprojects/kidney-ct-uap"` agar bobot otomatis diunduh dari HuggingFace Model Hub.)*

### B. Menjalankan Pengujian Otomatis
```bash
python -m unittest discover -s tests -v
```

### C. Pelatihan Ulang di Google Colab GPU
1. Unggah [`notebooks/01_train_evaluate_kidney_ct.ipynb`](notebooks/01_train_evaluate_kidney_ct.ipynb) ke Google Colab (runtime GPU).
2. Jalankan seluruh sel untuk mereproduksi audit kebocoran, *grouped split*, pelatihan 2 tahap, 7 grafik, dan paket `kidney_ct_artifacts.zip`.

---

## 7. Tautan Live Demo & Model Hub

- **Repositori GitHub:** [github.com/kayeprojects/kidney-ct-uap](https://github.com/kayeprojects/kidney-ct-uap)
- **Live Demo (Streamlit Community Cloud):** [modul6-uap-rifkyrofiq-kidneyct.streamlit.app](https://modul6-uap-rifkyrofiq-kidneyct.streamlit.app/)
- **HuggingFace Model Hub (Bobot `.keras`):** [huggingface.co/kayeprojects/kidney-ct-uap](https://huggingface.co/kayeprojects/kidney-ct-uap)
- **Dataset Sumber:** [kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone)

### Konfigurasi Deployment Gratis (Streamlit Community Cloud)
1. Pilih repositori `kayeprojects/kidney-ct-uap`, branch `master`, **Main file path:** `streamlit_app.py`.
2. **Advanced settings → Python version:** `3.12` atau `3.13`.
3. **Advanced settings → Secrets:**
   ```toml
   HF_MODEL_REPO = "kayeprojects/kidney-ct-uap"
   ```

---

## 8. Struktur Repositori

```text
kidney-ct-uap/
├── .streamlit/config.toml            # Tema Industrial Hardware UI Streamlit
├── app/
│   ├── inference.py                  # Mesin inferensi Keras 3 + Grad-CAM ter-cache
│   ├── main.py                       # Backend FastAPI & REST API
│   ├── model_hub.py                  # Pengunduh bobot otomatis dari HuggingFace Hub
│   └── static/                       # Frontend Custom Web + 4 sampel CT uji
├── artifacts/
│   ├── metrics.json                  # Metrik aktual v2 & audit kebocoran v1 vs v2
│   ├── split_manifest.csv            # Manifest pembagian 11.929 irisan (88 grup)
│   └── plots/01..07_*.png            # 7 grafik evaluasi & visualisasi Grad-CAM
├── notebooks/
│   └── 01_train_evaluate_kidney_ct.ipynb
├── src/
│   ├── config.py                     # Konstanta kelas, metadata klinis & model
│   └── gradcam_utils.py              # Utilitas letterbox resize_with_pad & Grad-CAM
├── tests/                            # 32 pengujian unit, API, dan notebook
├── streamlit_app.py                  # Entrypoint Streamlit Industrial Hardware UI
├── Dockerfile                        # Kontainer Docker Python 3.13
└── requirements.txt
```
