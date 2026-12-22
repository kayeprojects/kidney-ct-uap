# Klasifikasi Citra CT Scan Ginjal (Normal, Kista, Tumor, Batu) dengan Grad-CAM XAI

> **Proyek Ujian Akhir Praktikum (UAP Machine Learning 2026 — Kelas C, Kesehatan #10)**  
> **Judul:** *Sistem Klasifikasi Kondisi Ginjal pada Citra CT Scan (Normal, Kista, Tumor, Batu) Berbasis Web Menggunakan MobileNetV2 dan ResNet50 dengan Explainable AI (Grad-CAM)*  
> **Penyangkalan (*Disclaimer*):** Prototipe *deep learning* untuk keperluan edukasi semata — prediksi dan peta panas Grad-CAM bukan merupakan saran medis maupun diagnosis klinis.

---

## 1. Deskripsi Proyek

### Latar Belakang & Tujuan
Skrining visual dini terhadap kelainan ginjal pada citra CT scan abdomen (kista, batu ginjal, dan tumor ginjal) memerlukan ketelitian tinggi terhadap perubahan atenuasi dan kontur jaringan. Proyek ini membangun **aplikasi web berbasis *deep learning*** yang:
1. Mengklasifikasikan irisan (*slice*) CT scan ginjal ke dalam **4 kelas** (`Cyst`, `Normal`, `Stone`, `Tumor`).
2. Membandingkan dua arsitektur konvolusional yang berbeda (**MobileNetV2** vs. **ResNet50**) pada pembagian data (*split*) terstratifikasi yang identik, pembobotan kelas seimbang (*balanced class weights*), serta mengukur latensi inferensi.
3. Menyediakan visualisasi **Explainable AI (Grad-CAM)** secara *real-time* lengkap dengan penggeser opasitas interaktif agar pengguna dapat memeriksa area anatomi mana yang paling memengaruhi prediksi masing-masing model.

### Dataset
- **Sumber:** [CT Kidney Dataset: Normal-Cyst-Tumor and Stone (Kaggle — `nazmul0087`)](https://www.kaggle.com/datasets/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone)
- **Skala Mentah:** `12.446` citra CT scan aksial & koronal dalam `4` kelas (melampaui batas minimum 5.000 citra / 3 kelas tanpa perlu penambahan data sintetis).
- **Skala Bersih Pasca-Deduplikasi MD5:** `11.929` irisan CT unik (`517` duplikat eksak berbasis hash MD5 dihapus sebelum pembagian data):
  - `Normal` (Ginjal Normal): 5.002 (41,9%)
  - `Cyst` (Kista): 3.284 (27,5%)
  - `Tumor` (Tumor): 2.283 (19,1%)
  - `Stone` (Batu Ginjal): 1.360 (11,4%)
- **Pembagian Terstratifikasi (`seed=42`):** `8.350` Latih/Train (70%) · `1.789` Validasi/Val (15%) · `1.790` Uji/Test (15%).
- **Integritas Data & Audit Kebocoran Sesi (*Leakage Audit*):**
  - Duplikat eksak MD5 (`517` irisan) dihapus **sebelum** *splitting*.
  - **Temuan Kebocoran pada Split Acak Awal:** Audit forensik terhadap `split_manifest.csv` menemukan bahwa `4.594` citra non-`512×512` (irisan koronal) tersusun berurutan per blok sesi pasien (pasangan blok aksial `512×512` + blok koronal non-`512`). Pada *random split* per irisan, **100% (`679/679`)** citra uji non-`512` memiliki pasangan resolusi identik di data latih — menyebabkan angka evaluasi awal (`96,15%` / `98,21%`) **terlalu optimistis (*leakage-inflated*)**.
  - **Perbaikan v2 pada Notebook (`01_train_evaluate_kidney_ct.ipynb`):** Menerapkan rekonstruksi grup sesi pasien (`StratifiedGroupKFold`, **0% kebocoran grup sesi & 0 kebocoran resolusi non-512**), prapemrosesan *letterbox* (`resize_with_pad`) untuk memutus *shortcut* rasio aspek, augmentasi *on-the-fly* anti-shortcut (translasi, zoom, rotasi, kecerahan, kontras — tanpa *vertical flip*), serta `label_smoothing=0.05`.
  - Untuk menangani ketidakseimbangan kelas `3,68:1` (`Normal` vs. `Stone`), pelatihan tetap memakai `class_weight='balanced'` dan evaluasi memprioritaskan **Macro-F1**, **Recall per kelas**, dan **Macro ROC-AUC (OvR)**.

---

## 2. Langkah Instalasi & Penggunaan

### A. Pelatihan & Ekspor Artefak (Google Colab GPU)
1. Unggah [`notebooks/01_train_evaluate_kidney_ct.ipynb`](notebooks/01_train_evaluate_kidney_ct.ipynb) ke Google Colab menggunakan **runtime GPU**.
2. Jalankan seluruh sel. *Notebook* akan mengunduh dataset via `kagglehub`, melatih kedua model, melakukan evaluasi & Grad-CAM, lalu mengemas hasilnya ke `kidney_ct_artifacts.zip`.
3. Ekstrak `kidney_ct_artifacts.zip` ke direktori akar (*root*) repositori sehingga berkas berikut terisi:
   - `models/mobilenetv2_kidney_ct.keras` dan `models/resnet50_kidney_ct.keras`
   - `artifacts/metrics.json` dan `artifacts/plots/01_*.png` … `07_*.png`
   - `app/static/samples/{cyst,normal,stone,tumor}_sample.jpg`

### B. Menjalankan Secara Lokal (Python 3.12 / 3.13)
```bash
git clone https://github.com/kayeprojects/kidney-ct-uap.git
cd kidney-ct-uap
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
pip install -r requirements.txt

# Opsi 1 — Antarmuka Streamlit (sesuai Streamlit Community Cloud):
streamlit run streamlit_app.py

# Opsi 2 — Antarmuka Web Kustom FastAPI (HTML/Tailwind/JS):
uvicorn app.main:app --host 0.0.0.0 --port 7860 --reload
```
Buka `http://localhost:8501` (Streamlit) atau `http://localhost:7860` (FastAPI) pada peramban (*browser*) Anda.

### C. Menjalankan Pengujian Unit & API
```bash
python -m unittest discover -s tests -v
```

### D. Menjalankan Melalui Docker (Sesuai Lingkungan HuggingFace Spaces)
```bash
docker build -t kidney-ct-uap .
docker run -p 7860:7860 kidney-ct-uap
```

---

## 3. Deskripsi Model

Kedua model menggunakan *classification head* yang identik (`GlobalAveragePooling2D → BatchNormalization → Dropout(0.3) → Dense(256, relu) → Dropout(0.2) → Dense(4, softmax)`) yang dibangun **langsung dari `base_model.input`** (graf *Functional* tidak bersarang / *un-nested*) serta **tanpa lapisan `Lambda`**, sehingga sepenuhnya kompatibel dengan deserialisasi Keras 3 `safe_mode=True` dan aliran gradien Grad-CAM.

| Properti | MobileNetV2 | ResNet50 |
|---|---|---|
| Karakteristik Arsitektur | *Inverted residuals* + *depthwise-separable convolutions* | Blok residual *bottleneck* dalam + *identity skip connections* |
| Prapemrosesan Input | Diskalakan ke `[-1, 1]` (`x / 127.5 - 1.0`) | *Caffe BGR zero-centered* (`[103.939, 116.779, 123.68]`) |
| Lapisan Target Grad-CAM | `out_relu` | `conv5_block3_out` |
| Tahap 1 (*Feature Extraction*) | *Backbone* dibekukan, `Adam(1e-3)`, maks. 10 *epoch*, `EarlyStopping(patience=3)` | Sama |
| Tahap 2 (*Fine-Tuning*) | 30 lapisan teratas non-`BatchNormalization` dibuka, `Adam(1e-5)`, maks. 12 *epoch*, `ReduceLROnPlateau` | Sama |
| Format Ekspor | `.keras` (`include_optimizer=False`) | `.keras` (`include_optimizer=False`) |

**Prapemrosesan & Augmentasi Anti-Shortcut (v2):** Input diubah ukurannya menggunakan *letterbox* (`resize_with_pad`) agar proporsi anatomi irisan koronal tidak terdistorsi. Augmentasi *on-the-fly* khusus data latih meliputi `RandomFlip("horizontal")`, `RandomTranslation(±8%)`, `RandomZoom(±12%)`, `RandomRotation(±6%)`, `RandomBrightness(±12%)`, dan `RandomContrast(±15%)` dengan `label_smoothing=0.05`. *Vertical flip* tetap ditiadakan karena tidak valid secara anatomi.

---

## 4. Hasil dan Analisis

> **Catatan Transparansi Evaluasi:** Tabel di bawah ini merupakan hasil **Eksperimen v1 (*Random Slice Split*, `n = 1.790`)** yang terbukti mengandung kebocoran sesi pasien (679/679 citra uji non-`512` berbagi sesi resolusi dengan data latih) sehingga **tidak boleh diklaim sebagai akurasi klinis pada pasien baru**. Jalankan ulang [`notebooks/01_train_evaluate_kidney_ct.ipynb`](notebooks/01_train_evaluate_kidney_ct.ipynb) (v2 — *Patient-Proxy Grouped Split*, 0 kebocoran sesi) di Colab GPU untuk mengganti bobot & memperbarui perbandingan **v1 (Bocor) vs. v2 (Jujur)**.

### Perbandingan Performa & Efisiensi Keseluruhan

| Model | Akurasi | Macro-F1 | Macro-Precision | Macro-Recall | Macro ROC-AUC | Parameter | Ukuran Model | Rata-Rata Latensi (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **MobileNetV2** | 96,15% | 95,42% | 95,32% | 95,58% | 0,9984 | 2,59 Juta | 23,27 MB | 174,54 ms |
| **ResNet50** | **98,21%** | **97,73%** | **98,03%** | **97,46%** | **0,9991** | 24,12 Juta | 164,72 MB | 259,35 ms |

### Performa Uji Per Kelas

| Kelas | Jumlah Data Uji (*Support*) | Precision MobileNetV2 | Recall MobileNetV2 | F1 MobileNetV2 | Precision ResNet50 | Recall ResNet50 | F1 ResNet50 |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Cyst** | 493 | 92,91% | 98,38% | 95,57% | 96,65% | **99,39%** | **98,00%** |
| **Normal** | 751 | 99,04% | 95,87% | 97,43% | 99,20% | **99,07%** | **99,13%** |
| **Stone** | 204 | 91,71% | 92,16% | 91,93% | 97,47% | **94,61%** | **96,02%** |
| **Tumor** | 342 | 97,62% | 95,91% | 96,76% | 98,81% | **96,78%** | **97,78%** |

### Temuan Analitis Utama
1. **Trade-off Akurasi vs. Efisiensi:** **ResNet50** mengungguli **MobileNetV2** di seluruh metrik (+2,06% Akurasi, +2,31% Macro-F1, +4,09% F1 pada kelas minoritas `Stone`), berkat kapasitas representasi residual yang lebih dalam (`24,12 Juta` vs. `2,59 Juta` parameter). Sebaliknya, **MobileNetV2** berukuran **7,1× lebih kecil** (`23,27 MB` vs. `164,72 MB`) dan **~33% lebih cepat** per irisan (`174,54 ms` vs. `259,35 ms`).
2. **Analisis Kesalahan Kelas Minoritas & Risiko Klinis:** `Stone` (`11,4%` dari data bersih) memiliki *recall* terendah pada kedua model (`92,16%` vs. `94,61%`), dengan kesalahan terbanyak berupa batu ginjal berukuran kecil yang salah diprediksi sebagai `Cyst` (`16` kasus di MobileNetV2, `8` kasus di ResNet50). Pada kelas `Tumor` (`342` irisan uji), ResNet50 menekan *false negative* menjadi `11` (`7→Cyst`, `3→Normal`, `1→Stone`) dibandingkan `14` pada MobileNetV2 (`8→Cyst`, `4→Normal`, `2→Stone`).
3. **Peningkatan dari *Fine-Tuning* Dua Tahap:** Membuka 30 lapisan teratas non-`BatchNormalization` pada `lr=1e-5` menaikkan akurasi validasi dari ~94,0% → 96,0% (MobileNetV2) dan ~96,9% → 97,8% (ResNet50), dengan `EarlyStopping(restore_best_weights=True)` otomatis mengembalikan bobot terbaik (Epoch 11 untuk MobileNetV2, Epoch 13 untuk ResNet50) sehingga mencegah *overfitting* di akhir pelatihan.

### Visualisasi Artefak Evaluasi

| Distribusi Kelas Bersih | Contoh Irisan CT per Kelas |
|---|---|
| ![Distribusi Kelas](artifacts/plots/01_class_distribution.png) | ![Contoh Irisan CT](artifacts/plots/02_sample_ct_grid.png) |

| Kurva Pelatihan Dua Tahap | Matriks Kebingungan (*Confusion Matrix*) |
|---|---|
| ![Kurva Pelatihan](artifacts/plots/03_training_curves.png) | ![Confusion Matrix](artifacts/plots/04_confusion_matrices.png) |

| Perbandingan Recall & F1 Per Kelas | Perbandingan Grad-CAM MobileNetV2 vs ResNet50 |
|---|---|
| ![Perbandingan Per Kelas](artifacts/plots/05_per_class_f1_comparison.png) | ![Perbandingan Grad-CAM](artifacts/plots/06_gradcam_comparison.png) |

**Analisis Kasus Kesalahan Prediksi (*Misclassified Examples*):**

![Kasus Kesalahan Prediksi](artifacts/plots/07_misclassified_examples.png)

---

## 5. Tautan Live Demo

- **Aplikasi Web Live (Streamlit Community Cloud — Gratis):** _Menunggu deployment (tambahkan tautan `https://<nama-app>.streamlit.app` di sini setelah deploy)_
- **Repositori GitHub:** `https://github.com/kayeprojects/kidney-ct-uap`

### Langkah Deployment Gratis ke Streamlit Community Cloud
Karena `resnet50_kidney_ct.keras` berukuran `164,72 MB` (melebihi batas 100 MB GitHub) dan Docker di HuggingFace Spaces kini berbayar, deployment gratis dilakukan dengan memisahkan bobot model ke **HuggingFace Model Repo** (100% gratis dengan Git LFS tak terbatas):

1. **Unggah Bobot Model ke HuggingFace Model Repo (Gratis):**
   - Buka [huggingface.co/new](https://huggingface.co/new) (pilih **Model**, *Public*, misal `<username>/kidney-ct-uap-models`).
   - Unggah kedua berkas dari `models/` via menu *Files and versions → Add file → Upload files*:
     - `mobilenetv2_kidney_ct.keras` (`23,27 MB`)
     - `resnet50_kidney_ct.keras` (`164,72 MB`)
2. **Push Kode & Artefak ke GitHub:**
   ```bash
   git push origin master
   ```
3. **Deploy di Streamlit Community Cloud (Gratis):**
   - Buka [share.streamlit.io](https://share.streamlit.io) → **Create app** → pilih repo `kayeprojects/kidney-ct-uap`, branch `master`, **Main file path:** `streamlit_app.py`.
   - Klik **Advanced settings**:
     - **Python version:** pilih **`3.12`** atau **`3.13`** (sesuai wheel `tensorflow-cpu>=2.22.0` & `keras>=3.15.1`).
     - **Secrets:** tambahkan:
       ```toml
       HF_MODEL_REPO = "<username>/kidney-ct-uap-models"
       ```
   - Klik **Deploy!** Aplikasi akan otomatis mengunduh bobot `.keras` pada startup pertama, men-cache model di memori, dan langsung aktif dengan UI **Scientific Minimalism + Bento**.
