<div align="center">

# Prediksi Terjadi Kebakaran Hutan dan Intensitasnya (*Two-Stage Wildfire Prediction*)

**Final Project Pembelajaran Mesin (Semester 3) — Kelompok 5 (`FP-ML-RKA25`)**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-ML%20Pipeline-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![LightGBM](https://img.shields.io/badge/LightGBM-Boosting-2E8B57)](https://lightgbm.readthedocs.io/)
[![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-EB5B25)](https://xgboost.readthedocs.io/)
[![Pipeline](https://img.shields.io/badge/Architecture-Two--Stage%20Hurdle-4C72B0)](#problem-definition--arsitektur-sistem)

Sistem prediksi dua tahap berbasis data lingkungan dan meteorologi global untuk mendeteksi kejadian kebakaran hutan (**Stage 1: Classification**) serta memperkirakan intensitas *Fire Radiative Power* (**Stage 2: Regression**).

</div>

---

## Daftar Isi

- [Ringkasan Hasil Utama](#ringkasan-hasil-utama)
- [Problem Definition & Arsitektur Sistem](#problem-definition--arsitektur-sistem)
- [Dataset & Fitur](#dataset--fitur)
- [Metode & Algoritma](#metode--algoritma)
- [Skenario Pengujian & Metrik Evaluasi](#skenario-pengujian--metrik-evaluasi)
- [Hasil Eksperimen & Visualisasi](#hasil-eksperimen--visualisasi)
- [Struktur Proyek](#struktur-proyek)
- [Instalasi & Cara Menjalankan](#instalasi--cara-menjalankan)
- [Tim Pengembang — Peran & Tanggung Jawab](#tim-pengembang--peran--tanggung-jawab)

---

## Ringkasan Hasil Utama

> **Model terbaik saat ini (berdasarkan evaluasi holdout test 20% — 23.772 sampel pada `X_Final_two_stage_pipeline.ipynb`):**
> - **Stage 1 — Classification (`occured`):** **LightGBM** meraih **ROC-AUC = `0.7282`** (`PR-AUC = 0.6983`, `F1 = 0.6881`, `F2 = 0.7198` pada threshold default `0.50`, serta `Recall = 98.21%` pada `tau_f2 = 0.175`).
> - **Stage 2 — Regression (`frp`, MW):** **LightGBM** meraih **RMSLE = `0.7611`** (`MdAE = 8.354 MW`, `Spearman ρ = 0.3038`, `R² log1p = 0.1235`).
> - **End-to-End Two-Stage Pipeline:** Kombinasi **LightGBM $\rightarrow$ LightGBM** menghasilkan **RMSLE End-to-End terendah = `1.7673`** (`MdAE = 8.288 MW`, `Spearman ρ = 0.3610`), mengungguli seluruh pasangan model lain pada matriks `Stage 1 × Stage 2`.

---

## Eksperimen Branch `direct-regression` (1-Stage: Direct FRP $\rightarrow$ Keputusan Kebakaran)

Branch ini menguji hipotesis **langsung skip ke regresi**: alih-alih memisahkan Stage 1 (Klasifikasi) dan Stage 2 (Regresi), satu model regresi dilatih pada seluruh data untuk langsung memprediksi `frp` (MW), lalu keputusan kebakaran (`occured` 0/1) diambil melalui *thresholding* $\widehat{\text{FRP}} \ge \tau_{\text{FRP}}$ (dengan $\tau_{\text{FRP}}$ dioptimasi murni pada prediksi 5-Fold OOF).

- **Implementasi:** [`src/direct_regression.py`](src/direct_regression.py) & [`notebooks/X_Direct_Regression_Pipeline.ipynb`](notebooks/X_Direct_Regression_Pipeline.ipynb)
- **Dua Formulasi Target yang Diuji:**
  1. `zero_inflated_frp`: target `frp` untuk `occured == 1` dan `0.0 MW` untuk `occured == 0` (mengoptimalkan target E2E yang persis sama dengan Two-Stage Pipeline dalam 1 tahap).
  2. `raw_frp`: target `frp` mentah untuk seluruh baris tanpa menggunakan label `occured` saat pelatihan regresi.

### Perbandingan Head-to-Head — 3 Skenario Uji (Holdout Test: `23.772` Open / `11.889` Closed Fire-Only)

| Pendekatan | Model Terbaik | Comp 1: Bebas (Open E2E RMSLE) | Comp 1: Open Spearman $\rho$ | Comp 2: Tertutup (Closed Fire-Only RMSLE) | Comp 2: Closed MdAE (MW) | Comp 3: Cls ROC-AUC | Comp 3: Cls F1 | Comp 3: Night PR-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Two-Stage Hurdle (Baseline)** | Extra Trees $\rightarrow$ Extra Trees | 1.7590 | 0.3659 | **0.7294** | 7.450 | **0.7359** | **0.6888** | 0.4783 |
| **Direct Reg (`zero_inflated_frp`)** | Random Forest ($\tau=3.18\text{ MW}$) | **1.4253** | **0.4226** | 1.4613 | 10.583 | 0.7303 | 0.6852 | **0.4838** |
| **Direct Reg (`raw_frp`)** | Random Forest ($\tau=10.00\text{ MW}$) | 1.6755 *(gated)* | 0.3829 | 0.8233 | **6.151** | 0.7140 | 0.6868 | 0.4830 |

> **Temuan Kunci (3 Perbandingan):**
> 1. **Perbandingan Bebas (Open End-to-End, seluruh `23.772` baris):** Direct Regression (`zero_inflated_frp`) menurunkan **E2E RMSLE hingga ~19%** (`1.4253` vs `1.7590` Two-Stage) karena tidak terkena penalti *hard routing* dari kesalahan Stage 1.
> 2. **Perbandingan Tertutup (Closed Fire-Only, 100% dijamin `occured == 1` — `11.889` baris):** Regressor Two-Stage yang langsung memprediksi tanpa Stage 1 unggul jauh (**RMSLE `0.7294`** vs `1.4613` pada `zero_inflated_frp` dan `0.8233` pada `raw_frp`) karena dilatih murni pada sampel kebakaran tanpa *shrinkage bias* menuju 0 MW.
> 3. **Keputusan Kebakaran (`occured` — Direct FRP vs Stage 1 Classification):** Thresholding dari `zero_inflated_frp` meraih **ROC-AUC = `0.7303`** (hanya terpaut `0.0056` dari Stage 1 Extra Trees `0.7359`) dan **Night PR-AUC = `0.4838`** (sedikit mengungguli Two-Stage `0.4783`).

![Perbandingan Head-to-Head Direct Regression vs Two-Stage](outputs/figures/direct_reg_vs_twostage_comparison.png)

---

## Problem Definition & Arsitektur Sistem

Proyek ini menggunakan pendekatan **Two-Stage Hurdle Pipeline** untuk memisahkan keputusan deteksi kejadian kebakaran dari estimasi intensitas energinya:

1. **Stage 1 — Wildfire Occurrence Prediction (Klasifikasi)**
   - **Target:** `occured` (`0` = *No Confirmed Wildfire*, `1` = *Confirmed Wildfire*)
   - **Tujuan:** Memprediksi apakah suatu observasi merupakan kebakaran terkonfirmasi berdasarkan 15 fitur pra-kebakaran (*pre-ignition features*).
2. **Stage 2 — Wildfire Intensity Prediction (Regresi)**
   - **Target:** `frp` (*Fire Radiative Power*) dalam Megawatts (MW), dimodelkan pada skala $z = \ln(1 + \text{frp})$ lalu dikembalikan ke MW via $\max(0, e^z - 1)$.
   - **Tujuan:** Memperkirakan intensitas FRP **hanya** pada data yang terdeteksi kebakaran (`pred_occured == 1`). Data yang diprediksi `0` langsung ditetapkan `FRP = 0.0 MW` (*skip Stage 2*).

```mermaid
flowchart TD
    A["Input Dataset<br/>(15 pre-ignition features, 118.858 rows)"] --> B["Data Preprocessing & Split<br/>(Stratified 80/20, geo_group, wind cyclic)"]
    B --> C["Stage 1: Classification<br/>(LogRes, RF, ExtraTrees, XGBoost, LightGBM)"]
    C --> C_eval["Eval Stage 1<br/>(ROC-AUC, F1/F2, Night PR-AUC)"]
    C --> D{"Predicted Occured?<br/>(Best Stage 1 Model)"}
    D -- "No (0)" --> E["Skip Stage 2<br/>Set FRP = 0.0 MW"]
    D -- "Yes (1)" --> F["Stage 2: Regression<br/>(Ridge, RF, ExtraTrees, XGBoost, LightGBM)"]
    F --> F_eval["Eval Stage 2<br/>(RMSLE, MdAE, MAE, Spearman)"]
    E --> G["Final End-to-End Output<br/>(Occurrence Probability + Predicted FRP in MW)"]
    F --> G
```

---

## Dataset & Fitur

### Karakteristik Global Wildfire Dataset (2023)
- **Sumber:** Data *Fire Radiative Power* (`frp`) dari **NASA FIRMS VIIRS SNPP** dan parameter meteorologi dari **Open-Meteo**.
- **Dimensi:** **118.858 baris** × **17 kolom** (15 fitur prediktor + 2 target), seluruhnya numerik (`float64`).
- **Kualitas Data:** **0** *missing values* dan **0** *duplicate rows*.
- **Pembagian Data:** Stratified holdout split **80% Train (95.086 baris)** / **20% Test (23.772 baris)** berdasarkan kombinasi `occured × daynight_N` (`SEED = 42`).

### Distribusi Kelas Target (`occured`)

| Class | Keterangan | Jumlah | Persentase |
| :---: | :--- | :---: | :---: |
| `0` | No Fire | 59.406 | 49.98% |
| `1` | Fire | 59.452 | 50.02% |

Distribusi kelas hampir seimbang (*balanced*), sehingga tidak memerlukan *resampling* sintetis.

### Daftar 15 Fitur Input (`FEATURES_BASE`)

| Kategori | Fitur |
| :--- | :--- |
| **Geographic** | `lat`, `lon` |
| **Weather** | `temp_mean`, `temp_range`, `humidity_min`, `dewpoint_mean`, `cloud_cover_mean` |
| **Wind** | `wind_speed_max`, `wind_direction_mean`, `wind_direction_std` |
| **Environmental** | `fire_weather_index`, `solar_radiation_mean` |
| **Other** | `daynight_N`, `pressure_mean`, `evapotranspiration_total` |

---

## Metode & Algoritma

Lima keluarga algoritma dibandingkan menggunakan dataset, pembagian data, dan metrik evaluasi yang sama:

| # | Algoritma | Stage 1 (Classification) | Stage 2 (Regression) | Karakteristik Utama |
| :-: | :--- | :--- | :--- | :--- |
| 1 | **Linear Baseline** | Logistic Regression (+ Spline) | Linear Regression (Ridge + Poly) | Model baseline interpretatif untuk menguji urgensi pendekatan non-linear di tengah multikolinearitas cuaca. |
| 2 | **Random Forest** | `RandomForestClassifier` | `RandomForestRegressor` | *Bagging* untuk meredam *noise* label satelit dan menjaga stabilitas prediksi tanpa ekstrapolasi ekstrem. |
| 3 | **Extra Trees** | `ExtraTreesClassifier` | `ExtraTreesRegressor` | *Extremely Randomized Trees* dengan pemilihan split acak untuk mengurangi variansi dan mempercepat pelatihan. |
| 4 | **XGBoost** | `XGBClassifier` | `XGBRegressor` | *Depth-wise gradient boosting* dengan regularisasi L1/L2 untuk menangkap interaksi cuaca–lokasi secara stabil. |
| 5 | **LightGBM** | `LGBMClassifier` | `LGBMRegressor` (Huber) | *Leaf-wise histogram boosting* yang cepat di-tuning, tajam menangkap interaksi lokal, dan tangguh terhadap distribusi *skewed* `frp`. |

### Metode Validasi
1. **Stratified Train/Test Split (80/20)** pada `occured × daynight_N`.
2. **Stratified 5-Fold Cross-Validation** (sinkron antara Stage 1 dan subset Stage 2 `occured == 1 & frp > 0`).
3. **Spatial GroupKFold (5-Fold)** berbasis grid geografis `5° × 5°` (`geo_group`) untuk menguji generalisasi spasial.

---

## Skenario Pengujian & Metrik Evaluasi

### 8 Skenario Uji Coba

| # | Skenario | Tujuan |
| :-: | :--- | :--- |
| 1 | **Baseline comparison** | Membandingkan performa seluruh algoritma pada holdout test yang sama |
| 2 | **Hyperparameter tuning** | Mencari dan meninjau konfigurasi parameter terbaik tiap model |
| 3 | **Threshold optimization** | Menguji trade-off `default (0.50)`, `tau_f1`, dan `tau_f2` untuk deteksi kebakaran |
| 4 | **Nighttime evaluation** | Menguji ketangguhan deteksi dan prediksi FRP pada malam hari (`daynight_N = 1`) |
| 5 | **Spatial validation** | Menguji generalisasi pada 3 zona lintang (`Tropis`, `Subtropis/Temp`, `Boreal`) & stabilitas lintas `geo_group` |
| 6 | **Feature importance** | Mengidentifikasi fitur paling berpengaruh via *Unified Permutation Importance* & SHAP |
| 7 | **Regression evaluation** | Mengukur ketepatan prediksi intensitas FRP termasuk breakdown per tier (`<10 MW`, `10–50 MW`, `>50 MW`) |
| 8 | **End-to-end evaluation** | Mengevaluasi seluruh matriks kombinasi `(Stage 1 × Stage 2)` sebagai satu sistem utuh |

### Metrik Evaluasi
- **Stage 1 (Classification):**
  - **Primary Metric:** **ROC-AUC** (independen terhadap threshold dan adil untuk kelas seimbang).
  - **Secondary Metrics:** PR-AUC, F1 & F2-score, Precision, Recall, Brier Score, Log-Loss, dan Nighttime PR-AUC.
- **Stage 2 (Regression):**
  - **Primary Metric:** **RMSLE** (adil untuk rentang FRP `0.2–1.056 MW` dengan *skew* `+4.98` dan tidak didominasi *megafire*).
  - **Secondary Metrics:** MdAE (MW), MAE (MW), Spearman $\rho$, dan $R^2$ (`log1p`).

---

## Hasil Eksperimen & Visualisasi

### Perbandingan Stage 1 — Classification (Holdout Test, Threshold = `0.50`)

| Model | Status | ROC-AUC | PR-AUC | Accuracy | F1 | F2 | Brier | Night PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** | Loaded | **0.7282** | **0.6983** | **0.6632** | **0.6881** | 0.7198 | **0.2077** | **0.4467** |
| **XGBoost** | Loaded | 0.7202 | 0.6899 | 0.6569 | 0.6853 | **0.7209** | 0.2099 | 0.4389 |
| **Logistic Regression** | Loaded | 0.6942 | 0.6639 | 0.6373 | 0.6682 | 0.7039 | 0.2175 | 0.2824 |
| **Random Forest** | *Pending `.joblib`* | — | — | — | — | — | — | — |
| **Extra Trees** | *Pending `.joblib`* | — | — | — | — | — | — | — |

### Perbandingan Stage 2 — Regression (Routed oleh Best Stage 1: LightGBM)

> Routing oleh **LightGBM** (`threshold = 0.50`): **9.996 baris (42.05%)** ditandai `0` (langsung `FRP = 0.0 MW`), dan **13.776 baris (57.95%)** ditandai `1` (masuk ke Stage 2).

| Model | Status | RMSLE (Stage 2) | MdAE (MW) | MAE (MW) | Spearman $\rho$ | $R^2$ (`log1p`) | RMSLE (E2E) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** | Loaded | **0.7611** | **8.354** | **19.217** | **0.3038** | **0.1235** | **1.7673** |
| **XGBoost** | Loaded | 0.7647 | 8.428 | 19.274 | 0.2894 | 0.1154 | 1.7688 |
| **Linear Regression (Ridge)** | Loaded | 0.7872 | 8.700 | 19.637 | 0.2105 | 0.0626 | 1.7718 |
| **Random Forest** | *Pending `.joblib`* | — | — | — | — | — | — |
| **Extra Trees** | *Pending `.joblib`* | — | — | — | — | — | — |

### Efek 3 Mode Threshold (`default_0.5`, `tau_f1`, `tau_f2`) — Best Stage 1 (LightGBM)

| Mode Threshold | Nilai $\tau$ | Pred `0` (Skip S2) | Pred `1` (Masuk S2) | Precision | Recall | F1 | F2 | RMSLE E2E (+LightGBM) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`default_0.5`** | `0.500` | 9.996 (42.05%) | 13.776 (57.95%) | **0.6410** | 0.7426 | 0.6881 | 0.7198 | **1.7673** |
| **`tau_f1`** | `0.350` | 4.937 (20.77%) | 18.835 (79.23%) | 0.5877 | 0.9310 | **0.7206** | 0.8336 | 1.8195 |
| **`tau_f2`** | `0.175` | 2.679 (11.27%) | 21.093 (88.73%) | 0.5536 | **0.9821** | 0.7081 | **0.8504** | 1.9115 |

<details>
<summary><b>Lihat Grafik Perbandingan Model (Stage 1, Stage 2, dan Matriks End-to-End)</b></summary>

#### Perbandingan Stage 1 (Classification)
![Perbandingan Model Stage 1](outputs/figures/pipeline_comparison_stage1.png)

#### Perbandingan Stage 2 (Regression)
![Perbandingan Model Stage 2](outputs/figures/pipeline_comparison_stage2.png)

#### Matriks RMSLE End-to-End (Stage 1 × Stage 2)
![Matriks RMSLE End-to-End](outputs/figures/scenario8_e2e_matrix_heatmap.png)

</details>

---

## Struktur Proyek

```text
FP-ML-RKA25/
├── data/
│   ├── final_dataset.csv                         # Dataset mentah (118.858 x 17)
│   └── processed/
│       ├── train.parquet                         # Holdout train (80%)
│       ├── test.parquet                          # Holdout test (20%)
│       └── split_indices.json                    # Indeks split & 5-fold CV deterministik
├── src/
│   ├── config.py                                 # Path global, seed, fitur, target
│   ├── preprocessing.py                          # Geo-grid, wind cyclic, split, transformasi log1p
│   └── viz.py                                    # Helper visualisasi & penyimpanan tabel/grafik
├── notebooks/
│   ├── 01_eda.ipynb                              # Exploratory Data Analysis
│   ├── 02_preprocessing.ipynb                    # Pembuatan split & validasi preprocessing
│   ├── classification_LogisticRegression.ipynb   # Stage 1: Logistic Regression
│   ├── classification_RandomForest.ipynb         # Stage 1: Random Forest
│   ├── classification_ExtraTreesClassifier.ipynb # Stage 1: Extra Trees
│   ├── classification_XGBoost.ipynb              # Stage 1: XGBoost
│   ├── classification_LightGBM.ipynb             # Stage 1: LightGBM
│   ├── regression_LinearRegression.ipynb         # Stage 2: Linear Regression (Ridge)
│   ├── regression_RandomForest.ipynb             # Stage 2: Random Forest
│   ├── regression_ExtraTrees.ipynb               # Stage 2: Extra Trees
│   ├── regression_XGBoost.ipynb                  # Stage 2: XGBoost
│   ├── regression_LightGBM.ipynb                 # Stage 2: LightGBM
│   └── X_Final_two_stage_pipeline.ipynb          # Pipeline gabungan + evaluasi 8 skenario
├── outputs/
│   ├── model/ & models/                          # Model terlatih (.joblib)
│   ├── cache/                                    # Metadata threshold & cache OOF (.json, .npz)
│   ├── figures/                                  # Grafik hasil eksperimen (.png)
│   └── tables/                                   # Tabel metrik evaluasi (.csv)
├── requirements.txt
└── README.md
```

---

## Instalasi & Cara Menjalankan

### 1. Setup Environment
```bash
git clone https://github.com/DaffaAufaAfif/FP-ML-RKA25.git
cd FP-ML-RKA25

python3 -m venv .venv
source .venv/bin/activate      # Linux/macOS
# .venv\Scripts\activate       # Windows

pip install -r requirements.txt
```

### 2. Urutan Eksekusi Notebook
1. *(Opsional jika `data/processed/` sudah tersedia)* Jalankan `notebooks/01_eda.ipynb` dan `notebooks/02_preprocessing.ipynb`.
2. *(Opsional untuk melatih model yang belum diekspor)* Jalankan notebook pelatihan masing-masing model (`classification_*.ipynb` dan `regression_*.ipynb`) untuk menghasilkan file `.joblib`.
3. Jalankan **`notebooks/X_Final_two_stage_pipeline.ipynb`** untuk mengevaluasi seluruh model yang tersedia dalam satu alur *two-stage* beserta 8 skenario pengujian.
   - Atur `USE_PROCESSED_DATA = True` untuk langsung memakai `data/processed/test.parquet` (tanpa preprocessing), atau `False` untuk memproses dari `data/final_dataset.csv`.
   - Atur `THRESHOLD_MODE` ke `"default_0.5"`, `"tau_f1"`, atau `"tau_f2"` sesuai kebutuhan analisis.
   - Model yang belum memiliki `.joblib` akan otomatis menampilkan pesan peringatan dan dilewati (*skip*) tanpa menghentikan eksekusi.

---

## Tim Pengembang — Peran & Tanggung Jawab

| Nama | NRP | Peran | Tanggung Jawab Utama |
| :--- | :---: | :--- | :--- |
| **Daffa Aufa Afif** | `5054251022` | Baseline Modeler, Pipeline Integrator & Repo Maintainer | Setup repositori & dokumentasi, verifikasi keamanan dan kompatibilitas file implementasi antar anggota, pemodelan **Logistic Regression** (Stage 1) & **Linear Regression/Ridge** (Stage 2), integrasi notebook final **Two-Stage Pipeline** (`X_Final_two_stage_pipeline.ipynb`), evaluasi threshold & 8 skenario pengujian. |
| **Raihan Nurhakim** | `5054251030` | Data Engineer (EDA & Preprocessing) & Extra Trees Modeler | Eksplorasi data (`01_eda.ipynb`), perancangan pipeline preprocessing (`02_preprocessing.ipynb`), serta pemodelan **Extra Trees** (Stage 1 Classification & Stage 2 Regression). |
| **Muhammad Farid Wijdan** | `5054251042` | Boosting Modeler (LightGBM) & End-to-End Analyst | Pemodelan, hyperparameter tuning, analisis SHAP, dan evaluasi End-to-End Hurdle untuk **LightGBM** (Stage 1 & Stage 2), serta review & integrasi pull request. |
| **Mahardika Indra P. I.** | `5054251045` | Bagging Modeler (Random Forest) | Pemodelan dan evaluasi **Random Forest** untuk Stage 1 Classification (`classification_RandomForest.ipynb`) dan Stage 2 Regression (`regression_RandomForest.ipynb`). |
| **Rayyan Muhtar Ali** | `5054251051` | Boosting Modeler (XGBoost) | Pemodelan, evaluasi, dan ekspor model **XGBoost** untuk Stage 1 Classification (`classification_XGBoost.ipynb`) dan Stage 2 Regression (`regression_XGBoost.ipynb`). |
