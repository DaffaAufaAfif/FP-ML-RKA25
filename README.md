# Prediksi Terjadi Kebakaran Hutan dan Intensitasnya

**Final Project Pembelajaran Mesin (Semester 3) — Kelompok 5 (`FP-ML-RKA25`)**

## Anggota Kelompok

| Nama | NRP |
| :--- | :--- |
| Daffa A. Afif | 5054251022 |
| Raihan Nurhakim | 5054251030 |
| Farid | 5054251042 |
| Mahardika Indra P. I. | 5054251045 |
| Rayyan | 5054251051 |

---

## Dataset: Global Wildfire Dataset

### Deskripsi Dataset
Dataset ini memuat data lingkungan dan meteorologi sepanjang tahun **2023** tanpa *missing values*, terdiri dari **17 kolom** dan **118.858 baris** bertipe numerik (`float64`).

- Data *Fire Radiative Power* (`frp`) bersumber dari **NASA FIRMS VIIRS SNPP**.
- Parameter meteorologi lainnya berasal dari **Open-Meteo**.
- Dataset juga dilengkapi koordinat geografis, indikator waktu siang/malam, serta penanda biner kejadian kebakaran.

### Karakteristik Dataset
- **Jumlah sampel:** 118.858 baris data
- **Total kolom:** 17 kolom
- **Fitur input:** 15 fitur prediktor sebelum kebakaran (tidak termasuk target)
- **Target klasifikasi:** `occured` (2 kelas: `0` dan `1`)
- **Target regresi:** `frp`
- **Kualitas data:** Tidak ada *missing values* dan tidak ada *duplicate rows*

### Distribusi Kelas (`occured`)

| Class | Keterangan | Jumlah | Persentase |
| :---: | :--- | :---: | :---: |
| `0` | No Fire | 59.406 | 49.98% |
| `1` | Fire | 59.452 | 50.02% |

Distribusi kedua kelas hampir seimbang, sehingga dataset tidak menunjukkan masalah *class imbalance* yang signifikan.

### Input Features (15 Fitur)

| Kategori | Fitur |
| :--- | :--- |
| **Geographic** | `lat`, `lon` |
| **Weather** | `temp_mean`, `temp_range`, `humidity_min`, `dewpoint_mean`, `cloud_cover_mean` |
| **Wind** | `wind_speed_max`, `wind_direction_mean`, `wind_direction_std` |
| **Environmental** | `fire_weather_index`, `solar_radiation_mean` |
| **Other** | `daynight_N`, `pressure_mean`, `evapotranspiration_total` |

---

## Problem Definition & Project Objectives

Proyek ini menggunakan pendekatan sistem dua tahap (*two-stage pipeline*):

1. **Stage 1 — Wildfire Occurrence Prediction (Klasifikasi)**
   - **Target:** `occured` (`0` = *No Confirmed Wildfire*, `1` = *Confirmed Wildfire*)
   - **Tujuan:** Memprediksi apakah suatu observasi merupakan kebakaran terkonfirmasi berdasarkan 15 fitur sebelum kebakaran.

2. **Stage 2 — Wildfire Intensity Prediction (Regresi)**
   - **Target:** `frp` (*Fire Radiative Power*) dalam Megawatts (MW)
   - **Tujuan:** Memperkirakan nilai FRP ketika kebakaran terkonfirmasi (`occured = 1`). Model regresi dilatih hanya menggunakan data dengan `occured = 1` dan `FRP > 0`.

---

## Alur Sistem (Flowchart)

```mermaid
flowchart TD
    A["Input Dataset<br/>(15 fitur input, 118.858 rows)"] --> B["Data Preprocessing<br/>(15 pre-ignition features, data splitting)"]
    B --> C["Stage 1: Classification<br/>(Base ML, Boosting, Bagging)"]
    C --> C_eval["Eval Metrics (Stage 1)"]
    C --> D{"Occured?"}
    D -- "No (0)" --> E["Stage 2 Skipped<br/>(No confirmed fire)"]
    D -- "Yes (1)" --> F["Stage 2: Regression<br/>(Base ML, Boosting, Bagging)"]
    F --> F_eval["Eval Metrics (Stage 2)"]
    E --> G["Final Prediction<br/>(Wildfire occurrence probability + predicted intensity in MW)"]
    F --> G
```

---

## Machine Learning Methods

Kelima algoritma dibandingkan menggunakan dataset, pembagian data, dan metrik evaluasi yang sama untuk memastikan perbandingan yang adil:

1. **Logistic Regression** — Model baseline interpretatif untuk menguji urgensi pendekatan non-linear di tengah korelasi lemah dan multikolinearitas tinggi.
2. **Random Forest** — Mekanisme *bagging* memecah multikolinearitas cuaca, meredam *noise* label satelit, serta menjaga prediksi `frp` tetap stabil tanpa ekstrapolasi ekstrem.
3. **XGBoost** — Pertumbuhan *depth-wise* dengan regularisasi L1/L2 menangkap interaksi cuaca-lokasi secara stabil sekaligus menahan *overfitting* koordinat dan *outlier* `frp`.
4. **Extra Trees** — *Extremely Randomized Trees* memilih threshold split secara acak dan melatih tiap pohon pada seluruh data train, meredam varians/*noise* Stage 2 serta tetap ringan secara komputasi.
5. **LightGBM** — Pohon *leaf-wise* berbasis histogram mempercepat *tuning*, tajam menangkap interaksi lokal spesifik, dan menjaga stabilitas distribusi *skewed* lewat *Huber loss*.

---

## Skenario Uji Coba & Metode Validasi

### Skenario Uji Coba

| # | Skenario | Tujuan |
| :---: | :--- | :--- |
| 1 | Baseline comparison | Membandingkan lima algoritma |
| 2 | Hyperparameter tuning | Mencari parameter terbaik |
| 3 | Threshold optimization | Mengoptimalkan deteksi kebakaran |
| 4 | Nighttime evaluation | Menguji kemampuan deteksi pada malam hari |
| 5 | Spatial validation | Menguji generalisasi ke lokasi geografis berbeda |
| 6 | Feature importance | Mengidentifikasi fitur penting |
| 7 | Regression evaluation | Mengukur ketepatan prediksi intensitas FRP |
| 8 | End-to-end evaluation | Mengevaluasi keseluruhan sistem dua tahap |

### Metode Validasi
1. **Stratified train/test split**
2. **Stratified cross-validation**
3. **Spatial GroupKFold** — untuk pengujian generalisasi geografis

---

## Evaluation Metrics

### Stage 1: Classification
- **Primary Metric: ROC-AUC** — Independen terhadap *threshold* dan adil untuk target seimbang (50.02% / 49.98%).
- **ROC-AUC:** Kemampuan ranking kelas.
- **F1 & F2-score:** Deteksi kebakaran (F2 mengutamakan *recall*).
- **Brier & Log-Loss:** Kalibrasi probabilitas.
- **Nighttime PR-AUC:** Deteksi di malam hari.
- **Spatial GroupKFold AUC:** Generalisasi spasial.

### Stage 2: Regression
- **Primary Metric: RMSLE** — Adil untuk rentang FRP 0.2–1.056 MW (*skew* +4.98) dan tidak didominasi *megafire*.
- **RMSLE:** Kesalahan relatif pada skala `log1p(frp)`.
- **MdAE & MAE (MW):** Kesalahan tipikal dan rata-rata.
- **Spearman ρ:** Ketepatan urutan intensitas kebakaran.
- **R² (`log1p`):** Proporsi variasi yang dijelaskan.
