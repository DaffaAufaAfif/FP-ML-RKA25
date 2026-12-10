"""Konfigurasi global proyek two-stage wildfire prediction.

PLAN.md adalah sumber kebenaran. Modul ini mengumpulkan path, seed, nama target,
dan daftar varian fitur agar konsisten di seluruh notebook.
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Path
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
TABLES_DIR = OUTPUTS_DIR / "tables"
MODELS_DIR = OUTPUTS_DIR / "model"
CACHE_DIR = OUTPUTS_DIR / "cache"
LOGS_DIR = PROJECT_ROOT / "logs"

for _d in (DATA_DIR, PROCESSED_DIR, FIGURES_DIR, TABLES_DIR, MODELS_DIR, CACHE_DIR, LOGS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

RAW_DATA_PATH = DATA_DIR / "final_dataset.csv"
TRAIN_PATH = PROCESSED_DIR / "train.parquet"
TEST_PATH = PROCESSED_DIR / "test.parquet"
SPLIT_INDICES_PATH = PROCESSED_DIR / "split_indices.json"

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
N_SPLITS = 5
TEST_SIZE = 0.20
GRID_DEG = 5

# Flag: jika False, notebook memuat cache (best params, OOF, model) bila ada.
FORCE_RETRAIN = os.environ.get("FORCE_RETRAIN", "0") == "1"

# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------
TARGET_CLS = "occured"   # typo asli dataset, jangan di-rename
TARGET_REG = "frp"       # MW

# ---------------------------------------------------------------------------
# Fitur
# ---------------------------------------------------------------------------
FEATURES_BASE = [
    "daynight_N",
    "lat",
    "lon",
    "fire_weather_index",
    "pressure_mean",
    "wind_direction_mean",
    "wind_direction_std",
    "solar_radiation_mean",
    "dewpoint_mean",
    "cloud_cover_mean",
    "evapotranspiration_total",
    "humidity_min",
    "temp_mean",
    "temp_range",
    "wind_speed_max",
]

FEATURES_NO_DAYNIGHT = [f for f in FEATURES_BASE if f != "daynight_N"]
FEATURES_NO_COORDS = [f for f in FEATURES_BASE if f not in ("lat", "lon")]
FEATURES_WINDCYC = [f for f in FEATURES_BASE if f != "wind_direction_mean"] + [
    "wind_dir_sin",
    "wind_dir_cos",
]

BINARY_FEATURES = ["daynight_N"]

# Metadata non-fitur yang tetap disimpan di parquet
METADATA_COLS = [TARGET_CLS, TARGET_REG, "daynight_N", "geo_group"]

MODEL_NAMES = ["logistic", "random_forest", "xgboost", "extra_trees", "lightgbm"]
MODEL_LABELS = {
    "logistic": "Logistic Regression",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "extra_trees": "Extra Trees",
    "lightgbm": "LightGBM",
    "ridge": "Ridge Regression",
    "linear": "Linear Regression",
}


def assert_no_leakage(features) -> None:
    """Pastikan kolom target tidak bocor ke daftar fitur."""
    forbidden = {TARGET_CLS, TARGET_REG}
    leaked = forbidden.intersection(set(features))
    assert not leaked, f"Target leakage terdeteksi pada fitur: {sorted(leaked)}"


# Validasi segera saat import
for _fs in (FEATURES_BASE, FEATURES_NO_DAYNIGHT, FEATURES_NO_COORDS, FEATURES_WINDCYC):
    assert_no_leakage(_fs)

assert len(FEATURES_BASE) == 15, len(FEATURES_BASE)
assert len(FEATURES_NO_DAYNIGHT) == 14, len(FEATURES_NO_DAYNIGHT)
assert len(FEATURES_NO_COORDS) == 13, len(FEATURES_NO_COORDS)
assert len(FEATURES_WINDCYC) == 16, len(FEATURES_WINDCYC)
