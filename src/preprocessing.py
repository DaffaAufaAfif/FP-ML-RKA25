"""Preprocessing: geo group, wind cyclic, split, fold CV, dan pipeline sklearn.

Semua logika yang dipakai lebih dari satu notebook berada di sini.
Indeks fold disimpan sebagai posisi baris (0-based) ke dalam DataFrame yang
bersangkutan agar deterministik dan mudah dimuat ulang.
"""
from __future__ import annotations

import json
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    BINARY_FEATURES,
    FEATURES_BASE,
    GRID_DEG,
    N_SPLITS,
    SEED,
    SPLIT_INDICES_PATH,
    TARGET_CLS,
    TARGET_REG,
    TEST_SIZE,
    TRAIN_PATH,
    TEST_PATH,
)


# ---------------------------------------------------------------------------
# Feature engineering ringan
# ---------------------------------------------------------------------------
def add_geo_group(df: pd.DataFrame, grid_deg: int = GRID_DEG) -> pd.DataFrame:
    """Buat kolom geo_group dari sel grid grid_deg x grid_deg derajat."""
    df = df.copy()
    df["geo_group"] = (
        "g"
        + np.floor(df["lat"] / grid_deg).astype(int).astype(str)
        + "_"
        + np.floor(df["lon"] / grid_deg).astype(int).astype(str)
    )
    return df


def add_wind_cyclic(df: pd.DataFrame) -> pd.DataFrame:
    """Tambahkan wind_dir_sin/cos dari wind_direction_mean (derajat)."""
    df = df.copy()
    theta = np.deg2rad(df["wind_direction_mean"].values)
    df["wind_dir_sin"] = np.sin(theta)
    df["wind_dir_cos"] = np.cos(theta)
    return df


def make_strat_key(df: pd.DataFrame) -> pd.Series:
    """Kunci stratifikasi occured x daynight_N."""
    return (
        df[TARGET_CLS].astype(int).astype(str)
        + "_"
        + df["daynight_N"].astype(int).astype(str)
    )


# ---------------------------------------------------------------------------
# Split & CV
# ---------------------------------------------------------------------------
def make_split(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Hold-out test 20% stratified pada occured x daynight_N. Index di-reset."""
    strat = make_strat_key(df)
    train_idx, test_idx = train_test_split(
        np.arange(len(df)), test_size=TEST_SIZE, random_state=SEED,
        shuffle=True, stratify=strat.values,
    )
    train_idx = np.sort(train_idx)
    test_idx = np.sort(test_idx)
    train = df.iloc[train_idx].reset_index(drop=True)
    test = df.iloc[test_idx].reset_index(drop=True)
    return train, test, train_idx, test_idx


def make_stage1_folds(train: pd.DataFrame) -> List[Tuple[np.ndarray, np.ndarray]]:
    """5-Fold Stratified pada train, stratify occured x daynight_N."""
    strat = make_strat_key(train)
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    folds = []
    for tr, va in skf.split(np.zeros(len(train)), strat.values):
        folds.append((np.sort(tr), np.sort(va)))
    return folds


def make_stage2_folds(
    train: pd.DataFrame, stage1_folds: List[Tuple[np.ndarray, np.ndarray]]
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Fold Stage 2 tersinkronisasi: filter fold Stage 1 ke (occured==1 & frp>0).

    Mengembalikan (stage2_folds, stage2_positions) di mana stage2_positions adalah
    posisi baris train yang menjadi anggota subset Stage 2.
    """
    mask = (train[TARGET_CLS] == 1) & (train[TARGET_REG] > 0)
    stage2_positions = np.where(mask.values)[0]
    train_to_s2 = np.full(len(train), -1, dtype=int)
    train_to_s2[stage2_positions] = np.arange(len(stage2_positions))

    folds = []
    for tr, va in stage1_folds:
        tr2 = train_to_s2[tr]
        va2 = train_to_s2[va]
        tr2 = np.sort(tr2[tr2 >= 0])
        va2 = np.sort(va2[va2 >= 0])
        folds.append((tr2, va2))
    return folds, stage2_positions


def make_spatial_folds(train: pd.DataFrame) -> List[Tuple[np.ndarray, np.ndarray]]:
    """GroupKFold 5-fold berdasarkan geo_group (hanya pada train)."""
    gkf = GroupKFold(n_splits=N_SPLITS)
    folds = []
    for tr, va in gkf.split(train, groups=train["geo_group"].values):
        folds.append((np.sort(tr), np.sort(va)))
    return folds


def _map_folds(
    folds: List[Tuple[np.ndarray, np.ndarray]], n_train: int, stage2_positions: np.ndarray
) -> List[Tuple[np.ndarray, np.ndarray]]:
    train_to_s2 = np.full(n_train, -1, dtype=int)
    train_to_s2[stage2_positions] = np.arange(len(stage2_positions))
    out = []
    for tr, va in folds:
        tr2 = train_to_s2[tr]
        va2 = train_to_s2[va]
        out.append((np.sort(tr2[tr2 >= 0]), np.sort(va2[va2 >= 0])))
    return out


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def build_linear_pipeline(feature_names: List[str]) -> Pipeline:
    """Imputer + scaler untuk kontinu, passthrough untuk biner."""
    binary = [f for f in feature_names if f in BINARY_FEATURES]
    continuous = [f for f in feature_names if f not in BINARY_FEATURES]
    transformers = []
    if continuous:
        transformers.append(("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), continuous))
    if binary:
        transformers.append(("bin", SimpleImputer(strategy="most_frequent"), binary))
    ct = ColumnTransformer(transformers, remainder="drop")
    return Pipeline([("prep", ct)])


def build_tree_pipeline(feature_names: List[str]) -> Pipeline:
    """Imputer median saja, tanpa scaling."""
    return Pipeline([("prep", SimpleImputer(strategy="median"))])


# ---------------------------------------------------------------------------
# Target transform
# ---------------------------------------------------------------------------
def to_z(frp):
    return np.log1p(np.asarray(frp, dtype=float))


def from_z(z):
    return np.maximum(0.0, np.expm1(np.asarray(z, dtype=float)))


# ---------------------------------------------------------------------------
# Ground truth End-to-End
# ---------------------------------------------------------------------------
def e2e_ground_truth(
    occured, frp
) -> Tuple[np.ndarray, np.ndarray]:
    """Ground truth End-to-End (E2E) untuk seluruh baris.

    Definisi: FRP = ``frp`` jika ``occured == 1``, selain itu ``0.0`` MW.
    Baris anomali (``occured == 1`` dan ``frp == 0``) dikeluarkan dari metrik
    E2E, sehingga dikembalikan sebagai ``valid_mask == False``.

    Returns
    -------
    y_e2e : np.ndarray
        Target E2E (MW) untuk setiap baris (baris anomali tetap bernilai 0).
    valid_mask : np.ndarray
        Boolean mask; gunakan untuk memfilter ``y_e2e`` dan prediksi sebelum
        menghitung metrik E2E.
    """
    occ = np.asarray(occured, dtype=int)
    f = np.maximum(0.0, np.asarray(frp, dtype=float))
    y_e2e = np.where(occ == 1, f, 0.0)
    valid_mask = ~((occ == 1) & (f == 0))
    return y_e2e, valid_mask


# ---------------------------------------------------------------------------
# Persist split
# ---------------------------------------------------------------------------
def build_and_save(df: pd.DataFrame) -> Dict[str, object]:
    """Bangun split, fold, simpan parquet + split_indices.json."""
    df = add_geo_group(df)
    df = add_wind_cyclic(df)

    train, test, train_idx, test_idx = make_split(df)
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    stage1_folds = make_stage1_folds(train)
    stage2_folds, stage2_positions = make_stage2_folds(train, stage1_folds)
    spatial_stage1 = make_spatial_folds(train)
    spatial_stage2 = _map_folds(spatial_stage1, len(train), stage2_positions)

    split = {
        "seed": SEED,
        "n_splits": N_SPLITS,
        "test_size": TEST_SIZE,
        "train_index": train_idx.tolist(),
        "test_index": test_idx.tolist(),
        "stage2_train_positions": stage2_positions.tolist(),
        "stage1_folds": [[tr.tolist(), va.tolist()] for tr, va in stage1_folds],
        "stage2_folds": [[tr.tolist(), va.tolist()] for tr, va in stage2_folds],
        "spatial_stage1_folds": [[tr.tolist(), va.tolist()] for tr, va in spatial_stage1],
        "spatial_stage2_folds": [[tr.tolist(), va.tolist()] for tr, va in spatial_stage2],
    }
    SPLIT_INDICES_PATH.write_text(json.dumps(split))
    train.to_parquet(TRAIN_PATH, index=False)
    test.to_parquet(TEST_PATH, index=False)
    return split
