"""Direct-to-Regression Wildfire Pipeline (1-Stage: Direct FRP -> Fire Decision).

Modul ini menyediakan logika inti untuk pendekatan Direct Regression yang
melompati tahap klasifikasi (Stage 1) dan langsung memprediksi intensitas FRP
(Fire Radiative Power, MW) pada seluruh data, kemudian mengambil keputusan
kejadian kebakaran (`occured` 0/1) melalui thresholding nilai FRP terprediksi.

Mendukung dua formulasi target:
1. `zero_inflated_frp`: target = frp jika occured == 1, else 0.0 MW
   (langsung mengoptimalkan ground-truth E2E yang sama dengan Two-Stage Pipeline).
2. `raw_frp`: target = frp mentah dari dataset untuk seluruh baris
   (tanpa menggunakan label `occured` sama sekali saat pelatihan regresi).
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    mean_absolute_error,
    median_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from xgboost import XGBRegressor

from .config import (
    CACHE_DIR,
    FEATURES_BASE,
    FORCE_RETRAIN,
    MODELS_DIR,
    SEED,
    TARGET_CLS,
    TARGET_REG,
)
from .preprocessing import (
    build_linear_pipeline,
    build_tree_pipeline,
    e2e_ground_truth,
    from_z,
    to_z,
)


TARGET_MODES = ("zero_inflated_frp", "raw_frp")
TARGET_MODE_LABELS = {
    "zero_inflated_frp": "Zero-Inflated FRP (occured=0 -> 0 MW)",
    "raw_frp": "Raw FRP (tanpa label occured saat training)",
}

DIRECT_MODEL_SPECS: List[Dict[str, str]] = [
    {"key": "ridge", "name": "Linear Regression (Ridge)"},
    {"key": "random_forest", "name": "Random Forest"},
    {"key": "extra_trees", "name": "Extra Trees"},
    {"key": "xgboost", "name": "XGBoost"},
    {"key": "lightgbm", "name": "LightGBM"},
]


def make_direct_target(df: pd.DataFrame, target_mode: str = "zero_inflated_frp") -> np.ndarray:
    """Bangun target FRP untuk pelatihan direct regression."""
    frp = df[TARGET_REG].to_numpy(dtype=float)
    if target_mode == "raw_frp":
        return np.maximum(0.0, frp)
    if target_mode == "zero_inflated_frp":
        occ = df[TARGET_CLS].to_numpy(dtype=int)
        return np.where(occ == 1, np.maximum(0.0, frp), 0.0)
    raise ValueError(f"target_mode tidak dikenal: {target_mode}. Pilih dari {TARGET_MODES}")


def make_e2e_eval_target(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Ground truth E2E untuk evaluasi direct regression.

    Membungkus :func:`src.preprocessing.e2e_ground_truth`: FRP = ``frp`` bila
    ``occured == 1`` selain itu ``0``, dan mengembalikan ``(y_e2e, valid_mask)``
    dengan baris anomali ``occured == 1 & frp == 0`` ditandai tidak valid.
    """
    return e2e_ground_truth(df[TARGET_CLS], df[TARGET_REG])



def build_direct_regressor(model_key: str, feature_names: List[str] = FEATURES_BASE) -> Pipeline:
    """Bangun pipeline regresi untuk masing-masing keluarga model."""
    if model_key == "ridge":
        base = build_linear_pipeline(feature_names)
        return Pipeline([
            ("prep", base.named_steps["prep"]),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("scaler_out", StandardScaler()),
            ("model", Ridge(alpha=15.0, random_state=SEED)),
        ])
    if model_key == "random_forest":
        return Pipeline([
            ("prep", SimpleImputer(strategy="median")),
            ("model", RandomForestRegressor(
                n_estimators=150,
                max_depth=22,
                max_features="sqrt",
                min_samples_leaf=3,
                n_jobs=-1,
                random_state=SEED,
            )),
        ])
    if model_key == "extra_trees":
        return Pipeline([
            ("prep", SimpleImputer(strategy="median")),
            ("model", ExtraTreesRegressor(
                n_estimators=150,
                max_depth=28,
                max_features="sqrt",
                min_samples_leaf=3,
                n_jobs=-1,
                random_state=SEED,
            )),
        ])
    if model_key == "xgboost":
        return Pipeline([
            ("prep", build_tree_pipeline(feature_names).named_steps["prep"]),
            ("model", XGBRegressor(
                n_estimators=500,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=1.0,
                tree_method="hist",
                objective="reg:squarederror",
                n_jobs=-1,
                random_state=SEED,
                verbosity=0,
            )),
        ])
    if model_key == "lightgbm":
        return Pipeline([
            ("prep", build_tree_pipeline(feature_names).named_steps["prep"]),
            ("model", LGBMRegressor(
                n_estimators=500,
                learning_rate=0.035,
                num_leaves=95,
                min_child_samples=60,
                subsample=0.9,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=3.0,
                reg_lambda=0.5,
                objective="regression",
                n_jobs=-1,
                random_state=SEED,
                verbose=-1,
            )),
        ])
    raise ValueError(f"model_key tidak dikenal: {model_key}")


def eval_regression_metrics(y_true_mw: np.ndarray, y_pred_mw: np.ndarray) -> Dict[str, float]:
    """Metrik regresi konsisten dengan X_Final_two_stage_pipeline.ipynb."""
    y_true = np.maximum(0.0, np.asarray(y_true_mw, dtype=float))
    y_pred = np.maximum(0.0, np.asarray(y_pred_mw, dtype=float))
    z_true = to_z(y_true)
    z_pred = to_z(y_pred)
    rmsle = float(np.sqrt(np.mean((z_pred - z_true) ** 2)))
    mae = float(mean_absolute_error(y_true, y_pred))
    mdae = float(median_absolute_error(y_true, y_pred))
    rho = float(spearmanr(y_true, y_pred).statistic) if len(y_true) > 2 else np.nan
    r2_log = float(r2_score(z_true, z_pred)) if len(y_true) > 2 else np.nan
    return {
        "RMSLE": rmsle,
        "MAE_MW": mae,
        "MdAE_MW": mdae,
        "Spearman_rho": rho,
        "R2_log1p": r2_log,
    }


def eval_derived_classification(
    y_true_cls: np.ndarray,
    pred_frp_mw: np.ndarray,
    tau_frp_mw: float,
    daynight_n: np.ndarray | None = None,
) -> Dict[str, float]:
    """Evaluasi keputusan kebakaran yang diturunkan dari prediksi FRP >= tau_frp_mw."""
    y_true = np.asarray(y_true_cls, dtype=int)
    scores = np.asarray(pred_frp_mw, dtype=float)
    y_pred = (scores >= tau_frp_mw).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out: Dict[str, float] = {
        "Tau_FRP_MW": float(tau_frp_mw),
        "ROC_AUC": float(roc_auc_score(y_true, scores)),
        "PR_AUC": float(average_precision_score(y_true, scores)),
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "F1": float(f1_score(y_true, y_pred, zero_division=0)),
        "F2": float(fbeta_score(y_true, y_pred, beta=2.0, zero_division=0)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "Pred_Fire_Pct": float(y_pred.mean() * 100.0),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }
    if daynight_n is not None:
        night_mask = np.asarray(daynight_n, dtype=int) == 1
        if night_mask.sum() > 0 and len(np.unique(y_true[night_mask])) == 2:
            out["Night_PR_AUC"] = float(
                average_precision_score(y_true[night_mask], scores[night_mask])
            )
            out["Night_Recall"] = float(
                recall_score(y_true[night_mask], y_pred[night_mask], zero_division=0)
            )
        else:
            out["Night_PR_AUC"] = np.nan
            out["Night_Recall"] = np.nan
    return out


def tune_frp_thresholds_oof(
    y_true_cls: np.ndarray,
    oof_pred_frp_mw: np.ndarray,
    n_grid: int = 250,
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Cari threshold FRP optimal (tau_youden, tau_f1, tau_f2) murni dari OOF (tanpa leakage)."""
    y_true = np.asarray(y_true_cls, dtype=int)
    scores = np.asarray(oof_pred_frp_mw, dtype=float)

    # Grid kuantil + linear pada rentang prediksi OOF yang realistis
    lo = float(np.percentile(scores, 1))
    hi = float(np.percentile(scores, 99))
    grid = np.unique(np.concatenate([
        np.linspace(lo, hi, n_grid),
        np.quantile(scores, np.linspace(0.02, 0.98, 120)),
    ]))

    rows = []
    for tau in grid:
        pred = (scores >= tau).astype(int)
        prec = precision_score(y_true, pred, zero_division=0)
        rec = recall_score(y_true, pred, zero_division=0)
        f1 = f1_score(y_true, pred, zero_division=0)
        f2 = fbeta_score(y_true, pred, beta=2.0, zero_division=0)
        acc = accuracy_score(y_true, pred)
        rows.append({
            "tau_frp_mw": float(tau),
            "precision": float(prec),
            "recall": float(rec),
            "f1": float(f1),
            "f2": float(f2),
            "accuracy": float(acc),
            "pred_fire_pct": float(pred.mean() * 100.0),
        })
    sweep_df = pd.DataFrame(rows)

    # Youden's J (TPR - FPR) langsung dari ROC curve
    fpr, tpr, roc_taus = roc_curve(y_true, scores)
    j_idx = int(np.argmax(tpr - fpr))
    tau_youden = float(roc_taus[j_idx])

    tau_f1 = float(sweep_df.loc[sweep_df["f1"].idxmax(), "tau_frp_mw"])
    tau_f2 = float(sweep_df.loc[sweep_df["f2"].idxmax(), "tau_frp_mw"])

    thresholds = {
        "tau_youden": tau_youden,
        "tau_f1": tau_f1,
        "tau_f2": tau_f2,
    }
    return thresholds, sweep_df


def train_or_load_direct_model(
    model_key: str,
    target_mode: str,
    X_train: pd.DataFrame,
    y_train_mw: np.ndarray,
    y_train_cls: np.ndarray,
    X_test: pd.DataFrame,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    force_retrain: bool = FORCE_RETRAIN,
) -> Dict[str, Any]:
    """Latih 5-Fold OOF + full-train model Direct Regression, atau muat dari cache."""
    tag = f"direct_reg_{target_mode}_{model_key}"
    model_path = MODELS_DIR / f"DirectReg_{target_mode}_{model_key}.joblib"
    preds_path = CACHE_DIR / f"{tag}_preds.npz"
    meta_path = CACHE_DIR / f"{tag}_meta.json"

    if (
        not force_retrain
        and model_path.exists()
        and preds_path.exists()
        and meta_path.exists()
    ):
        cached = np.load(preds_path)
        meta = json.loads(meta_path.read_text())
        return {
            "model_path": str(model_path),
            "oof_pred_mw": cached["oof_pred_mw"],
            "test_pred_mw": cached["test_pred_mw"],
            "meta": meta,
            "loaded_from_cache": True,
        }

    t0 = time.perf_counter()
    z_train = to_z(y_train_mw)
    oof_z = np.zeros(len(X_train), dtype=float)
    fold_rmsle: List[float] = []

    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        pipe = build_direct_regressor(model_key, list(X_train.columns))
        pipe.fit(X_train.iloc[tr_idx], z_train[tr_idx])
        z_va_pred = pipe.predict(X_train.iloc[va_idx])
        oof_z[va_idx] = z_va_pred
        rmsle_f = float(np.sqrt(np.mean((z_va_pred - z_train[va_idx]) ** 2)))
        fold_rmsle.append(rmsle_f)

    oof_pred_mw = from_z(oof_z)

    # Fit final model pada seluruh train set
    final_pipe = build_direct_regressor(model_key, list(X_train.columns))
    final_pipe.fit(X_train, z_train)
    test_z = final_pipe.predict(X_test)
    test_pred_mw = from_z(test_z)
    elapsed = time.perf_counter() - t0

    # Tune FRP thresholds murni pada OOF
    thresholds, _ = tune_frp_thresholds_oof(y_train_cls, oof_pred_mw)
    oof_reg_metrics = eval_regression_metrics(y_train_mw, oof_pred_mw)
    oof_roc_auc = float(roc_auc_score(y_train_cls, oof_pred_mw))
    oof_pr_auc = float(average_precision_score(y_train_cls, oof_pred_mw))

    meta = {
        "model_key": model_key,
        "target_mode": target_mode,
        "train_seconds": round(elapsed, 2),
        "oof_fold_rmsle": [round(v, 4) for v in fold_rmsle],
        "oof_rmsle_mean": round(float(np.mean(fold_rmsle)), 4),
        "oof_rmsle_std": round(float(np.std(fold_rmsle)), 4),
        "oof_reg_metrics": {k: round(v, 4) for k, v in oof_reg_metrics.items()},
        "oof_roc_auc": round(oof_roc_auc, 4),
        "oof_pr_auc": round(oof_pr_auc, 4),
        "thresholds_mw": {k: round(v, 4) for k, v in thresholds.items()},
    }

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(final_pipe, model_path, compress=3)
    np.savez_compressed(
        preds_path,
        oof_pred_mw=oof_pred_mw,
        test_pred_mw=test_pred_mw,
    )
    meta_path.write_text(json.dumps(meta, indent=2))

    return {
        "model_path": str(model_path),
        "oof_pred_mw": oof_pred_mw,
        "test_pred_mw": test_pred_mw,
        "meta": meta,
        "loaded_from_cache": False,
    }
