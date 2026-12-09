from __future__ import annotations

import gc
import os
from typing import Any

import numpy as np
import pandas as pd
import xgboost as xgb

from src import config
from src.models.ensemble import enforce_monotone_quantiles, quantiles_to_moments
from src.models.hgbr import _CANDIDATE_CAT_COLS, _prepare_frame


def _detect_xgb_device(prefer_gpu: bool = True) -> str:
    if not prefer_gpu:
        return "cpu"
    # Portable CUDA DLL discovery: F4_CUDA_BIN_DIR -> active sys.prefix -> optional config.GPU_PYTHON
    cand_dirs: list[str] = []
    env_dir = os.environ.get("F4_CUDA_BIN_DIR")
    if env_dir:
        cand_dirs.append(env_dir)
    gpu_py = config.GPU_PYTHON
    for base in (os.path.dirname(os.path.dirname(str(gpu_py))), os.path.dirname(os.path.dirname(os.path.abspath(xgb.__file__)))):
        cand_dirs.append(os.path.join(base, "Lib", "site-packages", "torch", "lib"))
        cand_dirs.append(os.path.join(base, "torch", "lib"))
    for lib_dir in cand_dirs:
        if os.path.isdir(lib_dir) and lib_dir not in os.environ.get("PATH", ""):
            try:
                if hasattr(os, "add_dll_directory"):
                    os.add_dll_directory(lib_dir)
                os.environ["PATH"] = lib_dir + os.pathsep + os.environ.get("PATH", "")
            except Exception:
                pass
    try:
        X_s = np.zeros((16, 2), dtype=np.float32)
        y_s = np.ones(16, dtype=np.float32)
        dm = xgb.DMatrix(X_s, label=y_s)
        bst = xgb.train(
            {"tree_method": "hist", "device": "cuda", "objective": "reg:squarederror", "verbosity": 0},
            dm,
            num_boost_round=1,
        )
        cfg_str = bst.save_config()
        if '"device":"cuda' in cfg_str:
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _prepare_xgb_matrices(
    X_tr: pd.DataFrame | np.ndarray,
    X_ev: pd.DataFrame | np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df_tr = _prepare_frame(X_tr, max_cat_id=None)
    cols = list(df_tr.columns)
    cat_cols = [c for c in cols if c in _CANDIDATE_CAT_COLS and pd.api.types.is_integer_dtype(df_tr[c])]
    df_ev = _prepare_frame(X_ev, columns=cols, cat_cols=cat_cols, max_cat_id=None)
    for c in cat_cols:
        df_tr[c] = df_tr[c].astype("category")
        df_ev[c] = pd.Categorical(df_ev[c], categories=df_tr[c].cat.categories)
    return df_tr, df_ev


def fit_predict_quantiles(
    X_train: pd.DataFrame | np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray | None,
    X_eval: pd.DataFrame | np.ndarray,
    tau_grid: tuple[float, ...] | list[float] | np.ndarray | None = None,
    *,
    n_estimators: int = 450,
    learning_rate: float = 0.05,
    max_depth: int = 8,
    min_child_weight: float = 80.0,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    reg_alpha: float = 1.0,
    reg_lambda: float = 5.0,
    max_train_rows: int | None = None,
    use_gpu: bool = True,
    n_jobs: int = config.DEFAULT_NUM_THREADS,
    seed: int = config.RANDOM_SEED,
    return_aux: bool = False,
) -> np.ndarray | dict[str, Any]:
    """Train full-dataset simultaneous vector multi-quantile XGBoost (reg:quantileerror, hist, auto-CUDA)."""
    taus = np.asarray(tau_grid if tau_grid is not None else config.TAU_GRID, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.float64)
    w_arr = (
        np.ones(len(y_arr), dtype=np.float64)
        if sample_weight is None
        else np.clip(np.asarray(sample_weight, dtype=np.float64), 1e-6, 1e6)
    )

    df_tr, df_ev = _prepare_xgb_matrices(X_train, X_eval)
    n_tr = len(df_tr)
    n_ev = len(df_ev)

    if n_ev == 0:
        Q_empty = np.empty((0, len(taus)), dtype=np.float64)
        if return_aux:
            return {"Q": Q_empty, "mu_hat": np.empty(0), "sigma_hat": np.empty(0), "taus": taus}
        return Q_empty

    if n_tr < 30:
        q_emp = np.quantile(np.clip(y_arr, 1.0, 2159.0), taus) if n_tr > 0 else np.full(len(taus), 160.0)
        Q_const = enforce_monotone_quantiles(np.tile(q_emp[None, :], (n_ev, 1)))
        if return_aux:
            mu, sig = quantiles_to_moments(Q_const, taus)
            return {"Q": Q_const, "mu_hat": mu, "sigma_hat": sig, "taus": taus}
        return Q_const

    if max_train_rows is not None and n_tr > max_train_rows:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n_tr, size=max_train_rows, replace=False))
        df_tr = df_tr.iloc[idx].reset_index(drop=True)
        y_arr = y_arr[idx]
        w_arr = w_arr[idx]
        n_tr = len(df_tr)

    w_norm = (w_arr / max(float(np.mean(w_arr)), 1e-12)).astype(np.float32)
    y_clean = np.clip(np.nan_to_num(y_arr, nan=160.0, posinf=2159.0, neginf=1.0), 1.0, 2159.0).astype(np.float32)

    device = _detect_xgb_device(prefer_gpu=use_gpu)
    eff_min_cw = max(1.0, min(float(min_child_weight), max(1.0, float(n_tr) / 20.0)))

    dtrain = xgb.QuantileDMatrix(
        df_tr,
        label=y_clean,
        weight=w_norm,
        enable_categorical=True,
        max_bin=256,
    )
    # Release 2.4GB raw training DataFrame BEFORE xgboost training to cut peak RAM on 5.27M rows!
    del df_tr, y_clean, w_norm
    gc.collect()

    params: dict[str, Any] = {
        "objective": "reg:quantileerror",
        "quantile_alpha": taus.astype(np.float64),
        "tree_method": "hist",
        "device": device,
        "max_depth": int(max_depth),
        "learning_rate": float(learning_rate),
        "min_child_weight": eff_min_cw,
        "subsample": float(subsample),
        "colsample_bytree": float(colsample_bytree),
        "reg_alpha": float(reg_alpha),
        "reg_lambda": float(reg_lambda),
        "max_bin": 256,
        "nthread": int(n_jobs),
        "seed": int(seed),
        "verbosity": 0,
    }
    bst = xgb.train(params, dtrain, num_boost_round=int(n_estimators))
    del dtrain
    gc.collect()

    deval = xgb.DMatrix(df_ev, enable_categorical=True)
    del df_ev
    Q_raw = np.asarray(bst.predict(deval), dtype=np.float64)
    if Q_raw.ndim == 1:
        Q_raw = Q_raw.reshape(-1, len(taus))

    del bst, deval
    gc.collect()

    Q_out = enforce_monotone_quantiles(Q_raw)
    if return_aux:
        mu_hat, sig_hat = quantiles_to_moments(Q_out, taus)
        return {
            "Q": Q_out,
            "mu_hat": mu_hat,
            "sigma_hat": sig_hat,
            "taus": taus,
            "device": device,
            "model_family": "xgb_q",
        }
    return Q_out
