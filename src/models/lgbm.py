from __future__ import annotations

import gc
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import norm

from src import config
from src.models.ensemble import enforce_monotone_quantiles, quantiles_to_moments
from src.models.hgbr import _CANDIDATE_CAT_COLS, _prepare_frame

LGBM_ANCHOR_TAUS: tuple[float, ...] = (
    0.02,
    0.10,
    0.25,
    0.50,
    0.70,
    0.80,
    0.85,
    0.90,
    0.93,
    0.95,
    0.97,
    0.985,
    0.995,
)


def _interpolate_from_anchors(
    Q_anchor: np.ndarray,
    anchor_taus: np.ndarray,
    target_taus: np.ndarray,
) -> np.ndarray:
    """Monotonic probit-space interpolation from anchor quantiles onto target_taus."""
    if len(anchor_taus) == len(target_taus) and np.allclose(anchor_taus, target_taus):
        return enforce_monotone_quantiles(Q_anchor)

    Qa = enforce_monotone_quantiles(Q_anchor)
    z_anc = norm.ppf(np.clip(anchor_taus, 1e-4, 1.0 - 1e-4))
    z_tgt = norm.ppf(np.clip(target_taus, 1e-4, 1.0 - 1e-4))
    n = Qa.shape[0]
    k_tgt = len(target_taus)
    Q_out = np.empty((n, k_tgt), dtype=np.float64)

    for j, (t_val, z_val) in enumerate(zip(target_taus, z_tgt)):
        exact = np.flatnonzero(np.isclose(anchor_taus, t_val, atol=1e-6))
        if len(exact) > 0:
            Q_out[:, j] = Qa[:, int(exact[0])]
        elif z_val <= z_anc[0]:
            Q_out[:, j] = Qa[:, 0]
        elif z_val >= z_anc[-1]:
            Q_out[:, j] = Qa[:, -1]
        else:
            hi = int(np.searchsorted(z_anc, z_val, side="right"))
            lo = hi - 1
            frac = float((z_val - z_anc[lo]) / max(z_anc[hi] - z_anc[lo], 1e-9))
            Q_out[:, j] = (1.0 - frac) * Qa[:, lo] + frac * Qa[:, hi]

    return enforce_monotone_quantiles(Q_out)


def _prepare_lgbm_frames(
    X_tr: pd.DataFrame | np.ndarray,
    X_ev: pd.DataFrame | np.ndarray,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    df_tr = _prepare_frame(X_tr, max_cat_id=None)
    cols = list(df_tr.columns)
    cat_cols = [c for c in cols if c in _CANDIDATE_CAT_COLS and pd.api.types.is_integer_dtype(df_tr[c])]
    df_ev = _prepare_frame(X_ev, columns=cols, cat_cols=cat_cols, max_cat_id=None)
    return df_tr, df_ev, cat_cols


def fit_predict_quantiles(
    X_train: pd.DataFrame | np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray | None,
    X_eval: pd.DataFrame | np.ndarray,
    tau_grid: tuple[float, ...] | list[float] | np.ndarray | None = None,
    *,
    n_estimators: int = 500,
    learning_rate: float = 0.05,
    num_leaves: int = 127,
    min_child_samples: int = 120,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    reg_alpha: float = 1.0,
    reg_lambda: float = 5.0,
    max_bin: int = 255,
    max_train_rows: int | None = None,
    n_jobs: int = config.DEFAULT_NUM_THREADS,
    seed: int = config.RANDOM_SEED,
    return_aux: bool = False,
    importance_out: dict[str, dict[str, float]] | None = None,
) -> np.ndarray | dict[str, Any]:
    """Train full-dataset deep LightGBM multi-grid quantile regressors with native categoricals & IPCW weights."""
    taus = np.asarray(tau_grid if tau_grid is not None else config.TAU_GRID, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.float64)
    w_arr = (
        np.ones(len(y_arr), dtype=np.float64)
        if sample_weight is None
        else np.clip(np.asarray(sample_weight, dtype=np.float64), 1e-6, 1e6)
    )

    df_tr, df_ev, cat_cols = _prepare_lgbm_frames(X_train, X_eval)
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

    # Optional cap only if explicitly requested (default None = FULL training set!)
    if max_train_rows is not None and n_tr > max_train_rows:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n_tr, size=max_train_rows, replace=False))
        df_tr = df_tr.iloc[idx].reset_index(drop=True)
        y_arr = y_arr[idx]
        w_arr = w_arr[idx]
        n_tr = len(df_tr)

    w_norm = w_arr / max(float(np.mean(w_arr)), 1e-12)
    y_clean = np.clip(np.nan_to_num(y_arr, nan=160.0, posinf=2159.0, neginf=1.0), 1.0, 2159.0)

    # Choose anchor quantiles: if tau_grid is small, train all directly; otherwise train dense upper-tail anchors
    if len(taus) <= len(LGBM_ANCHOR_TAUS):
        anchor_taus = taus.copy()
    else:
        anchor_taus = np.asarray(LGBM_ANCHOR_TAUS, dtype=np.float64)

    eff_min_child = max(5, min(int(min_child_samples), max(5, n_tr // 20)))
    eff_leaves = max(7, min(int(num_leaves), max(7, n_tr // 10)))

    # Build shared LightGBM Dataset once with free_raw_data=True so raw float32 matrix (~2.4GB on 5.27M rows)
    # is released immediately after histogram binning, keeping only the compact uint8 bin dataset across all anchors!
    ds_train = lgb.Dataset(
        df_tr,
        label=y_clean,
        weight=w_norm,
        categorical_feature=cat_cols if cat_cols else "auto",
        params={"feature_pre_filter": False, "max_bin": int(max_bin)},
        free_raw_data=True,
    )
    ds_train.construct()
    del df_tr, y_clean, w_norm
    gc.collect()

    Q_anchor = np.empty((n_ev, len(anchor_taus)), dtype=np.float64)
    for j, tau in enumerate(anchor_taus):
        params = {
            "objective": "quantile",
            "alpha": float(tau),
            "boosting_type": "gbdt",
            "learning_rate": float(learning_rate),
            "num_leaves": eff_leaves,
            "min_child_samples": eff_min_child,
            "feature_pre_filter": False,
            "subsample": float(subsample),
            "subsample_freq": 1,
            "colsample_bytree": float(colsample_bytree),
            "reg_alpha": float(reg_alpha),
            "reg_lambda": float(reg_lambda),
            "max_bin": int(max_bin),
            "force_col_wise": True,
            "n_jobs": int(n_jobs),
            "seed": int(seed + 17 * j),
            "deterministic": True,
            "verbose": -1,
        }
        booster = lgb.train(
            params,
            ds_train,
            num_boost_round=int(n_estimators),
        )
        Q_anchor[:, j] = booster.predict(df_ev, num_threads=int(n_jobs))
        if importance_out is not None:
            for t_rec in (0.50, 0.90, 0.97):
                if abs(float(tau) - t_rec) < 1e-6:
                    gains = booster.feature_importance(importance_type="gain").astype(float).tolist()
                    importance_out[f"q{int(round(t_rec * 100)):02d}"] = dict(zip(booster.feature_name(), gains))
        del booster
        gc.collect()

    del ds_train, df_ev
    gc.collect()

    Q_out = _interpolate_from_anchors(Q_anchor, anchor_taus, taus)
    if return_aux:
        mu_hat, sig_hat = quantiles_to_moments(Q_out, taus)
        return {
            "Q": Q_out,
            "mu_hat": mu_hat,
            "sigma_hat": sig_hat,
            "taus": taus,
            "model_family": "lgbm",
        }
    return Q_out
