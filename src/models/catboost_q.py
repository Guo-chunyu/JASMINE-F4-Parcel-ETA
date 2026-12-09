from __future__ import annotations

import gc
from typing import Any

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

from src import config
from src.models.ensemble import enforce_monotone_quantiles, quantiles_to_moments
from src.models.hgbr import _CANDIDATE_CAT_COLS, _prepare_frame


def fit_predict_quantiles(
    X_train: pd.DataFrame | np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray | None,
    X_eval: pd.DataFrame | np.ndarray,
    tau_grid: tuple[float, ...] | list[float] | np.ndarray | None = None,
    *,
    iterations: int = 700,
    learning_rate: float = 0.06,
    depth: int = 7,
    l2_leaf_reg: float = 6.0,
    max_train_rows: int | None = None,
    n_jobs: int = config.DEFAULT_NUM_THREADS,
    seed: int = config.RANDOM_SEED,
    return_aux: bool = False,
) -> np.ndarray | dict[str, Any]:
    """Train full-dataset simultaneous MultiQuantile CatBoost symmetric-tree ensemble."""
    taus = np.asarray(tau_grid if tau_grid is not None else config.TAU_GRID, dtype=np.float64)
    y_arr = np.asarray(y_train, dtype=np.float64)
    w_arr = (
        np.ones(len(y_arr), dtype=np.float64)
        if sample_weight is None
        else np.clip(np.asarray(sample_weight, dtype=np.float64), 1e-6, 1e6)
    )

    df_tr = _prepare_frame(X_train, max_cat_id=None)
    cols = list(df_tr.columns)
    cat_cols = [c for c in cols if c in _CANDIDATE_CAT_COLS and pd.api.types.is_integer_dtype(df_tr[c])]

    n_tr = len(df_tr)
    n_ev = len(X_eval)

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

    w_norm = (w_arr / max(float(np.mean(w_arr)), 1e-12)).astype(np.float64)
    y_clean = np.clip(np.nan_to_num(y_arr, nan=160.0, posinf=2159.0, neginf=1.0), 1.0, 2159.0).astype(np.float32)

    # CatBoost MultiQuantile leaf values do not apply Pool sample weights directly in C++;
    # draw n_fit = min(n_tr, max_train_rows) rows directly via deterministic systematic IPCW resampling
    # across the ENTIRE training distribution (preserving exact IPCW + recency probabilities in ONE pass
    # while bounding C++ Pool & histogram RAM cleanly even on 5.27M-row full-data test training).
    n_fit = min(n_tr, int(max_train_rows)) if (max_train_rows is not None and max_train_rows > 0) else n_tr
    use_resamp = (float(np.std(w_norm)) > 1e-3) or (n_fit < n_tr)
    resamp_idx: np.ndarray | None = None
    if use_resamp:
        p_w = w_norm / max(float(np.sum(w_norm)), 1e-12)
        rng_w = np.random.default_rng(seed + 313)
        u0 = float(rng_w.uniform(0.0, 1.0 / float(n_fit)))
        positions = u0 + np.arange(n_fit, dtype=np.float64) / float(n_fit)
        cdf_w = np.cumsum(p_w)
        cdf_w[-1] = 1.0
        resamp_idx = np.clip(np.searchsorted(cdf_w, positions, side="right"), 0, n_tr - 1).astype(np.int32)
        del p_w, positions, cdf_w
        y_fit = y_clean[resamp_idx]
        w_fit = np.ones(n_fit, dtype=np.float32)
    else:
        y_fit = y_clean
        w_fit = w_norm.astype(np.float32)

    # Build single zero-OOM typed DataFrame preserving native int32 categorical columns for CatBoost cat_features!
    cat_set = set(cat_cols)
    fit_cols: dict[str, np.ndarray] = {}
    for c in cols:
        if c in cat_set:
            col_v = df_tr[c].to_numpy(dtype=np.int32, copy=False)
            fit_cols[c] = col_v[resamp_idx] if resamp_idx is not None else col_v
        else:
            col_v = df_tr[c].to_numpy(dtype=np.float32, copy=False)
            fit_cols[c] = col_v[resamp_idx] if resamp_idx is not None else col_v
    df_fit = pd.DataFrame(fit_cols, copy=False)
    del fit_cols, df_tr, resamp_idx, y_clean, w_norm
    gc.collect()

    alpha_str = ",".join(f"{float(t):.6g}" for t in taus)
    loss_fn = f"MultiQuantile:alpha={alpha_str}" if len(taus) > 1 else f"Quantile:alpha={float(taus[0]):.6g}"

    train_pool = Pool(
        df_fit,
        label=y_fit,
        weight=w_fit,
        cat_features=cat_cols if cat_cols else None,
    )
    # CatBoost Pool copies data into C++ memory; free Python arrays immediately BEFORE model.fit()!
    del df_fit, y_fit, w_fit
    gc.collect()

    # Unified hyperparameters across OOF and full-data test (zero param drift!) + exact native one-hot cat_features!
    # Setting one_hot_max_size=255 covers all 14 categoricals (max card 234 for chnl_id) natively without
    # allocating multi-gigabyte multi-target online CTR hash tables on 16GB hosts.
    model_kwargs: dict[str, Any] = {
        "loss_function": loss_fn,
        "iterations": int(iterations),
        "learning_rate": float(learning_rate),
        "depth": int(depth),
        "l2_leaf_reg": float(l2_leaf_reg),
        "border_count": 64 if n_fit > 1_000_000 else 254,
        "one_hot_max_size": 255,
        "max_ctr_complexity": 1,
        "used_ram_limit": "6gb",
        "random_seed": int(seed),
        "thread_count": int(n_jobs),
        "task_type": "CPU",
        "allow_writing_files": False,
        "verbose": 0,
    }
    if n_fit > 1_000_000:
        model_kwargs["bootstrap_type"] = "Bernoulli"
        model_kwargs["subsample"] = 0.65
    model = CatBoostRegressor(**model_kwargs)
    model.fit(train_pool)
    del train_pool
    gc.collect()

    df_ev = _prepare_frame(X_eval, columns=cols, cat_cols=cat_cols, max_cat_id=None)
    eval_pool = Pool(df_ev, cat_features=cat_cols if cat_cols else None)
    del df_ev
    gc.collect()

    Q_raw = np.asarray(model.predict(eval_pool), dtype=np.float64)
    if Q_raw.ndim == 1:
        Q_raw = Q_raw.reshape(-1, len(taus))

    del model, eval_pool
    gc.collect()

    Q_out = enforce_monotone_quantiles(Q_raw)
    if return_aux:
        mu_hat, sig_hat = quantiles_to_moments(Q_out, taus)
        return {
            "Q": Q_out,
            "mu_hat": mu_hat,
            "sigma_hat": sig_hat,
            "taus": taus,
            "model_family": "catboost_q",
        }
    return Q_out
