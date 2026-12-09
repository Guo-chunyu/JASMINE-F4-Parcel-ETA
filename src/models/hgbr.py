from __future__ import annotations

import gc
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingRegressor

from src import config

_CANDIDATE_CAT_COLS: tuple[str, ...] = (
    "carrier_id",
    "wh_id",
    "prvn_id",
    "chnl_id",
    "mode_id",
    "biz_id",
    "op_id",
    "route_id",
    "combine_flag_id",
    "combine_type_id",
    "start_air_id",
    "end_air_id",
    "sale_area_id",
    "send_country_id",
)

ANCHOR_TAUS: tuple[float, ...] = (
    0.02,
    0.10,
    0.25,
    0.50,
    0.80,
    0.90,
    0.95,
    0.97,
    0.995,
)


def _prepare_frame(
    X: pd.DataFrame | np.ndarray,
    columns: list[str] | None = None,
    cat_cols: list[str] | None = None,
    *,
    max_cat_id: int | None = 250,
) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        if columns is not None:
            out_dict: dict[str, np.ndarray] = {}
            n_rows = len(X)
            for col in columns:
                if col in X.columns:
                    arr = X[col].to_numpy()
                else:
                    arr = np.zeros(n_rows, dtype=np.float32)
                if cat_cols and col in cat_cols:
                    v = np.nan_to_num(arr.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0).astype(np.int32)
                    if max_cat_id is not None:
                        out_dict[col] = np.where((v >= 0) & (v <= max_cat_id), v, 0).astype(np.int32)
                    else:
                        out_dict[col] = np.where(v >= 0, v, 0).astype(np.int32)
                else:
                    v = arr.astype(np.float32, copy=False)
                    if not bool(np.isfinite(v).all()):
                        v = np.nan_to_num(v, nan=0.0, posinf=2160.0, neginf=0.0).astype(np.float32)
                    out_dict[col] = v
            return pd.DataFrame(out_dict, copy=False)

        num_df = X.select_dtypes(include=[np.number])
        out_dict = {}
        for col in num_df.columns:
            arr = num_df[col].to_numpy()
            if col in _CANDIDATE_CAT_COLS and pd.api.types.is_integer_dtype(num_df[col]):
                if max_cat_id is not None:
                    v = np.where((arr >= 0) & (arr <= max_cat_id), arr, 0).astype(np.int32)
                else:
                    v = np.where(arr >= 0, arr, 0).astype(np.int32)
                out_dict[col] = v
            else:
                v = arr.astype(np.float32, copy=False)
                if not bool(np.isfinite(v).all()):
                    v = np.nan_to_num(v, nan=0.0, posinf=2160.0, neginf=0.0).astype(np.float32)
                out_dict[col] = v
        return pd.DataFrame(out_dict, copy=False)

    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    if not bool(np.isfinite(arr).all()):
        arr = np.nan_to_num(arr, nan=0.0, posinf=2160.0, neginf=0.0).astype(np.float32)
    col_names = columns if columns is not None else [f"f_{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=col_names[: arr.shape[1]], copy=False)


def _detect_categorical_cols(X_tr: pd.DataFrame, X_ev: pd.DataFrame | None = None) -> list[str]:
    cat_cols: list[str] = []
    for col in _CANDIDATE_CAT_COLS:
        if col not in X_tr.columns:
            continue
        if not pd.api.types.is_integer_dtype(X_tr[col]):
            continue
        tr_vals = X_tr[col].to_numpy()
        if len(tr_vals) == 0:
            continue
        tr_min = int(np.min(tr_vals))
        tr_max = int(np.max(tr_vals))
        n_uniq = int(X_tr[col].nunique())
        if tr_min >= 0 and tr_max < 250 and n_uniq <= 245:
            if X_ev is not None and col in X_ev.columns and len(X_ev) > 0:
                ev_vals = X_ev[col].to_numpy()
                if int(np.min(ev_vals)) < 0 or int(np.max(ev_vals)) >= 250:
                    continue
            cat_cols.append(col)
    return cat_cols


def _carrier_stratified_subsample(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    max_train_rows: int,
    per_carrier_cap: int,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    n = len(X_tr)
    if n <= max_train_rows:
        w_out = w_tr.astype(np.float64, copy=True)
        mean_w = float(np.mean(w_out)) if n > 0 else 1.0
        if mean_w > 0.0:
            w_out /= mean_w
        return X_tr, y_tr, w_out

    rng = np.random.default_rng(seed)
    if "carrier_id" in X_tr.columns:
        c_arr = X_tr["carrier_id"].to_numpy()
        uniq_c, counts = np.unique(c_arr, return_counts=True)
        # Ensure total rows after capping never exceed max_train_rows
        eff_cap = int(per_carrier_cap)
        est_total = int(np.sum(np.minimum(counts, eff_cap)))
        if est_total > max_train_rows and len(uniq_c) > 0:
            lo, hi = 1, eff_cap
            while lo < hi:
                mid = (lo + hi + 1) // 2
                if int(np.sum(np.minimum(counts, mid))) <= max_train_rows:
                    lo = mid
                else:
                    hi = mid - 1
            eff_cap = max(1, lo)

        keep_parts: list[np.ndarray] = []
        mult_parts: list[np.ndarray] = []
        for c_val, n_c in zip(uniq_c, counts):
            idx_c = np.flatnonzero(c_arr == c_val)
            if int(n_c) <= eff_cap:
                keep_parts.append(idx_c)
                mult_parts.append(np.ones(len(idx_c), dtype=np.float64))
            else:
                sel = np.sort(rng.choice(idx_c, size=eff_cap, replace=False))
                keep_parts.append(sel)
                mult_parts.append(np.full(len(sel), float(n_c) / float(eff_cap), dtype=np.float64))
        keep_idx = np.concatenate(keep_parts)
        mult_arr = np.concatenate(mult_parts)
        order = np.argsort(keep_idx)
        keep_idx = keep_idx[order]
        mult_arr = mult_arr[order]
    else:
        keep_idx = np.sort(rng.choice(n, size=max_train_rows, replace=False))
        mult_arr = np.full(len(keep_idx), float(n) / float(max_train_rows), dtype=np.float64)

    X_sub = X_tr.iloc[keep_idx].reset_index(drop=True)
    y_sub = y_tr[keep_idx]
    w_sub = w_tr[keep_idx] * mult_arr
    mean_w = float(np.mean(w_sub)) if len(w_sub) > 0 else 1.0
    if mean_w > 0.0:
        w_sub = w_sub / mean_w
    return X_sub, y_sub, w_sub


def _probit_interpolate_quantiles(
    Q_anc: np.ndarray,
    anc_taus: np.ndarray,
    target_taus: np.ndarray,
) -> np.ndarray:
    """Interpolate monotone anchor quantiles to target_taus in Gaussian probit space."""
    if len(anc_taus) == len(target_taus) and np.allclose(anc_taus, target_taus, atol=1e-9):
        return Q_anc.copy()

    z_anc = norm.ppf(np.clip(anc_taus, 1e-4, 1.0 - 1e-4))
    z_tgt = norm.ppf(np.clip(target_taus, 1e-4, 1.0 - 1e-4))
    n_rows = Q_anc.shape[0]
    Q_out = np.empty((n_rows, len(target_taus)), dtype=np.float64)

    for j, z_t in enumerate(z_tgt):
        if z_t <= z_anc[0]:
            if len(z_anc) >= 2:
                slope = np.maximum(0.0, (Q_anc[:, 1] - Q_anc[:, 0]) / max(z_anc[1] - z_anc[0], 1e-6))
                Q_out[:, j] = Q_anc[:, 0] + slope * (z_t - z_anc[0])
            else:
                Q_out[:, j] = Q_anc[:, 0]
        elif z_t >= z_anc[-1]:
            if len(z_anc) >= 2:
                slope = np.maximum(0.0, (Q_anc[:, -1] - Q_anc[:, -2]) / max(z_anc[-1] - z_anc[-2], 1e-6))
                Q_out[:, j] = Q_anc[:, -1] + slope * (z_t - z_anc[-1])
            else:
                Q_out[:, j] = Q_anc[:, -1]
        else:
            hi = int(np.searchsorted(z_anc, z_t, side="right"))
            lo = hi - 1
            alpha = (z_t - z_anc[lo]) / max(z_anc[hi] - z_anc[lo], 1e-9)
            Q_out[:, j] = (1.0 - alpha) * Q_anc[:, lo] + alpha * Q_anc[:, hi]
    return Q_out


def _postprocess_quantiles(Q: np.ndarray) -> np.ndarray:
    Q_clean = np.asarray(Q, dtype=np.float64)
    Q_clean = np.nan_to_num(Q_clean, nan=160.0, posinf=2160.0, neginf=1.0)
    Q_clean = np.clip(Q_clean, 1.0, 2160.0)
    if Q_clean.shape[1] > 1:
        Q_clean = np.maximum.accumulate(Q_clean, axis=1)
    return np.clip(Q_clean, 1.0, 2160.0)


def _make_hgbr_kwargs(
    n_sub: int,
    cat_cols: list[str],
    max_iter: int,
    max_leaf_nodes: int,
    learning_rate: float,
    l2_regularization: float,
    seed: int,
) -> dict[str, Any]:
    min_leaf = min(100, max(2, n_sub // 40))
    use_es = n_sub >= 500
    kwargs: dict[str, Any] = {
        "max_iter": int(max_iter),
        "max_leaf_nodes": int(max_leaf_nodes),
        "min_samples_leaf": int(min_leaf),
        "learning_rate": float(learning_rate),
        "l2_regularization": float(l2_regularization),
        "categorical_features": cat_cols if cat_cols else None,
        "early_stopping": bool(use_es),
        "random_state": int(seed),
    }
    if use_es:
        kwargs["n_iter_no_change"] = 12
        kwargs["validation_fraction"] = 0.05
    return kwargs


def _weighted_empirical_quantile(y: np.ndarray, w: np.ndarray, tau: float) -> float:
    if len(y) == 0:
        return 160.0
    order = np.argsort(y)
    ys = y[order]
    ws = w[order]
    cw = np.cumsum(ws)
    tot = float(cw[-1]) if len(cw) > 0 else 1.0
    if tot <= 0.0:
        return float(np.quantile(y, tau))
    cw = cw / tot
    return float(np.interp(tau, cw, ys))


def fit_predict_quantiles(
    X_train: pd.DataFrame | np.ndarray,
    y_train: np.ndarray,
    w_train: np.ndarray | None,
    X_eval: pd.DataFrame | np.ndarray,
    tau_grid: tuple[float, ...] | list[float] | np.ndarray | None = None,
    seed: int = config.RANDOM_SEED,
    *,
    return_aux: bool = False,
    max_train_rows: int = 900_000,
    per_carrier_cap: int = 140_000,
    max_iter: int = 150,
    max_leaf_nodes: int = 63,
    learning_rate: float = 0.06,
    l2_regularization: float = 2.0,
) -> np.ndarray | dict[str, Any]:
    """Fit carrier-stratified dense HGBR models and predict monotone conditional quantiles."""
    taus = np.asarray(tau_grid if tau_grid is not None else config.TAU_GRID, dtype=np.float64)
    if taus.ndim != 1 or len(taus) == 0:
        raise ValueError("tau_grid must be a non-empty 1D sequence")

    y_raw = np.nan_to_num(np.asarray(y_train, dtype=np.float64), nan=160.0, posinf=2160.0, neginf=1.0)
    y_arr = np.clip(y_raw, 1.0, 2160.0)
    n_tr = len(y_arr)
    if n_tr == 0:
        raise ValueError("X_train and y_train must be non-empty")
    if w_train is None:
        w_arr = np.ones(n_tr, dtype=np.float64)
    else:
        w_raw = np.nan_to_num(np.asarray(w_train, dtype=np.float64), nan=1.0, posinf=1e6, neginf=1e-6)
        w_arr = np.clip(w_raw, 1e-6, 1e6)

    X_tr_df = _prepare_frame(X_train)
    cat_cols = _detect_categorical_cols(X_tr_df)
    train_cols = list(X_tr_df.columns)
    X_ev_df = _prepare_frame(X_eval, columns=train_cols, cat_cols=cat_cols)
    n_ev = len(X_ev_df)
    if n_ev == 0:
        Q_empty = np.empty((0, len(taus)), dtype=np.float64)
        if not return_aux:
            return Q_empty
        return {
            "Q": Q_empty,
            "mu_hat": np.empty(0, dtype=np.float64),
            "sigma_hat": np.empty(0, dtype=np.float64),
            "tau_grid": taus,
        }

    if n_tr < 10:
        q_vals = np.array([_weighted_empirical_quantile(y_arr, w_arr, float(t)) for t in taus], dtype=np.float64)
        Q_out = _postprocess_quantiles(np.tile(q_vals, (n_ev, 1)))
        if not return_aux:
            return Q_out
        mu_val = float(np.average(y_arr, weights=w_arr)) if n_tr > 0 else 160.0
        sig_val = float(np.sqrt(np.average((y_arr - mu_val) ** 2, weights=w_arr))) if n_tr > 1 else 40.0
        return {
            "Q": Q_out,
            "mu_hat": np.full(n_ev, np.clip(mu_val, 1.0, 2160.0), dtype=np.float64),
            "sigma_hat": np.full(n_ev, np.clip(sig_val, 1.0, 600.0), dtype=np.float64),
            "tau_grid": taus,
        }

    X_sub, y_sub, w_sub = _carrier_stratified_subsample(
        X_tr_df, y_arr, w_arr, max_train_rows=max_train_rows, per_carrier_cap=per_carrier_cap, seed=seed
    )
    del X_tr_df
    gc.collect()

    n_sub = len(X_sub)
    base_kwargs = _make_hgbr_kwargs(
        n_sub=n_sub,
        cat_cols=cat_cols,
        max_iter=max_iter,
        max_leaf_nodes=max_leaf_nodes,
        learning_rate=learning_rate,
        l2_regularization=l2_regularization,
        seed=seed,
    )

    if len(taus) <= len(ANCHOR_TAUS):
        anc_taus = np.sort(taus.copy())
    else:
        anc_list = list(ANCHOR_TAUS)
        if float(np.min(taus)) < anc_list[0]:
            anc_list.insert(0, float(np.min(taus)))
        if float(np.max(taus)) > anc_list[-1]:
            anc_list.append(float(np.max(taus)))
        anc_taus = np.asarray(sorted(set(anc_list)), dtype=np.float64)

    Q_anc = np.empty((n_ev, len(anc_taus)), dtype=np.float64)
    for idx, tau_val in enumerate(anc_taus):
        est = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=float(np.clip(tau_val, 1e-4, 1.0 - 1e-4)),
            **base_kwargs,
        )
        est.fit(X_sub, y_sub, sample_weight=w_sub)
        Q_anc[:, idx] = est.predict(X_ev_df)
        del est
        gc.collect()

    if len(taus) <= len(ANCHOR_TAUS) and not np.allclose(anc_taus, taus):
        Q_eval = _probit_interpolate_quantiles(Q_anc, anc_taus, taus)
    elif len(taus) > len(ANCHOR_TAUS):
        Q_eval = _probit_interpolate_quantiles(Q_anc, anc_taus, taus)
    else:
        Q_eval = Q_anc
    Q_eval = _postprocess_quantiles(Q_eval)

    if not return_aux:
        del X_sub, X_ev_df
        gc.collect()
        return Q_eval

    # Fit conditional mean (mu_hat) and residual log-dispersion (sigma_hat)
    est_mu = HistGradientBoostingRegressor(loss="squared_error", **base_kwargs)
    est_mu.fit(X_sub, y_sub, sample_weight=w_sub)
    mu_hat = np.clip(est_mu.predict(X_ev_df).astype(np.float64), 1.0, 2160.0)

    if n_sub >= 2000:
        rng = np.random.default_rng(seed + 101)
        fold_mask = rng.integers(0, 2, size=n_sub) == 0
        mu_oof = np.empty(n_sub, dtype=np.float64)
        for part in (True, False):
            tr_m = fold_mask if part else ~fold_mask
            va_m = ~tr_m
            if int(np.sum(tr_m)) >= 10 and int(np.sum(va_m)) >= 1:
                est_f = HistGradientBoostingRegressor(loss="squared_error", **base_kwargs)
                est_f.fit(X_sub.iloc[tr_m], y_sub[tr_m], sample_weight=w_sub[tr_m])
                mu_oof[va_m] = est_f.predict(X_sub.iloc[va_m])
                del est_f
            else:
                mu_oof[va_m] = float(np.average(y_sub, weights=w_sub))
        gc.collect()
    else:
        mu_oof = est_mu.predict(X_sub)
    del est_mu
    gc.collect()

    log_abs_res = np.log1p(np.abs(y_sub - np.clip(mu_oof, 1.0, 2160.0)))
    est_sig = HistGradientBoostingRegressor(loss="squared_error", **base_kwargs)
    est_sig.fit(X_sub, log_abs_res, sample_weight=w_sub)
    sigma_hat = np.clip(np.expm1(est_sig.predict(X_ev_df)).astype(np.float64), 1.0, 600.0)
    del est_sig, X_sub, X_ev_df
    gc.collect()

    return {
        "Q": Q_eval,
        "mu_hat": mu_hat,
        "sigma_hat": sigma_hat,
        "tau_grid": taus,
    }


def fit(
    X_train: pd.DataFrame | np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray | None = None,
    *,
    tau_grid: tuple[float, ...] | list[float] | np.ndarray | None = None,
    seed: int = config.RANDOM_SEED,
    max_train_rows: int = 900_000,
    per_carrier_cap: int = 140_000,
    max_iter: int = 150,
    max_leaf_nodes: int = 63,
    learning_rate: float = 0.06,
    l2_regularization: float = 2.0,
) -> dict[str, Any]:
    """Fit HGBR quantile & dispersion estimators and return a lightweight state dict."""
    taus = np.asarray(tau_grid if tau_grid is not None else config.TAU_GRID, dtype=np.float64)
    y_raw = np.nan_to_num(np.asarray(y_train, dtype=np.float64), nan=160.0, posinf=2160.0, neginf=1.0)
    y_arr = np.clip(y_raw, 1.0, 2160.0)
    n_tr = len(y_arr)
    if n_tr == 0:
        raise ValueError("X_train and y_train must be non-empty")
    w_arr = (
        np.ones(n_tr, dtype=np.float64)
        if sample_weight is None
        else np.clip(
            np.nan_to_num(np.asarray(sample_weight, dtype=np.float64), nan=1.0, posinf=1e6, neginf=1e-6),
            1e-6,
            1e6,
        )
    )

    X_tr_df = _prepare_frame(X_train)
    cat_cols = _detect_categorical_cols(X_tr_df)
    train_cols = list(X_tr_df.columns)
    X_sub, y_sub, w_sub = _carrier_stratified_subsample(
        X_tr_df, y_arr, w_arr, max_train_rows=max_train_rows, per_carrier_cap=per_carrier_cap, seed=seed
    )
    del X_tr_df
    gc.collect()

    n_sub = len(X_sub)
    if n_sub < 10:
        return {
            "fallback": True,
            "y_sub": y_sub,
            "w_sub": w_sub,
            "train_cols": train_cols,
            "cat_cols": cat_cols,
            "anc_taus": taus,
        }

    base_kwargs = _make_hgbr_kwargs(
        n_sub=n_sub,
        cat_cols=cat_cols,
        max_iter=max_iter,
        max_leaf_nodes=max_leaf_nodes,
        learning_rate=learning_rate,
        l2_regularization=l2_regularization,
        seed=seed,
    )
    anc_taus = np.sort(taus.copy()) if len(taus) <= len(ANCHOR_TAUS) else np.asarray(ANCHOR_TAUS, dtype=np.float64)
    q_models: dict[float, HistGradientBoostingRegressor] = {}
    for tau_val in anc_taus:
        est = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=float(np.clip(tau_val, 1e-4, 1.0 - 1e-4)),
            **base_kwargs,
        )
        est.fit(X_sub, y_sub, sample_weight=w_sub)
        q_models[float(tau_val)] = est

    est_mu = HistGradientBoostingRegressor(loss="squared_error", **base_kwargs)
    est_mu.fit(X_sub, y_sub, sample_weight=w_sub)
    mu_in = est_mu.predict(X_sub)
    log_abs_res = np.log1p(np.abs(y_sub - np.clip(mu_in, 1.0, 2160.0)))
    est_sig = HistGradientBoostingRegressor(loss="squared_error", **base_kwargs)
    est_sig.fit(X_sub, log_abs_res, sample_weight=w_sub)

    return {
        "fallback": False,
        "train_cols": train_cols,
        "cat_cols": cat_cols,
        "anc_taus": anc_taus,
        "q_models": q_models,
        "est_mu": est_mu,
        "est_sig": est_sig,
    }


def predict_distribution(
    fitted: dict[str, Any],
    X_eval: pd.DataFrame | np.ndarray,
    tau_grid: tuple[float, ...] | list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    taus = np.asarray(tau_grid if tau_grid is not None else config.TAU_GRID, dtype=np.float64)
    X_ev_df = _prepare_frame(X_eval, columns=fitted["train_cols"], cat_cols=fitted["cat_cols"])
    n_ev = len(X_ev_df)
    if n_ev == 0:
        return {
            "Q": np.empty((0, len(taus)), dtype=np.float64),
            "mu_hat": np.empty(0, dtype=np.float64),
            "sigma_hat": np.empty(0, dtype=np.float64),
            "tau_grid": taus,
        }

    if fitted.get("fallback", False):
        y_sub = fitted["y_sub"]
        w_sub = fitted["w_sub"]
        q_vals = np.array([_weighted_empirical_quantile(y_sub, w_sub, float(t)) for t in taus], dtype=np.float64)
        mu_val = float(np.average(y_sub, weights=w_sub)) if len(y_sub) else 160.0
        sig_val = float(np.sqrt(np.average((y_sub - mu_val) ** 2, weights=w_sub))) if len(y_sub) > 1 else 40.0
        return {
            "Q": _postprocess_quantiles(np.tile(q_vals, (n_ev, 1))),
            "mu_hat": np.full(n_ev, np.clip(mu_val, 1.0, 2160.0), dtype=np.float64),
            "sigma_hat": np.full(n_ev, np.clip(sig_val, 1.0, 600.0), dtype=np.float64),
            "tau_grid": taus,
        }

    anc_taus = fitted["anc_taus"]
    Q_anc = np.empty((n_ev, len(anc_taus)), dtype=np.float64)
    for idx, t in enumerate(anc_taus):
        Q_anc[:, idx] = fitted["q_models"][float(t)].predict(X_ev_df)
    Q_out = _postprocess_quantiles(_probit_interpolate_quantiles(Q_anc, anc_taus, taus))
    mu_hat = np.clip(fitted["est_mu"].predict(X_ev_df).astype(np.float64), 1.0, 2160.0)
    sigma_hat = np.clip(np.expm1(fitted["est_sig"].predict(X_ev_df)).astype(np.float64), 1.0, 600.0)
    return {
        "Q": Q_out,
        "mu_hat": mu_hat,
        "sigma_hat": sigma_hat,
        "tau_grid": taus,
    }


def predict_quantiles(
    fitted: dict[str, Any],
    X_eval: pd.DataFrame | np.ndarray,
    tau_grid: tuple[float, ...] | list[float] | np.ndarray | None = None,
) -> np.ndarray:
    return predict_distribution(fitted, X_eval, tau_grid=tau_grid)["Q"]
