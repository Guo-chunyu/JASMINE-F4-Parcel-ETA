from __future__ import annotations

import gc
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from src import config

TAIL_BUSINESS_FEATS: tuple[str, ...] = (
    "causal_carrier_prev24h_vol",
    "causal_carrier_surge_12_48",
    "causal_carrier_backlog_24_72",
    "causal_cwh_backlog_24_72",
    "causal_croute_backlog_24_72",
    "causal_cport_backlog_24_72",
    "hist_carrier_pack_slope_1d_7d",
    "hist_carrier_takeoff_slope_1d_7d",
    "hist_carrier_accept_slope_1d_7d",
    "hist_carrier_outsend_slope_1d_7d",
    "hist_carrier_collectsign_slope_1d_7d",
    "hist_carrier_accept_rec14d_ratio",
    "te_c_wh_p312",
    "te_c_wh_chnl_p312",
    "te_c_route_p312",
    "te_c_air_p312",
    "te_c_prvn_city_p312",
    "te_post_p312",
    "issue_lag_hours",
    "log_weight",
    "is_chnl_unk",
    "is_post_unk",
)


def build_tail_meta_features(
    Q: np.ndarray,
    taus: np.ndarray,
    carriers: np.ndarray,
    vol_arr: np.ndarray | None = None,
    ens_std_q90: np.ndarray | None = None,
    ens_std_q97: np.ndarray | None = None,
    extra_feats: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Build strictly decision-time Stage-2 meta-features from Stage-1 quantile distributions."""
    Q64 = np.asarray(Q, dtype=np.float64)
    n = len(Q64)
    idx_50 = int(np.argmin(np.abs(taus - 0.50)))
    idx_80 = int(np.argmin(np.abs(taus - 0.80)))
    idx_90 = int(np.argmin(np.abs(taus - 0.90)))
    idx_95 = int(np.argmin(np.abs(taus - 0.95)))
    idx_97 = int(np.argmin(np.abs(taus - 0.97)))
    idx_985 = int(np.argmin(np.abs(taus - 0.985)))
    idx_995 = int(np.argmin(np.abs(taus - 0.995)))

    q50 = Q64[:, idx_50]
    q80 = Q64[:, idx_80]
    q90 = Q64[:, idx_90]
    q95 = Q64[:, idx_95]
    q97 = Q64[:, idx_97]
    q985 = Q64[:, idx_985]
    q995 = Q64[:, idx_995]

    T0 = np.maximum.reduce([q90, q97 - config.SEVERE_OVER_HOURS, np.ones(n, dtype=np.float64)])
    spread_97_50 = np.maximum(q97 - q50, 0.0)
    spread_995_90 = np.maximum(q995 - q90, 0.0)
    spread_995_97 = np.maximum(q995 - q97, 0.0)
    tail_skew = spread_995_90 / np.maximum(spread_97_50, 1.0)
    rel_spread = spread_97_50 / np.maximum(q50, 1.0)
    sev_gap = (T0 + config.SEVERE_OVER_HOURS) - q97
    sev_margin_995 = q995 - (T0 + config.SEVERE_OVER_HOURS)

    # Deterministic carrier integer encoding sorted by carrier string
    c_str = np.asarray(carriers, dtype=str)
    u_c = sorted(set(c_str.tolist()))
    c_map = {c: i for i, c in enumerate(u_c)}
    c_code = np.array([c_map.get(c, -1) for c in c_str], dtype=np.int32)

    v_clean = (
        np.where(np.isfinite(vol_arr) & (vol_arr > 0.0), vol_arr, 1.0).astype(np.float64)
        if vol_arr is not None
        else np.ones(n, dtype=np.float64)
    )
    std90 = (
        np.nan_to_num(np.asarray(ens_std_q90, dtype=np.float64), nan=0.0, posinf=200.0, neginf=0.0)
        if ens_std_q90 is not None
        else np.zeros(n, dtype=np.float64)
    )
    std97 = (
        np.nan_to_num(np.asarray(ens_std_q97, dtype=np.float64), nan=0.0, posinf=200.0, neginf=0.0)
        if ens_std_q97 is not None
        else np.zeros(n, dtype=np.float64)
    )

    cols: dict[str, Any] = {
        "s2_T0": T0.astype(np.float32),
        "s2_q50": q50.astype(np.float32),
        "s2_q80": q80.astype(np.float32),
        "s2_q90": q90.astype(np.float32),
        "s2_q95": q95.astype(np.float32),
        "s2_q97": q97.astype(np.float32),
        "s2_q985": q985.astype(np.float32),
        "s2_q995": q995.astype(np.float32),
        "s2_spread_97_50": spread_97_50.astype(np.float32),
        "s2_spread_995_90": spread_995_90.astype(np.float32),
        "s2_spread_995_97": spread_995_97.astype(np.float32),
        "s2_tail_skew": np.clip(tail_skew, 0.0, 20.0).astype(np.float32),
        "s2_rel_spread": np.clip(rel_spread, 0.0, 20.0).astype(np.float32),
        "s2_sev_gap": sev_gap.astype(np.float32),
        "s2_sev_margin_995": sev_margin_995.astype(np.float32),
        "s2_log_vol": np.log1p(v_clean).astype(np.float32),
        "s2_ens_std_q90": std90.astype(np.float32),
        "s2_ens_std_q97": std97.astype(np.float32),
        "s2_carrier_code": c_code,
    }
    if extra_feats is not None and len(extra_feats) == n:
        for c in extra_feats.columns:
            if c not in cols:
                arr = np.nan_to_num(
                    pd.to_numeric(extra_feats[c], errors="coerce").to_numpy(dtype=np.float64),
                    nan=0.0,
                    posinf=2160.0,
                    neginf=0.0,
                )
                cols[f"s2_x_{c}"] = arr.astype(np.float32)

    return pd.DataFrame(cols), T0


def fit_predict_severe_tail_prob(
    Q_fit: np.ndarray,
    y_fit: np.ndarray,
    carriers_fit: np.ndarray,
    Q_target: np.ndarray,
    carriers_target: np.ndarray,
    taus: np.ndarray,
    *,
    vol_fit: np.ndarray | None = None,
    vol_target: np.ndarray | None = None,
    ens_std_q90_fit: np.ndarray | None = None,
    ens_std_q97_fit: np.ndarray | None = None,
    ens_std_q90_target: np.ndarray | None = None,
    ens_std_q97_target: np.ndarray | None = None,
    extra_fit: pd.DataFrame | None = None,
    extra_target: pd.DataFrame | None = None,
    fold_fit: np.ndarray | None = None,
    sample_weight_fit: np.ndarray | None = None,
    seed: int = config.RANDOM_SEED,
    n_jobs: int = config.DEFAULT_NUM_THREADS,
) -> dict[str, Any]:
    """
    Train Stage-2 LightGBM binary tail classifier for P(Y > T0 + 24 | X) with
    equal-carrier-weighted objective & isotonic probability calibration.
    """
    n_fit = len(y_fit)
    n_tgt = len(Q_target)
    if n_tgt == 0:
        return {"p_severe_target": np.empty(0, dtype=np.float64), "T0_target": np.empty(0, dtype=np.float64)}

    X_fit, T0_fit = build_tail_meta_features(
        Q_fit, taus, carriers_fit, vol_fit, ens_std_q90_fit, ens_std_q97_fit, extra_fit
    )
    X_tgt, T0_tgt = build_tail_meta_features(
        Q_target, taus, carriers_target, vol_target, ens_std_q90_target, ens_std_q97_target, extra_target
    )

    # Align carrier codes consistently between fit and target
    c_fit_str = np.asarray(carriers_fit, dtype=str)
    c_tgt_str = np.asarray(carriers_target, dtype=str)
    all_c = sorted(set(c_fit_str.tolist()) | set(c_tgt_str.tolist()))
    c_map = {c: i for i, c in enumerate(all_c)}
    X_fit["s2_carrier_code"] = np.array([c_map[c] for c in c_fit_str], dtype=np.int32)
    X_tgt["s2_carrier_code"] = np.array([c_map[c] for c in c_tgt_str], dtype=np.int32)

    y_fin = np.isfinite(y_fit)
    z_fit = (np.asarray(y_fit, dtype=np.float64) > (T0_fit + config.SEVERE_OVER_HOURS)).astype(np.int32)
    if int(np.sum(y_fin)) < 200 or int(np.sum(z_fit[y_fin])) < 10:
        base_rate = float(np.mean(z_fit[y_fin])) if int(np.sum(y_fin)) > 0 else 0.03
        return {
            "p_severe_target": np.full(n_tgt, np.clip(base_rate, 1e-4, 0.5), dtype=np.float64),
            "T0_target": T0_tgt,
            "base_rate": base_rate,
        }

    # Carrier-balanced + recency weighting (reflects equal-weight carrier penalty in score.py!)
    w_fit = np.ones(n_fit, dtype=np.float64)
    u_c, cnt_c = np.unique(c_fit_str[y_fin], return_counts=True)
    for cv, cnt in zip(u_c, cnt_c):
        # Smooth inverse-sqrt carrier balancing so small carriers (LSP_0004/0008/0001/0005) get strong signal
        w_fit[c_fit_str == cv] *= float(np.sqrt(max(n_fit / max(len(u_c) * float(cnt), 1.0), 0.25)))
    if fold_fit is not None and len(fold_fit) == n_fit:
        f_arr = np.asarray(fold_fit, dtype=np.float64)
        f_max = float(np.nanmax(f_arr)) if np.any(np.isfinite(f_arr)) else 0.0
        w_fit *= np.where(np.isfinite(f_arr), np.exp(-0.5 * np.maximum(f_max - f_arr, 0.0)), 1.0)
    if sample_weight_fit is not None and len(sample_weight_fit) == n_fit:
        sw_f = np.clip(
            np.nan_to_num(np.asarray(sample_weight_fit, dtype=np.float64), nan=1.0, posinf=10.0, neginf=0.05),
            0.05,
            10.0,
        )
        w_fit *= sw_f

    X_f = X_fit.loc[y_fin].reset_index(drop=True)
    z_f = z_fit[y_fin]
    w_f = w_fit[y_fin]
    w_f = w_f / max(float(np.mean(w_f)), 1e-12)
    c_f = c_fit_str[y_fin]

    # Deterministic 85/15 split for isotonic probability calibration
    rng = np.random.default_rng(seed + 101)
    n_f = len(z_f)
    perm = rng.permutation(n_f)
    n_cal = min(150_000, max(30, min(n_f // 3, int(0.15 * n_f))))
    cal_idx = perm[:n_cal]
    tr_idx = perm[n_cal:]

    # Cap training rows at 1.2M for fast Stage-2 fitting (stratified by carrier)
    if len(tr_idx) > 1_200_000:
        tr_idx = np.sort(rng.choice(tr_idx, size=1_200_000, replace=False))

    ds_tr = lgb.Dataset(
        X_f.iloc[tr_idx],
        label=z_f[tr_idx],
        weight=w_f[tr_idx],
        categorical_feature=["s2_carrier_code"],
        free_raw_data=True,
    )
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "boosting_type": "gbdt",
        "learning_rate": 0.04,
        "num_leaves": 63,
        "min_child_samples": max(5, min(150, max(5, len(tr_idx) // 50))),
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.80,
        "reg_alpha": 1.0,
        "reg_lambda": 6.0,
        "feature_pre_filter": False,
        "force_col_wise": True,
        "n_jobs": int(n_jobs),
        "seed": int(seed + 77),
        "deterministic": True,
        "verbose": -1,
    }
    bst = lgb.train(params, ds_tr, num_boost_round=400)
    raw_cal = np.clip(bst.predict(X_f.iloc[cal_idx], num_threads=int(n_jobs)), 1e-6, 1.0 - 1e-6)
    raw_tgt = np.clip(bst.predict(X_tgt, num_threads=int(n_jobs)), 1e-6, 1.0 - 1e-6)

    # Global isotonic calibration + per-carrier Empirical-Bayes rate alignment
    iso = IsotonicRegression(y_min=1e-4, y_max=0.95, out_of_bounds="clip")
    iso.fit(raw_cal, z_f[cal_idx].astype(np.float64))
    p_cal_iso = np.asarray(iso.predict(raw_cal), dtype=np.float64)
    p_tgt_iso = np.asarray(iso.predict(raw_tgt), dtype=np.float64)

    # Empirical-Bayes per-carrier log-odds intercept calibration on calibration slice
    c_cal = c_f[cal_idx]
    z_cal = z_f[cal_idx].astype(np.float64)
    eps = 1e-5
    logit_tgt = np.log(np.clip(p_tgt_iso, eps, 1.0 - eps) / np.clip(1.0 - p_tgt_iso, eps, 1.0 - eps))
    p_tgt_final = p_tgt_iso.copy()

    for cv in np.unique(c_tgt_str):
        m_cal = c_cal == cv
        m_tgt = c_tgt_str == cv
        n_c = int(np.sum(m_cal))
        if n_c >= 50:
            emp_r = float(np.mean(z_cal[m_cal]))
            pred_r = float(np.mean(p_cal_iso[m_cal]))
            # EB shrinkage of carrier rate ratio
            eb_w = float(n_c) / (float(n_c) + 500.0)
            ratio = eb_w * (emp_r + 1e-4) / (pred_r + 1e-4) + (1.0 - eb_w)
            delta_logit = float(np.clip(np.log(max(ratio, 0.2)), -1.2, 1.2))
            p_tgt_final[m_tgt] = 1.0 / (1.0 + np.exp(-np.clip(logit_tgt[m_tgt] + delta_logit, -10.0, 10.0)))

    feat_imp_gain = dict(zip(bst.feature_name(), bst.feature_importance(importance_type="gain").astype(float).tolist()))
    del bst, ds_tr
    gc.collect()

    return {
        "p_severe_target": np.clip(p_tgt_final, 1e-4, 0.95),
        "T0_target": T0_tgt,
        "mean_p_severe": float(np.mean(p_tgt_final)),
        "feature_importance_gain": feat_imp_gain,
    }
