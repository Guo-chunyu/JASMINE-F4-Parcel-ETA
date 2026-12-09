from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src import config as _config  # noqa: F401 - ensures workspace env config on import


def compute_ipcw_weights(
    df_train: pd.DataFrame,
    t_cut: str | pd.Timestamp,
    *,
    y_hours: np.ndarray | None = None,
    carrier_col: str = "lgs_company_nm",
    min_surv: float = 0.05,
    max_weight: float = 12.0,
    recency_boost: float = 0.40,
    recency_tau_days: float = 7.0,
    recency_ref_time: str | pd.Timestamp | None = None,
    uncensored: bool = False,
    arrival_pay_times: pd.Series | pd.DatetimeIndex | np.ndarray | None = None,
) -> np.ndarray:
    """Compute stabilized causal right-truncation IPCW + recency weights for sign_time < t_cut.

    Under observation cutoff ``t_cut``, each order ``j`` has censoring horizon ``C_j = t_cut - pay_time_j``.
    Supply ``arrival_pay_times`` for ALL paid orders, including those not yet
    issued or signed ("arrival" means payment/order arrival, not carrier intake).
    Only payment timestamps strictly before the cutoff are used; no
    unobserved labels enter the censoring-horizon estimate. For observed labels
    we estimate ``G_hat_C(y) = (sum_j I(C_j > y) + 0.5) / (N + 1)``.
    This is a smoothed marginal estimate, not a guarantee of unbiased correction
    when durations and arrival times depend on one another. Without a full
    arrival cohort the legacy approximation remains available with a warning;
    its completed-order horizon distribution is selection-biased.
    """
    del carrier_col
    if len(df_train) == 0:
        return np.empty(0, dtype=np.float64)

    ts_cut = pd.Timestamp(t_cut)
    ts_rec = pd.Timestamp(recency_ref_time) if recency_ref_time is not None else ts_cut
    if "sign_time" in df_train.columns:
        if not bool((pd.to_datetime(df_train["sign_time"]) < ts_cut).all()):
            raise ValueError("df_train contains rows with sign_time >= t_cut")

    pay_dt = pd.to_datetime(df_train["pay_time"], errors="coerce")
    raw_rec_sec = (ts_rec - pay_dt).dt.total_seconds().to_numpy(dtype=np.float64)
    raw_elapsed_days = raw_rec_sec / 86400.0
    elapsed_days = np.where(np.isfinite(raw_elapsed_days), np.maximum(0.0, raw_elapsed_days), 0.0)

    if uncensored:
        # Full-data test training (all 5.27M orders completed, zero right-censoring bias):
        # apply pure exponential recency anchored at recency_ref_time without truncation distortion.
        w_trunc = np.ones(len(df_train), dtype=np.float64)
    else:
        if arrival_pay_times is None:
            warnings.warn(
                "arrival_pay_times was not supplied: IPCW uses a selected completed-order "
                "cohort approximation, not an unbiased censoring distribution",
                RuntimeWarning,
                stacklevel=2,
            )
            cohort_pay = pay_dt
        else:
            cohort_pay = pd.Series(pd.to_datetime(arrival_pay_times, errors="coerce"))
            if cohort_pay.isna().any():
                raise ValueError("arrival_pay_times contains missing or invalid timestamps")
            cohort_pay = cohort_pay.loc[cohort_pay < ts_cut]
            if len(cohort_pay) == 0:
                raise ValueError("arrival_pay_times has no arrivals strictly before t_cut")
        raw_sec = (ts_cut - cohort_pay).dt.total_seconds().to_numpy(dtype=np.float64)
        raw_span_h = raw_sec / 3600.0
        fin_span = np.maximum(raw_span_h[np.isfinite(raw_span_h)], 0.0)

        if y_hours is not None:
            dur_arr = np.asarray(y_hours, dtype=np.float64)
            if len(dur_arr) != len(df_train):
                raise ValueError(f"y_hours length {len(dur_arr)} != df_train length {len(df_train)}")
            dur_clean = np.where(np.isfinite(dur_arr), np.clip(dur_arr, 0.0, 2160.0), 0.0)
            if arrival_pay_times is not None or len(fin_span) >= 20:
                c_sorted = np.sort(fin_span)
                n_c = float(len(c_sorted))
                n_le = np.searchsorted(c_sorted, dur_clean, side="right").astype(np.float64)
                g_emp = (n_c - n_le + 0.5) / (n_c + 1.0)
                g_surv = np.clip(g_emp, min_surv, 1.0)
            else:
                span_h = max(24.0, float(np.max(fin_span)) if len(fin_span) > 0 else 24.0)
                g_surv = np.clip(1.0 - dur_clean / span_h, min_surv, 1.0)
            w_trunc = 1.0 / g_surv
        else:
            g_cohort = np.clip(1.0 - np.exp(-np.maximum(elapsed_days, 0.25) / 8.0), 0.15, 1.0)
            w_trunc = 1.0 / g_cohort

    recency = 1.0 + recency_boost * np.exp(-elapsed_days / recency_tau_days)
    w = np.clip(w_trunc * recency, 1.0, max_weight)
    mean_w = float(np.mean(w))
    if np.isfinite(mean_w) and mean_w > 0.0:
        w = w / mean_w
    else:
        w = np.ones(len(df_train), dtype=np.float64)
    return w.astype(np.float64)
