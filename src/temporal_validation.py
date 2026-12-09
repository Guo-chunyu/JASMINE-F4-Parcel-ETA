"""Shared label-availability guards for *local* out-of-time fitting.

Final competition inference may use all supplied training labels; callers must
not apply an artificial local cutoff to that explicitly permitted final fit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _valid_timestamps(values: pd.Series, name: str) -> pd.Series:
    timestamps = pd.to_datetime(values, errors="coerce")
    if timestamps.isna().any():
        raise ValueError(f"{name} contains missing or invalid timestamps")
    return timestamps


def get_label_available_time(meta_df: pd.DataFrame) -> pd.Series:
    """Return sign time, or conservatively reconstruct it from pay time + hours.

    The original sign timestamp is authoritative when present. Reconstruction
    rounds upward to microseconds so float-hour roundoff cannot make a label at
    the cutoff appear available a nanosecond early. Missing/invalid evidence
    fails closed instead of silently including rows in a fit.
    """
    if "sign_time" in meta_df.columns:
        return _valid_timestamps(meta_df["sign_time"], "sign_time")
    if not {"pay_time", "y_total_hours"}.issubset(meta_df.columns):
        raise ValueError("label availability requires sign_time or pay_time + y_total_hours")
    pay = _valid_timestamps(meta_df["pay_time"], "pay_time")
    hours = pd.to_numeric(meta_df["y_total_hours"], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(hours).all() or np.any(hours < 0.0):
        raise ValueError("y_total_hours must be finite and nonnegative to reconstruct sign_time")
    try:
        sign = (pay + pd.to_timedelta(hours, unit="h")).dt.ceil("us")
    except (OverflowError, ValueError) as exc:
        raise ValueError("cannot reconstruct sign_time from y_total_hours") from exc
    return _valid_timestamps(sign, "reconstructed sign_time")


def label_available_mask(meta_df: pd.DataFrame, cutoff: str | pd.Timestamp) -> np.ndarray:
    """Positional boolean mask for labels strictly observable before ``cutoff``.

    Existing pay/issue timestamps must also precede the cutoff. Apply this same
    mask to every aligned prediction, target, feature, and weight array.
    """
    cut = pd.Timestamp(cutoff)
    if pd.isna(cut):
        raise ValueError("cutoff must be a valid timestamp")
    available = get_label_available_time(meta_df) < cut
    for column in ("pay_time", "issue_time"):
        if column in meta_df.columns:
            available &= _valid_timestamps(meta_df[column], column) < cut
    return available.to_numpy(dtype=bool)
