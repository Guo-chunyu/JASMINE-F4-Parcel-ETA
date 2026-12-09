from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src import config  # noqa: F401 - ensures W:\ env config on import
from src.cv_split import filter_train_by_cutoff
from src.data_prep import EMPTY_STAGE_COLS

DEFAULT_SIGNAL_STAGE_COLS: tuple[str, ...] = (
    "pack_time",
    "preshpp_time",
    "goods_send_time",
    "combine_pkg_send_time",
    "fillcarshpp_time",
    "takeoff_time",
    "customs_clear_time",
    "arrive_time",
    "outbound_transfer_time",
    "fm_collect_time",
    "accept_time",
    "outsend_time",
    "collectsign_time",
)

_CARRIER_STAGE_MEANS: tuple[tuple[str, str, float], ...] = (
    ("pack_time", "hist_stage_pack_mean", 48.0),
    ("goods_send_time", "hist_stage_goods_send_mean", 52.0),
    ("takeoff_time", "hist_stage_takeoff_mean", 96.0),
    ("customs_clear_time", "hist_stage_customs_clear_mean", 120.0),
    ("accept_time", "hist_stage_accept_mean", 132.0),
    ("outsend_time", "hist_stage_outsend_mean", 156.0),
    ("collectsign_time", "hist_stage_collectsign_mean", 168.0),
)


def read_signal_stages(
    stages_path: Path,
    t_cut: str | pd.Timestamp | None = None,
    stage_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Load only pkg_no, sign_time, and high-signal non-empty stage columns from Parquet."""
    pf = pq.ParquetFile(stages_path)
    avail = set(pf.schema_arrow.names)
    cols = list(DEFAULT_SIGNAL_STAGE_COLS if stage_cols is None else stage_cols)
    selected = [
        c
        for c in ("pkg_no", "sign_time", *cols)
        if c in avail and c not in EMPTY_STAGE_COLS
    ]
    # Deduplicate while preserving order
    selected = list(dict.fromkeys(selected))
    df = pq.read_table(stages_path, columns=selected).to_pandas()
    if t_cut is not None and "sign_time" in df.columns:
        ts_cut = pd.Timestamp(t_cut)
        df = df.loc[pd.to_datetime(df["sign_time"]) < ts_cut].copy()
    return df


def _empty_result(fallback_mean: float = 48.0) -> dict[str, Any]:
    global_stats: dict[str, float] = {
        "hist_stage_pack_mean": float(fallback_mean),
        "hist_stage_goods_send_mean": 52.0,
        "hist_stage_takeoff_mean": 96.0,
        "hist_stage_customs_clear_mean": 120.0,
        "hist_stage_accept_mean": 132.0,
        "hist_stage_outsend_mean": 156.0,
        "hist_stage_collectsign_mean": 168.0,
        "hist_stage_collectsign_p90": 260.0,
        "hist_stage_seg_wh_accept_mean": 80.0,
        "hist_stage_seg_accept_outsend_mean": 24.0,
        "hist_stage_inv_rate": 0.0,
        "hist_stage_pack_comp_rate": 0.0,
        "hist_stage_accept_rec14d_ratio": 1.0,
        "hist_stage_pack_slope_1d_7d": 1.0,
        "hist_stage_takeoff_slope_1d_7d": 1.0,
        "hist_stage_accept_slope_1d_7d": 1.0,
        "hist_stage_outsend_slope_1d_7d": 1.0,
        "hist_stage_collectsign_slope_1d_7d": 1.0,
    }
    carrier_cols = [
        "lgs_company_nm",
        "hist_stage_count",
        *global_stats.keys(),
    ]
    return {
        "carrier_stats": pd.DataFrame(columns=carrier_cols),
        "carrier_wh_stats": pd.DataFrame(
            columns=[
                "lgs_company_nm",
                "stk_cate_tp_nm",
                "hist_cwh_count",
                "hist_cwh_pack_mean",
                "hist_cwh_accept_mean",
                "hist_cwh_outsend_mean",
            ]
        ),
        "carrier_chnl_stats": pd.DataFrame(
            columns=[
                "lgs_company_nm",
                "shpp_chnl",
                "hist_cchnl_count",
                "hist_cchnl_accept_mean",
                "hist_cchnl_outsend_mean",
            ]
        ),
        "carrier_mode_stats": pd.DataFrame(
            columns=[
                "lgs_company_nm",
                "mode_category",
                "hist_cmode_count",
                "hist_cmode_accept_mean",
                "hist_cmode_outsend_mean",
            ]
        ),
        "global_mean": float(fallback_mean),
        "global_stats": global_stats,
    }


def _shrink_mean(
    raw_mean: pd.Series,
    cnt: pd.Series,
    prior: pd.Series | float,
    alpha: float,
) -> pd.Series:
    cnt_f = pd.to_numeric(cnt, errors="coerce").fillna(0.0).astype(np.float64)
    raw_f = pd.to_numeric(raw_mean, errors="coerce").astype(np.float64)
    prior_f = (
        pd.to_numeric(prior, errors="coerce").fillna(0.0).astype(np.float64)
        if isinstance(prior, pd.Series)
        else float(prior)
    )
    valid = np.isfinite(raw_f) & (cnt_f > 0.0)
    num = np.where(valid, cnt_f * raw_f + alpha * prior_f, alpha * prior_f)
    den = np.where(valid, cnt_f + alpha, alpha)
    out = np.clip(num / np.maximum(den, 1e-9), 0.0, 2160.0)
    return pd.Series(out, index=raw_mean.index, dtype=np.float64)


def compute_causal_stage_stats(
    train_core: pd.DataFrame,
    train_stages: pd.DataFrame,
    t_cut: str | pd.Timestamp,
    stage_cols: Sequence[str] | None = None,
    recent_days: int = 14,
    smooth_alpha: float = 20.0,
    recency_ref_time: str | pd.Timestamp | None = None,
) -> dict[str, Any]:
    """Compute strictly causal historical stage aggregates using sign_time < t_cut and stage_time < t_cut."""
    ts_cut = pd.Timestamp(t_cut)
    ts_rec = pd.Timestamp(recency_ref_time) if recency_ref_time is not None else ts_cut

    if len(train_core) == 0 or len(train_stages) == 0:
        return _empty_result()

    # 1. Strictly filter core rows by sign_time < t_cut (plus pay_time/issue_time < t_cut if present)
    core_cols = [
        c
        for c in (
            "pkg_no",
            "lgs_company_nm",
            "stk_cate_tp_nm",
            "shpp_chnl",
            "mode_category",
            "pay_time",
            "issue_time",
            "sign_time",
        )
        if c in train_core.columns
    ]
    core_tr = filter_train_by_cutoff(train_core[core_cols], ts_cut)
    if len(core_tr) == 0:
        return _empty_result()

    # 2. Strictly filter stage rows by sign_time < t_cut and skip all-null columns
    base_cols = DEFAULT_SIGNAL_STAGE_COLS if stage_cols is None else tuple(stage_cols)
    selected_cols = [
        c
        for c in base_cols
        if c in train_stages.columns and c not in EMPTY_STAGE_COLS and c != "sign_time"
    ]
    selected_cols = list(dict.fromkeys(selected_cols))

    st_read_cols = [
        c for c in ("pkg_no", "sign_time", *selected_cols) if c in train_stages.columns
    ]
    if "sign_time" in train_stages.columns:
        st_sign = pd.to_datetime(train_stages["sign_time"], errors="coerce")
        st_mask = st_sign.notna() & (st_sign < ts_cut)
        st_sub = train_stages.loc[st_mask, st_read_cols]
    else:
        st_sub = train_stages[st_read_cols]

    if len(st_sub) == 0:
        return _empty_result()

    # 3. Align stage rows to pre-cutoff core rows without merge/join on pkg_no
    if (
        len(st_sub) == len(core_tr)
        and (st_sub["pkg_no"].to_numpy() == core_tr["pkg_no"].to_numpy()).all()
    ):
        core_al = core_tr.reset_index(drop=True)
        st_al = st_sub.reset_index(drop=True)
    else:
        core_tr_u = core_tr.drop_duplicates(subset=["pkg_no"], keep="first")
        idx = pd.Index(core_tr_u["pkg_no"]).get_indexer(st_sub["pkg_no"])
        keep = idx >= 0
        if not bool(keep.any()):
            return _empty_result()
        st_al = st_sub.iloc[keep].reset_index(drop=True)
        core_al = core_tr_u.iloc[idx[keep]].reset_index(drop=True)

    n_rows = len(core_al)
    issue_dt = pd.to_datetime(core_al["issue_time"])
    sign_dt = pd.to_datetime(core_al["sign_time"])

    # 4. Compute safe causal durations (stage_time < t_cut, inversions clamped >= 0.0)
    dur_map: dict[str, np.ndarray] = {}
    valid_map: dict[str, np.ndarray] = {}
    dt_map: dict[str, pd.Series] = {}
    inv_counts = np.zeros(n_rows, dtype=np.float64)
    obs_stage_counts = np.zeros(n_rows, dtype=np.float64)

    for scol in selected_cols:
        s_dt = pd.to_datetime(st_al[scol], errors="coerce")
        valid_s = s_dt.notna() & (s_dt < ts_cut)
        dt_map[scol] = s_dt
        if bool(valid_s.any()):
            raw_h = (s_dt - issue_dt).dt.total_seconds().to_numpy(dtype=np.float64) / 3600.0
            v_mask = valid_s.to_numpy(dtype=bool) & np.isfinite(raw_h)
            inv_mask = v_mask & (raw_h < 0.0)
            dur_arr = np.where(v_mask, np.clip(raw_h, 0.0, 2160.0), np.nan)
            inv_counts += inv_mask.astype(np.float64)
            obs_stage_counts += v_mask.astype(np.float64)
        else:
            v_mask = np.zeros(n_rows, dtype=bool)
            dur_arr = np.full(n_rows, np.nan, dtype=np.float64)
        dur_map[scol] = dur_arr
        valid_map[scol] = v_mask

    inv_rate_row = np.where(obs_stage_counts > 0.0, inv_counts / np.maximum(obs_stage_counts, 1.0), 0.0)

    # Inter-stage segment durations (strictly when both endpoints < t_cut)
    if "goods_send_time" in dt_map and "accept_time" in dt_map:
        both_ga = valid_map["goods_send_time"] & valid_map["accept_time"]
        raw_ga = (dt_map["accept_time"] - dt_map["goods_send_time"]).dt.total_seconds().to_numpy(dtype=np.float64) / 3600.0
        seg_wh_accept = np.where(both_ga & np.isfinite(raw_ga), np.clip(raw_ga, 0.0, 2160.0), np.nan)
    else:
        seg_wh_accept = np.full(n_rows, np.nan, dtype=np.float64)

    if "accept_time" in dt_map and "outsend_time" in dt_map:
        both_ao = valid_map["accept_time"] & valid_map["outsend_time"]
        raw_ao = (dt_map["outsend_time"] - dt_map["accept_time"]).dt.total_seconds().to_numpy(dtype=np.float64) / 3600.0
        seg_accept_outsend = np.where(both_ao & np.isfinite(raw_ao), np.clip(raw_ao, 0.0, 2160.0), np.nan)
    else:
        seg_accept_outsend = np.full(n_rows, np.nan, dtype=np.float64)

    # Recent-window drift signal + stage-timestamp 2d vs 10d acceleration/deceleration slopes
    # Anchored at ts_rec (equals ts_cut on OOF and 2026-09-21 on Test so OOF & Test share 100% identical cutoff semantics).
    # Each slope windows by the stage's OWN completion timestamp (dt_map[scol] < ts_rec) rather than sign_dt alone,
    # capturing fresher upstream warehouse/linehaul slowdowns while strictly honoring sign_time < ts_cut.
    rec_cut = ts_rec - pd.Timedelta(days=recent_days)
    is_rec = ((sign_dt >= rec_cut) & (sign_dt < ts_rec)).to_numpy(dtype=bool)
    is_rec_short_sign = ((sign_dt >= (ts_rec - pd.Timedelta(days=2))) & (sign_dt < ts_rec)).to_numpy(dtype=bool)
    is_rec_long_sign = ((sign_dt >= (ts_rec - pd.Timedelta(days=10))) & (sign_dt < ts_rec)).to_numpy(dtype=bool)
    if not bool(is_rec.any()):
        is_rec = (sign_dt >= (ts_cut - pd.Timedelta(days=recent_days))).to_numpy(dtype=bool)
    if not bool(is_rec_long_sign.any()):
        is_rec_long_sign = (sign_dt >= (ts_cut - pd.Timedelta(days=10))).to_numpy(dtype=bool)
    if not bool(is_rec_short_sign.any()):
        is_rec_short_sign = (sign_dt >= (ts_cut - pd.Timedelta(days=2))).to_numpy(dtype=bool)
    accept_base = dur_map.get("accept_time", dur_map.get("pack_time", np.full(n_rows, np.nan)))
    accept_rec14 = np.where(is_rec, accept_base, np.nan)
    pack_comp = valid_map.get("pack_time", np.zeros(n_rows, dtype=bool)).astype(np.float64)

    _SLOPE_STAGES: tuple[tuple[str, str], ...] = (
        ("pack_time", "hist_stage_pack_slope_1d_7d"),
        ("takeoff_time", "hist_stage_takeoff_slope_1d_7d"),
        ("accept_time", "hist_stage_accept_slope_1d_7d"),
        ("outsend_time", "hist_stage_outsend_slope_1d_7d"),
        ("collectsign_time", "hist_stage_collectsign_slope_1d_7d"),
    )
    slope_1d_arrs: dict[str, np.ndarray] = {}
    slope_7d_arrs: dict[str, np.ndarray] = {}
    for scol, _ in _SLOPE_STAGES:
        base_s = dur_map.get(scol, np.full(n_rows, np.nan))
        if scol in dt_map:
            s_dt = dt_map[scol]
            m_short = ((s_dt >= (ts_rec - pd.Timedelta(days=2))) & (s_dt < ts_rec)).to_numpy(dtype=bool)
            m_long = ((s_dt >= (ts_rec - pd.Timedelta(days=10))) & (s_dt < ts_rec)).to_numpy(dtype=bool)
            if not bool(m_short.any()):
                m_short = is_rec_short_sign
            if not bool(m_long.any()):
                m_long = is_rec_long_sign
        else:
            m_short = is_rec_short_sign
            m_long = is_rec_long_sign
        slope_1d_arrs[scol] = np.where(m_short, base_s, np.nan)
        slope_7d_arrs[scol] = np.where(m_long, base_s, np.nan)

    # 5. Compute global statistics with strictly positive fallbacks where appropriate
    def _safe_global_mean(arr: np.ndarray, default_val: float) -> float:
        fin = arr[np.isfinite(arr)]
        if len(fin) == 0:
            return float(default_val)
        return float(np.clip(np.mean(fin), 0.0, 2160.0))

    # For global_mean (used when pack_time is all-NaT), fall back to accept_time or 48.0 > 0
    if "pack_time" in dur_map and np.isfinite(dur_map["pack_time"]).any():
        global_mean = _safe_global_mean(dur_map["pack_time"], 48.0)
    elif "accept_time" in dur_map and np.isfinite(dur_map["accept_time"]).any():
        global_mean = max(1.0, _safe_global_mean(dur_map["accept_time"], 48.0))
    else:
        global_mean = 48.0

    global_stats: dict[str, float] = {}
    for scol, out_col, default_val in _CARRIER_STAGE_MEANS:
        arr = dur_map.get(scol, np.full(n_rows, np.nan))
        if scol == "pack_time" and not np.isfinite(arr).any():
            global_stats[out_col] = global_mean
        else:
            global_stats[out_col] = _safe_global_mean(arr, default_val)

    cs_arr = dur_map.get("collectsign_time", np.full(n_rows, np.nan))
    cs_fin = cs_arr[np.isfinite(cs_arr)]
    global_stats["hist_stage_collectsign_p90"] = (
        float(np.clip(np.percentile(cs_fin, 90.0), 0.0, 2160.0)) if len(cs_fin) > 0 else 260.0
    )
    global_stats["hist_stage_seg_wh_accept_mean"] = _safe_global_mean(seg_wh_accept, 80.0)
    global_stats["hist_stage_seg_accept_outsend_mean"] = _safe_global_mean(seg_accept_outsend, 24.0)
    global_stats["hist_stage_inv_rate"] = float(np.clip(np.mean(inv_rate_row), 0.0, 1.0))
    global_stats["hist_stage_pack_comp_rate"] = float(np.clip(np.mean(pack_comp), 0.0, 1.0))
    rec_fin = accept_rec14[np.isfinite(accept_rec14)]
    all_acc_mean = global_stats["hist_stage_accept_mean"]
    global_stats["hist_stage_accept_rec14d_ratio"] = (
        float(np.clip(np.mean(rec_fin) / max(all_acc_mean, 1.0), 0.1, 10.0))
        if len(rec_fin) > 0
        else 1.0
    )
    for scol, out_col in _SLOPE_STAGES:
        f1 = slope_1d_arrs[scol][np.isfinite(slope_1d_arrs[scol])]
        f7 = slope_7d_arrs[scol][np.isfinite(slope_7d_arrs[scol])]
        if len(f1) > 0 and len(f7) > 0:
            global_stats[out_col] = float(np.clip(np.mean(f1) / max(float(np.mean(f7)), 1.0), 0.25, 4.0))
        else:
            global_stats[out_col] = 1.0

    # 6. Build work DataFrame for vectorized groupby/agg
    work_dict: dict[str, Any] = {
        "lgs_company_nm": core_al["lgs_company_nm"].to_numpy(),
        "seg_wh_accept": seg_wh_accept,
        "seg_accept_outsend": seg_accept_outsend,
        "inv_rate": inv_rate_row,
        "pack_comp": pack_comp,
        "accept_rec14": accept_rec14,
    }
    for scol, out_col, _ in _CARRIER_STAGE_MEANS:
        work_dict[scol] = dur_map.get(scol, np.full(n_rows, np.nan))
    for scol, _ in _SLOPE_STAGES:
        work_dict[f"s1d_{scol}"] = slope_1d_arrs[scol]
        work_dict[f"s7d_{scol}"] = slope_7d_arrs[scol]

    work = pd.DataFrame(work_dict)

    agg_spec: dict[str, tuple[str, str]] = {
        "hist_stage_count": ("lgs_company_nm", "size"),
        "raw_seg_wh_accept": ("seg_wh_accept", "mean"),
        "cnt_seg_wh_accept": ("seg_wh_accept", "count"),
        "raw_seg_accept_outsend": ("seg_accept_outsend", "mean"),
        "cnt_seg_accept_outsend": ("seg_accept_outsend", "count"),
        "hist_stage_inv_rate": ("inv_rate", "mean"),
        "hist_stage_pack_comp_rate": ("pack_comp", "mean"),
        "raw_accept_rec14": ("accept_rec14", "mean"),
        "cnt_accept_rec14": ("accept_rec14", "count"),
    }
    for scol, out_col, _ in _CARRIER_STAGE_MEANS:
        agg_spec[f"raw_{out_col}"] = (scol, "mean")
        agg_spec[f"cnt_{out_col}"] = (scol, "count")
    for scol, _ in _SLOPE_STAGES:
        agg_spec[f"raw_s1d_{scol}"] = (f"s1d_{scol}", "mean")
        agg_spec[f"cnt_s1d_{scol}"] = (f"s1d_{scol}", "count")
        agg_spec[f"raw_s7d_{scol}"] = (f"s7d_{scol}", "mean")
        agg_spec[f"cnt_s7d_{scol}"] = (f"s7d_{scol}", "count")

    grp = work.groupby("lgs_company_nm", sort=True, as_index=False).agg(**agg_spec)

    # Compute collectsign p90 per carrier without slow Python apply
    p90_vals: list[float] = []
    cs_series = work["collectsign_time"].to_numpy()
    carr_vals = work["lgs_company_nm"].to_numpy()
    for c_key in grp["lgs_company_nm"].to_numpy():
        sub = cs_series[(carr_vals == c_key) & np.isfinite(cs_series)]
        if len(sub) > 0:
            raw_p90 = float(np.percentile(sub, 90.0))
            cnt_p90 = float(len(sub))
            shrunk_p90 = (cnt_p90 * raw_p90 + smooth_alpha * global_stats["hist_stage_collectsign_p90"]) / (
                cnt_p90 + smooth_alpha
            )
            p90_vals.append(float(np.clip(shrunk_p90, 0.0, 2160.0)))
        else:
            p90_vals.append(global_stats["hist_stage_collectsign_p90"])

    carrier_out = pd.DataFrame(
        {
            "lgs_company_nm": grp["lgs_company_nm"],
            "hist_stage_count": grp["hist_stage_count"].astype(np.int64),
        }
    )
    for _, out_col, _ in _CARRIER_STAGE_MEANS:
        carrier_out[out_col] = _shrink_mean(
            grp[f"raw_{out_col}"],
            grp[f"cnt_{out_col}"],
            global_stats[out_col],
            smooth_alpha,
        )
    carrier_out["hist_stage_collectsign_p90"] = np.asarray(p90_vals, dtype=np.float64)
    carrier_out["hist_stage_seg_wh_accept_mean"] = _shrink_mean(
        grp["raw_seg_wh_accept"],
        grp["cnt_seg_wh_accept"],
        global_stats["hist_stage_seg_wh_accept_mean"],
        smooth_alpha,
    )
    carrier_out["hist_stage_seg_accept_outsend_mean"] = _shrink_mean(
        grp["raw_seg_accept_outsend"],
        grp["cnt_seg_accept_outsend"],
        global_stats["hist_stage_seg_accept_outsend_mean"],
        smooth_alpha,
    )
    carrier_out["hist_stage_inv_rate"] = np.clip(
        grp["hist_stage_inv_rate"].fillna(0.0).to_numpy(dtype=np.float64), 0.0, 1.0
    )
    carrier_out["hist_stage_pack_comp_rate"] = np.clip(
        grp["hist_stage_pack_comp_rate"].fillna(0.0).to_numpy(dtype=np.float64), 0.0, 1.0
    )
    rec_shrunk = _shrink_mean(
        grp["raw_accept_rec14"],
        grp["cnt_accept_rec14"],
        carrier_out["hist_stage_accept_mean"],
        smooth_alpha,
    )
    ratio = rec_shrunk.to_numpy(dtype=np.float64) / np.maximum(
        carrier_out["hist_stage_accept_mean"].to_numpy(dtype=np.float64), 1.0
    )
    carrier_out["hist_stage_accept_rec14d_ratio"] = np.clip(ratio, 0.1, 10.0)

    _scol_to_mean = {scol: out_col for scol, out_col, _ in _CARRIER_STAGE_MEANS}
    for scol, out_col in _SLOPE_STAGES:
        mean_col = _scol_to_mean[scol]
        s7_shrunk = _shrink_mean(
            grp[f"raw_s7d_{scol}"],
            grp[f"cnt_s7d_{scol}"],
            carrier_out[mean_col],
            smooth_alpha,
        )
        s1_shrunk = _shrink_mean(
            grp[f"raw_s1d_{scol}"],
            grp[f"cnt_s1d_{scol}"],
            s7_shrunk,
            max(10.0, 0.75 * smooth_alpha),
        )
        slope_r = s1_shrunk.to_numpy(dtype=np.float64) / np.maximum(
            s7_shrunk.to_numpy(dtype=np.float64), 1.0
        )
        carrier_out[out_col] = np.clip(slope_r, 0.25, 4.0)

    # 7. Sub-group historical aggregates (shrunk toward carrier_out)
    carrier_lookup = carrier_out.set_index("lgs_company_nm")

    def _agg_sub(key_col: str, prefix: str, include_pack: bool = False) -> pd.DataFrame:
        if key_col not in core_al.columns:
            cols = ["lgs_company_nm", key_col, f"{prefix}_count"]
            if include_pack:
                cols.append(f"{prefix}_pack_mean")
            cols.extend([f"{prefix}_accept_mean", f"{prefix}_outsend_mean"])
            return pd.DataFrame(columns=cols)

        sub_dict: dict[str, Any] = {
            "lgs_company_nm": core_al["lgs_company_nm"].to_numpy(),
            key_col: core_al[key_col].to_numpy(),
            "accept_time": work["accept_time"].to_numpy(),
            "outsend_time": work["outsend_time"].to_numpy(),
        }
        sub_agg: dict[str, tuple[str, str]] = {
            f"{prefix}_count": ("lgs_company_nm", "size"),
            "raw_accept": ("accept_time", "mean"),
            "cnt_accept": ("accept_time", "count"),
            "raw_outsend": ("outsend_time", "mean"),
            "cnt_outsend": ("outsend_time", "count"),
        }
        if include_pack:
            sub_dict["pack_time"] = work["pack_time"].to_numpy()
            sub_agg["raw_pack"] = ("pack_time", "mean")
            sub_agg["cnt_pack"] = ("pack_time", "count")

        sdf = pd.DataFrame(sub_dict).groupby(["lgs_company_nm", key_col], sort=True, as_index=False).agg(**sub_agg)
        c_keys = sdf["lgs_company_nm"]
        out_df = pd.DataFrame(
            {
                "lgs_company_nm": c_keys,
                key_col: sdf[key_col],
                f"{prefix}_count": sdf[f"{prefix}_count"].astype(np.int64),
            }
        )
        if include_pack:
            p_prior = c_keys.map(carrier_lookup["hist_stage_pack_mean"]).fillna(global_stats["hist_stage_pack_mean"])
            out_df[f"{prefix}_pack_mean"] = _shrink_mean(sdf["raw_pack"], sdf["cnt_pack"], p_prior, smooth_alpha)
        a_prior = c_keys.map(carrier_lookup["hist_stage_accept_mean"]).fillna(global_stats["hist_stage_accept_mean"])
        o_prior = c_keys.map(carrier_lookup["hist_stage_outsend_mean"]).fillna(global_stats["hist_stage_outsend_mean"])
        out_df[f"{prefix}_accept_mean"] = _shrink_mean(sdf["raw_accept"], sdf["cnt_accept"], a_prior, smooth_alpha)
        out_df[f"{prefix}_outsend_mean"] = _shrink_mean(sdf["raw_outsend"], sdf["cnt_outsend"], o_prior, smooth_alpha)
        return out_df

    carrier_wh_stats = _agg_sub("stk_cate_tp_nm", "hist_cwh", include_pack=True)
    carrier_chnl_stats = _agg_sub("shpp_chnl", "hist_cchnl", include_pack=False)
    carrier_mode_stats = _agg_sub("mode_category", "hist_cmode", include_pack=False)

    return {
        "carrier_stats": carrier_out,
        "carrier_wh_stats": carrier_wh_stats,
        "carrier_chnl_stats": carrier_chnl_stats,
        "carrier_mode_stats": carrier_mode_stats,
        "global_mean": float(global_mean),
        "global_stats": global_stats,
    }
