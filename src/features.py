from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src import censoring, config, stage_stats
from src.cv_split import (
    FORBIDDEN_FEATURE_COLS,
    assert_no_stage_features,
    filter_train_by_cutoff,
    get_val_slice,
)
from src.data_prep import (
    CAT_COLS_17,
    FIRST_VALID_ID,
    MISSING_ID,
    POST_COL,
    UNK_ID,
    _encode_post_array,
    decode_column,
    load_category_maps,
    load_shpp_post_no_bytes,
)

EXPECTS_INT32_SCHEMA: bool = True

_EPOCH = pd.Timestamp("2026-01-01 00:00:00")
_AUG31_START = pd.Timestamp("2026-08-31 00:00:00")
_AUG31_END = pd.Timestamp("2026-09-01 00:00:00")

_ID_COLS_SPEC: tuple[tuple[str, str], ...] = (
    ("lgs_company_nm", "carrier_id"),
    ("stk_cate_tp_nm", "wh_id"),
    ("shpp_prvn_nm", "prvn_id"),
    ("shpp_chnl", "chnl_id"),
    ("shpp_city_nm", "city_id"),
    ("mode_category", "mode_id"),
    ("business_tp", "biz_id"),
    ("operation_type", "op_id"),
    ("route_cat", "route_id"),
    ("combine_flag", "combine_flag_id"),
    ("combine_type", "combine_type_id"),
    ("start_airport_cd", "start_air_id"),
    ("end_airport_cd", "end_air_id"),
    ("sale_area", "sale_area_id"),
    ("send_country_nm", "send_country_id"),
    ("shpp_country_nm", "country_id"),
    ("pay_mthd", "pay_mthd_id"),
    (POST_COL, "post_id"),
)


def _sp_get(split_spec: Any, key: str) -> Any:
    if isinstance(split_spec, dict):
        return split_spec[key]
    return getattr(split_spec, key)


def _encode_pair_ids(
    tr_s: pd.Series | None,
    ev_s: pd.Series | None,
    is_int_encoded: bool,
    raw_col: str = "",
    cat_maps: dict[str, Any] | None = None,
    post_bytes: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    n_tr = len(tr_s) if tr_s is not None else 0
    n_ev = len(ev_s) if ev_s is not None else 0
    if tr_s is None:
        return (
            np.full(n_tr, MISSING_ID, dtype=np.int32),
            np.full(n_ev, MISSING_ID, dtype=np.int32),
        )
    if is_int_encoded and pd.api.types.is_integer_dtype(tr_s):
        tr_arr = tr_s.to_numpy(dtype=np.int32, copy=False)
        if ev_s is None:
            ev_arr = np.empty(0, dtype=np.int32)
        elif pd.api.types.is_integer_dtype(ev_s):
            ev_arr = ev_s.to_numpy(dtype=np.int32, copy=False)
        elif cat_maps is not None and raw_col in cat_maps.get("columns", {}):
            mapping = cat_maps["columns"][raw_col]
            is_miss = ev_s.isna().to_numpy() | (ev_s.astype(str).to_numpy() == "")
            enc = ev_s.astype(str).map(mapping).fillna(UNK_ID).to_numpy(dtype=np.int32)
            ev_arr = np.where(is_miss, MISSING_ID, enc).astype(np.int32)
        elif raw_col == POST_COL and post_bytes is not None:
            ev_arr = _encode_post_array(ev_s, post_bytes)
        else:
            is_miss = ev_s.isna().to_numpy() | (ev_s.astype(str).to_numpy() == "")
            ev_arr = np.where(is_miss, MISSING_ID, UNK_ID).astype(np.int32)
        return tr_arr, ev_arr

    # Raw string/object fallback: fit vocabulary strictly on tr_s
    tr_raw = tr_s.astype(object)
    tr_miss = tr_s.isna().to_numpy() | (tr_raw.astype(str).to_numpy() == "")
    tr_vals = tr_raw.astype(str).to_numpy()
    valid_vals = sorted({v for v, m in zip(tr_vals, tr_miss) if not m and v not in {"<UNK>", "<MISSING>"}})
    mapping = {v: idx for idx, v in enumerate(valid_vals, start=FIRST_VALID_ID)}

    tr_out = np.where(
        tr_miss,
        MISSING_ID,
        pd.Series(tr_vals).map(mapping).fillna(UNK_ID).to_numpy(dtype=np.int32),
    ).astype(np.int32)

    if ev_s is None:
        return tr_out, np.empty(0, dtype=np.int32)
    ev_raw = ev_s.astype(object)
    ev_miss = ev_s.isna().to_numpy() | (ev_raw.astype(str).to_numpy() == "")
    ev_vals = ev_raw.astype(str).to_numpy()
    ev_out = np.where(
        ev_miss,
        MISSING_ID,
        pd.Series(ev_vals).map(mapping).fillna(UNK_ID).to_numpy(dtype=np.int32),
    ).astype(np.int32)
    return tr_out, ev_out


def _prepare_ids_and_meta(
    tr_df: pd.DataFrame,
    ev_df: pd.DataFrame,
    cfg: Any,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], pd.DataFrame, pd.DataFrame]:
    is_int_encoded = pd.api.types.is_integer_dtype(tr_df["lgs_company_nm"])
    is_ev_int = pd.api.types.is_integer_dtype(ev_df["lgs_company_nm"]) if "lgs_company_nm" in ev_df.columns else is_int_encoded
    cat_maps: dict[str, Any] | None = None
    post_bytes: np.ndarray | None = None
    if is_int_encoded:
        cat_maps_path = Path(getattr(cfg, "CATEGORY_MAPS_PATH", config.CATEGORY_MAPS_PATH))
        if cat_maps_path.exists():
            cat_maps = load_category_maps(cat_maps_path.parent)
            if not is_ev_int and (cat_maps_path.parent / "shpp_post_no_map.parquet").exists():
                post_bytes = load_shpp_post_no_bytes(cat_maps_path.parent)

    tr_ids: dict[str, np.ndarray] = {}
    ev_ids: dict[str, np.ndarray] = {}
    for raw_col, feat_col in _ID_COLS_SPEC:
        tr_col = tr_df[raw_col] if raw_col in tr_df.columns else None
        ev_col = ev_df[raw_col] if raw_col in ev_df.columns else None
        tr_arr, ev_arr = _encode_pair_ids(
            tr_col,
            ev_col,
            is_int_encoded=is_int_encoded,
            raw_col=raw_col,
            cat_maps=cat_maps,
            post_bytes=post_bytes,
        )
        tr_ids[feat_col] = tr_arr
        ev_ids[feat_col] = ev_arr

    if is_int_encoded and cat_maps is not None:
        tr_carrier_str = np.asarray(decode_column(tr_df["lgs_company_nm"], "lgs_company_nm", cat_maps), dtype=object)
        if is_ev_int:
            ev_carrier_str = np.asarray(decode_column(ev_df["lgs_company_nm"], "lgs_company_nm", cat_maps), dtype=object)
        else:
            ev_carrier_str = ev_df["lgs_company_nm"].fillna("<MISSING>").astype(str).to_numpy()
    else:
        tr_carrier_str = tr_df["lgs_company_nm"].astype(str).to_numpy()
        ev_carrier_str = ev_df["lgs_company_nm"].astype(str).to_numpy()

    meta_tr = pd.DataFrame(
        {
            "pkg_no": tr_df["pkg_no"].astype(str).to_numpy(),
            "lgs_company_nm": tr_carrier_str,
            "pay_time": pd.to_datetime(tr_df["pay_time"]).to_numpy(),
            "issue_time": pd.to_datetime(tr_df["issue_time"]).to_numpy(),
        }
    )
    meta_ev = pd.DataFrame(
        {
            "pkg_no": ev_df["pkg_no"].astype(str).to_numpy(),
            "lgs_company_nm": ev_carrier_str,
            "pay_time": pd.to_datetime(ev_df["pay_time"]).to_numpy(),
            "issue_time": pd.to_datetime(ev_df["issue_time"]).to_numpy(),
        }
    )
    return tr_ids, ev_ids, meta_tr, meta_ev


def _build_base_features(
    df: pd.DataFrame,
    ids_map: dict[str, np.ndarray],
) -> pd.DataFrame:
    goods = np.clip(pd.to_numeric(df["pkg_goods_cnt"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64), 1.0, 1e6)
    weight = np.clip(pd.to_numeric(df["weight"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64), 0.0, 1e9)
    weight_per_item = weight / np.maximum(goods, 1.0)

    pay_dt = pd.to_datetime(df["pay_time"])
    issue_dt = pd.to_datetime(df["issue_time"])
    raw_lag_h = (issue_dt - pay_dt).dt.total_seconds().to_numpy(dtype=np.float64) / 3600.0
    raw_lag_h = np.where(np.isfinite(raw_lag_h), raw_lag_h, 0.0)
    issue_lag_h = np.clip(raw_lag_h, 0.0, 720.0)
    is_zero_neg_lag = (raw_lag_h <= 0.0).astype(np.float32)

    pay_hour = pay_dt.dt.hour.to_numpy(dtype=np.float64)
    pay_dow = pay_dt.dt.dayofweek.to_numpy(dtype=np.float64)
    issue_hour = issue_dt.dt.hour.to_numpy(dtype=np.float64)
    issue_dow = issue_dt.dt.dayofweek.to_numpy(dtype=np.float64)

    is_aug31 = ((pay_dt >= _AUG31_START) & (pay_dt < _AUG31_END)).to_numpy(dtype=bool)
    is_aug31_pm = (is_aug31 & (pay_hour >= 12.0)).astype(np.float32)

    cols: dict[str, Any] = {
        "pkg_goods_cnt_clamped": goods.astype(np.float32),
        "log_goods_cnt": np.log1p(goods).astype(np.float32),
        "weight_clamped": weight.astype(np.float32),
        "log_weight": np.log1p(weight).astype(np.float32),
        "weight_per_item": weight_per_item.astype(np.float32),
        "log_weight_per_item": np.log1p(weight_per_item).astype(np.float32),
        "issue_lag_hours": issue_lag_h.astype(np.float32),
        "log_issue_lag": np.log1p(issue_lag_h).astype(np.float32),
        "is_zero_or_neg_issue_lag": is_zero_neg_lag,
        "pay_hour": pay_hour.astype(np.float32),
        "pay_hour_sin": np.sin(2.0 * np.pi * pay_hour / 24.0).astype(np.float32),
        "pay_hour_cos": np.cos(2.0 * np.pi * pay_hour / 24.0).astype(np.float32),
        "pay_dayofweek": pay_dow.astype(np.float32),
        "pay_is_weekend": (pay_dow >= 5.0).astype(np.float32),
        "issue_hour": issue_hour.astype(np.float32),
        "issue_dayofweek": issue_dow.astype(np.float32),
        "is_aug31_anomaly": is_aug31.astype(np.float32),
        "is_aug31_afternoon": is_aug31_pm,
        "is_combine_missing": (ids_map["combine_type_id"] == MISSING_ID).astype(np.float32),
        "is_airport_missing": (
            (ids_map["start_air_id"] == MISSING_ID) | (ids_map["end_air_id"] == MISSING_ID)
        ).astype(np.float32),
        "is_route_missing": (ids_map["route_id"] == MISSING_ID).astype(np.float32),
        "is_send_country_missing": (ids_map["send_country_id"] == MISSING_ID).astype(np.float32),
        "is_post_unk": (ids_map["post_id"] == UNK_ID).astype(np.float32),
        "is_city_unk": (ids_map["city_id"] == UNK_ID).astype(np.float32),
        "is_chnl_unk": (ids_map["chnl_id"] == UNK_ID).astype(np.float32),
    }

    # Include compact int32 ID columns (keep city_id/post_id out of high-card categorical splits by naming or using OOF TE)
    for feat_col in (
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
    ):
        cols[feat_col] = ids_map[feat_col].astype(np.int32)

    return pd.DataFrame(cols)


def _prior_window_counts(
    hrs_all: np.ndarray,
    hrs_query: np.ndarray,
    windows: tuple[int, ...],
) -> dict[int, np.ndarray]:
    if len(hrs_all) == 0:
        return {w: np.zeros(len(hrs_query), dtype=np.float32) for w in windows}
    u_hr, inv = np.unique(hrs_all, return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    cum = np.concatenate([[0.0], np.cumsum(cnt)])
    hi = np.searchsorted(u_hr, hrs_query, side="left")
    hi_vals = cum[hi]
    res: dict[int, np.ndarray] = {}
    for w in windows:
        lo = np.searchsorted(u_hr, hrs_query - w, side="left")
        res[w] = (hi_vals - cum[lo]).astype(np.float32)
    return res


def _estimate_steady_hourly_rate(hrs_tr: np.ndarray, t_cut_hr: int | None) -> float:
    """Estimate uncensored steady-state hourly arrival rate strictly from pre-censored tr_df hours."""
    if len(hrs_tr) == 0 or t_cut_hr is None:
        return 0.0
    m_ss = (hrs_tr >= (t_cut_hr - 21 * 24)) & (hrs_tr < (t_cut_hr - 10 * 24))
    if int(np.sum(m_ss)) >= 10:
        sub = hrs_tr[m_ss]
        span = max(24.0, float(int(sub.max()) - int(sub.min()) + 1))
        return float(len(sub)) / span
    m_pre = hrs_tr < (t_cut_hr - 7 * 24)
    if int(np.sum(m_pre)) >= 10:
        sub = hrs_tr[m_pre]
        span = max(24.0, float(int(sub.max()) - int(sub.min()) + 1))
        return float(len(sub)) / span
    return 0.0


def _prior_window_counts_split(
    hrs_tr: np.ndarray,
    hrs_ev: np.ndarray,
    windows: tuple[int, ...],
    *,
    tr_is_censored: bool,
    t_cut_hr: int | None,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    """Compute strictly prior-hour (<= h - 1) counts with censoring-cliff debiasing on OOF folds."""
    n_tr = len(hrs_tr)
    n_ev = len(hrs_ev)
    if not tr_is_censored or t_cut_hr is None:
        hrs_all = np.concatenate([hrs_tr, hrs_ev])
        both = _prior_window_counts(hrs_all, hrs_all, windows)
        return {w: both[w][:n_tr] for w in windows}, {w: both[w][n_tr:] for w in windows}

    rate_ss = _estimate_steady_hourly_rate(hrs_tr, t_cut_hr)
    tr_cnts = _prior_window_counts(hrs_tr, hrs_tr, windows)
    if rate_ss > 0.0 and n_tr > 0:
        tail_mask = hrs_tr >= (t_cut_hr - 9 * 24)
        if bool(np.any(tail_mask)):
            for w in windows:
                floor_v = np.float32(float(w) * rate_ss)
                tr_cnts[w] = np.where(tail_mask, np.maximum(tr_cnts[w], floor_v), tr_cnts[w]).astype(np.float32)

    if n_ev == 0:
        return tr_cnts, {w: np.empty(0, dtype=np.float32) for w in windows}

    if rate_ss > 0.0:
        ev_cnts = _prior_window_counts(hrs_ev, hrs_ev, windows)
        ev_start_hr = int(np.min(hrs_ev))
        dt_from_start = np.maximum(0, hrs_ev - ev_start_hr).astype(np.float64)
        for w in windows:
            dt_pre = np.maximum(0.0, float(w) - dt_from_start)
            ev_cnts[w] = (ev_cnts[w].astype(np.float64) + dt_pre * rate_ss).astype(np.float32)
        return tr_cnts, ev_cnts

    hrs_all = np.concatenate([hrs_tr, hrs_ev])
    ev_raw = _prior_window_counts(hrs_all, hrs_ev, windows)
    return tr_cnts, ev_raw


def _compute_causal_congestion(
    tr_pay: pd.Series,
    ev_pay: pd.Series,
    tr_ids: dict[str, np.ndarray],
    ev_ids: dict[str, np.ndarray],
    *,
    tr_is_censored: bool = True,
    t_cut: pd.Timestamp | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Compute strictly prior-hour (<= h - 1) 12h/24h/48h/72h congestion & backlog rates without censoring cliffs."""
    hr_tr = ((pd.to_datetime(tr_pay) - _EPOCH) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)
    hr_ev = ((pd.to_datetime(ev_pay) - _EPOCH) // pd.Timedelta(hours=1)).to_numpy(dtype=np.int64)
    n_tr = len(hr_tr)
    n_ev = len(hr_ev)
    t_cut_ts = pd.Timestamp(t_cut) if t_cut is not None else pd.NaT
    t_cut_hr = int((t_cut_ts - _EPOCH) // pd.Timedelta(hours=1)) if pd.notna(t_cut_ts) else None

    g_tr, g_ev = _prior_window_counts_split(
        hr_tr, hr_ev, (1, 6, 12, 24, 48, 72), tr_is_censored=tr_is_censored, t_cut_hr=t_cut_hr
    )

    def _group_windows(
        grp_tr: np.ndarray, grp_ev: np.ndarray, windows: tuple[int, ...]
    ) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
        res_tr = {w: np.zeros(n_tr, dtype=np.float32) for w in windows}
        res_ev = {w: np.zeros(n_ev, dtype=np.float32) for w in windows}
        grp_all = np.concatenate([grp_tr, grp_ev])
        n_tot = len(grp_all)
        if n_tot == 0:
            return res_tr, res_ev
        is_ev_all = np.zeros(n_tot, dtype=bool)
        is_ev_all[n_tr:] = True
        hr_all = np.concatenate([hr_tr, hr_ev])
        order = np.argsort(grp_all, kind="mergesort")
        g_sorted = grp_all[order]
        h_sorted = hr_all[order]
        ev_sorted = is_ev_all[order]
        change = np.flatnonzero(g_sorted[1:] != g_sorted[:-1]) + 1
        starts = np.concatenate([[0], change])
        ends = np.concatenate([change, [n_tot]])
        for s, e in zip(starts, ends):
            idx_orig = order[s:e]
            sub_h = h_sorted[s:e]
            sub_ev = ev_sorted[s:e]
            m_tr_s = ~sub_ev
            sub_tr_c, sub_ev_c = _prior_window_counts_split(
                sub_h[m_tr_s], sub_h[sub_ev], windows, tr_is_censored=tr_is_censored, t_cut_hr=t_cut_hr
            )
            tr_idx = idx_orig[m_tr_s]
            ev_idx = idx_orig[sub_ev] - n_tr
            for w in windows:
                if len(tr_idx) > 0:
                    res_tr[w][tr_idx] = sub_tr_c[w]
                if len(ev_idx) > 0:
                    res_ev[w][ev_idx] = sub_ev_c[w]
        return res_tr, res_ev

    def _backlog_rate(short_v: np.ndarray, long_v: np.ndarray, scale: float) -> np.ndarray:
        denom = np.maximum(long_v / scale, 1.0)
        return np.clip(short_v / denom, 0.0, 10.0).astype(np.float32)

    c_tr = tr_ids["carrier_id"].astype(np.int64)
    c_ev = ev_ids["carrier_id"].astype(np.int64)
    wh_tr = tr_ids["wh_id"].astype(np.int64)
    wh_ev = ev_ids["wh_id"].astype(np.int64)
    rt_tr = tr_ids["route_id"].astype(np.int64)
    rt_ev = ev_ids["route_id"].astype(np.int64)
    sa_tr = tr_ids["start_air_id"].astype(np.int64)
    sa_ev = ev_ids["start_air_id"].astype(np.int64)
    ea_tr = tr_ids["end_air_id"].astype(np.int64)
    ea_ev = ev_ids["end_air_id"].astype(np.int64)

    c_w_tr, c_w_ev = _group_windows(c_tr, c_ev, (12, 24, 48, 72))
    wh_w_tr, wh_w_ev = _group_windows(wh_tr, wh_ev, (24, 72))

    k_cwh_tr, k_cwh_ev = _pack2_pair(c_tr, wh_tr, c_ev, wh_ev)
    cwh_w_tr, cwh_w_ev = _group_windows(k_cwh_tr, k_cwh_ev, (12, 24, 48, 72))

    k_crt_tr, k_crt_ev = _pack2_pair(c_tr, rt_tr, c_ev, rt_ev)
    crt_w_tr, crt_w_ev = _group_windows(k_crt_tr, k_crt_ev, (24, 72))

    k_cport_tr, k_cport_ev = _pack3_pair(c_tr, sa_tr, ea_tr, c_ev, sa_ev, ea_ev)
    cport_w_tr, cport_w_ev = _group_windows(k_cport_tr, k_cport_ev, (24, 72))

    def _assemble(g_c: dict[int, np.ndarray], c_w: dict[int, np.ndarray], wh_w: dict[int, np.ndarray],
                  cwh_w: dict[int, np.ndarray], crt_w: dict[int, np.ndarray], cport_w: dict[int, np.ndarray]) -> dict[str, np.ndarray]:
        g24 = g_c[24]
        return {
            "causal_global_prev1h_vol": g_c[1],
            "causal_global_prev6h_vol": g_c[6],
            "causal_global_prev24h_vol": g24,
            "causal_global_backlog_24_72": _backlog_rate(g24, g_c[72], 3.0),
            "causal_carrier_prev12h_vol": c_w[12],
            "causal_carrier_prev24h_vol": c_w[24],
            "causal_carrier_prev48h_vol": c_w[48],
            "causal_carrier_prev72h_vol": c_w[72],
            "causal_carrier_surge_12_48": _backlog_rate(c_w[12], c_w[48], 4.0),
            "causal_carrier_backlog_24_72": _backlog_rate(c_w[24], c_w[72], 3.0),
            "causal_wh_prev24h_vol": wh_w[24],
            "causal_wh_backlog_24_72": _backlog_rate(wh_w[24], wh_w[72], 3.0),
            "causal_cwh_prev12h_vol": cwh_w[12],
            "causal_cwh_prev24h_vol": cwh_w[24],
            "causal_cwh_prev48h_vol": cwh_w[48],
            "causal_cwh_prev72h_vol": cwh_w[72],
            "causal_cwh_surge_12_48": _backlog_rate(cwh_w[12], cwh_w[48], 4.0),
            "causal_cwh_backlog_24_72": _backlog_rate(cwh_w[24], cwh_w[72], 3.0),
            "causal_croute_prev24h_vol": crt_w[24],
            "causal_croute_backlog_24_72": _backlog_rate(crt_w[24], crt_w[72], 3.0),
            "causal_cport_prev24h_vol": cport_w[24],
            "causal_cport_backlog_24_72": _backlog_rate(cport_w[24], cport_w[72], 3.0),
            "causal_carrier_share_prev24h": (c_w[24] / np.maximum(g24, 1.0)).astype(np.float32),
        }

    return _assemble(g_tr, c_w_tr, wh_w_tr, cwh_w_tr, crt_w_tr, cport_w_tr), _assemble(
        g_ev, c_w_ev, wh_w_ev, cwh_w_ev, crt_w_ev, cport_w_ev
    )


def _pack2(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a64 = np.asarray(a, dtype=np.int64)
    b64 = np.asarray(b, dtype=np.int64)
    if len(a64) == 0:
        return np.empty(0, dtype=np.int64)
    if (
        int(a64.min()) >= 0
        and int(b64.min()) >= 0
        and int(a64.max()) < (1 << 31)
        and int(b64.max()) < (1 << 32)
    ):
        return (a64 << 32) | b64
    out = np.empty(len(a64), dtype=[("a", np.int64), ("b", np.int64)])
    out["a"] = a64
    out["b"] = b64
    return out


def _pack3(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    a64 = np.asarray(a, dtype=np.int64)
    b64 = np.asarray(b, dtype=np.int64)
    c64 = np.asarray(c, dtype=np.int64)
    if len(a64) == 0:
        return np.empty(0, dtype=np.int64)
    if (
        int(a64.min()) >= 0
        and int(b64.min()) >= 0
        and int(c64.min()) >= 0
        and int(a64.max()) < (1 << 20)
        and int(b64.max()) < (1 << 21)
        and int(c64.max()) < (1 << 21)
    ):
        return (a64 << 42) | (b64 << 21) | c64
    out = np.empty(len(a64), dtype=[("a", np.int64), ("b", np.int64), ("c", np.int64)])
    out["a"] = a64
    out["b"] = b64
    out["c"] = c64
    return out


def _pack2_pair(
    a_tr: np.ndarray,
    b_tr: np.ndarray,
    a_ev: np.ndarray,
    b_ev: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    k_tr = _pack2(a_tr, b_tr)
    k_ev = _pack2(a_ev, b_ev)
    if k_tr.dtype == k_ev.dtype:
        return k_tr, k_ev
    dt = np.dtype([("a", np.int64), ("b", np.int64)])
    out_tr = np.empty(len(a_tr), dtype=dt)
    out_tr["a"], out_tr["b"] = np.asarray(a_tr, dtype=np.int64), np.asarray(b_tr, dtype=np.int64)
    out_ev = np.empty(len(a_ev), dtype=dt)
    out_ev["a"], out_ev["b"] = np.asarray(a_ev, dtype=np.int64), np.asarray(b_ev, dtype=np.int64)
    return out_tr, out_ev


def _pack3_pair(
    a_tr: np.ndarray,
    b_tr: np.ndarray,
    c_tr: np.ndarray,
    a_ev: np.ndarray,
    b_ev: np.ndarray,
    c_ev: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    k_tr = _pack3(a_tr, b_tr, c_tr)
    k_ev = _pack3(a_ev, b_ev, c_ev)
    if k_tr.dtype == k_ev.dtype:
        return k_tr, k_ev
    dt = np.dtype([("a", np.int64), ("b", np.int64), ("c", np.int64)])
    out_tr = np.empty(len(a_tr), dtype=dt)
    out_tr["a"], out_tr["b"], out_tr["c"] = (
        np.asarray(a_tr, dtype=np.int64),
        np.asarray(b_tr, dtype=np.int64),
        np.asarray(c_tr, dtype=np.int64),
    )
    out_ev = np.empty(len(a_ev), dtype=dt)
    out_ev["a"], out_ev["b"], out_ev["c"] = (
        np.asarray(a_ev, dtype=np.int64),
        np.asarray(b_ev, dtype=np.int64),
        np.asarray(c_ev, dtype=np.int64),
    )
    return out_tr, out_ev


def _oof_global_mean(
    y: np.ndarray,
    w: np.ndarray,
    fold_ids: np.ndarray,
    n_folds: int,
    fallback: float,
) -> tuple[np.ndarray, np.ndarray]:
    tot_w = float(np.sum(w))
    tot_wy = float(np.sum(w * y))
    ev_val = tot_wy / tot_w if tot_w > 0.0 else fallback
    tr_out = np.full(len(y), ev_val, dtype=np.float64)
    if n_folds >= 2:
        for f in range(n_folds):
            mf = fold_ids == f
            if not bool(mf.any()):
                continue
            oof_w = tot_w - float(np.sum(w[mf]))
            oof_wy = tot_wy - float(np.sum(w[mf] * y[mf]))
            tr_out[mf] = oof_wy / oof_w if oof_w > 0.0 else ev_val
    ev_out = np.full(1, ev_val, dtype=np.float64)
    return tr_out, ev_out


def _oof_te_mean(
    key_tr: np.ndarray,
    key_ev: np.ndarray,
    valid_tr: np.ndarray,
    valid_ev: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    prior_tr: np.ndarray,
    prior_ev: np.ndarray,
    alpha: float,
    fold_ids: np.ndarray,
    n_folds: int,
) -> tuple[np.ndarray, np.ndarray]:
    tr_out = prior_tr.astype(np.float64, copy=True)
    ev_out = prior_ev.astype(np.float64, copy=True)
    if not bool(valid_tr.any()):
        return tr_out, ev_out

    u_keys, inv_tr = np.unique(key_tr[valid_tr], return_inverse=True)
    g_cnt = len(u_keys)
    if g_cnt == 0:
        return tr_out, ev_out

    w_v = w_tr[valid_tr]
    wy_v = w_v * y_tr[valid_tr]
    f_v = fold_ids[valid_tr]
    tot_w = np.bincount(inv_tr, weights=w_v, minlength=g_cnt)
    tot_wy = np.bincount(inv_tr, weights=wy_v, minlength=g_cnt)
    valid_tr_idx = np.flatnonzero(valid_tr)

    if n_folds >= 2:
        for f in range(n_folds):
            mf = f_v == f
            if not bool(mf.any()):
                continue
            fw = np.bincount(inv_tr[mf], weights=w_v[mf], minlength=g_cnt)
            fwy = np.bincount(inv_tr[mf], weights=wy_v[mf], minlength=g_cnt)
            g_sub = inv_tr[mf]
            oof_w = tot_w[g_sub] - fw[g_sub]
            oof_wy = tot_wy[g_sub] - fwy[g_sub]
            idx_g = valid_tr_idx[mf]
            tr_out[idx_g] = (oof_wy + alpha * prior_tr[idx_g]) / np.maximum(oof_w + alpha, 1e-9)

    if bool(valid_ev.any()):
        ev_keys_v = key_ev[valid_ev]
        pos = np.searchsorted(u_keys, ev_keys_v)
        in_b = pos < g_cnt
        safe_pos = np.minimum(pos, g_cnt - 1)
        matched = in_b & (u_keys[safe_pos] == ev_keys_v)
        if bool(matched.any()):
            idx_ev = np.flatnonzero(valid_ev)[matched]
            g_ev = safe_pos[matched]
            ev_out[idx_ev] = (tot_wy[g_ev] + alpha * prior_ev[idx_ev]) / np.maximum(
                tot_w[g_ev] + alpha, 1e-9
            )
    return tr_out, ev_out


def _oof_te_std(
    key_tr: np.ndarray,
    key_ev: np.ndarray,
    valid_tr: np.ndarray,
    valid_ev: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    prior_std_tr: np.ndarray,
    prior_std_ev: np.ndarray,
    alpha: float,
    fold_ids: np.ndarray,
    n_folds: int,
) -> tuple[np.ndarray, np.ndarray]:
    prior_var_tr = np.square(np.maximum(prior_std_tr, 0.0))
    prior_var_ev = np.square(np.maximum(prior_std_ev, 0.0))
    y_sq = np.square(y_tr)
    m1_tr, m1_ev = _oof_te_mean(
        key_tr,
        key_ev,
        valid_tr,
        valid_ev,
        y_tr,
        w_tr,
        np.full_like(prior_std_tr, float(np.mean(y_tr)) if len(y_tr) else 170.0),
        np.full_like(prior_std_ev, float(np.mean(y_tr)) if len(y_tr) else 170.0),
        alpha=alpha,
        fold_ids=fold_ids,
        n_folds=n_folds,
    )
    m2_tr, m2_ev = _oof_te_mean(
        key_tr,
        key_ev,
        valid_tr,
        valid_ev,
        y_sq,
        w_tr,
        prior_var_tr + np.square(m1_tr),
        prior_var_ev + np.square(m1_ev),
        alpha=alpha,
        fold_ids=fold_ids,
        n_folds=n_folds,
    )
    std_tr = np.sqrt(np.clip(m2_tr - np.square(m1_tr), 0.0, 2160.0 * 2160.0))
    std_ev = np.sqrt(np.clip(m2_ev - np.square(m1_ev), 0.0, 2160.0 * 2160.0))
    return std_tr, std_ev


def _compute_hierarchical_oof_te(
    tr_ids: dict[str, np.ndarray],
    ev_ids: dict[str, np.ndarray],
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    tr_pay_time: pd.Series | np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    n_tr = len(y_tr)
    n_ev = len(ev_ids["carrier_id"])
    y_clean = np.clip(np.where(np.isfinite(y_tr), y_tr, 170.0), 0.0, 2159.99)
    y_gt240 = (y_clean > 240.0).astype(np.float64)
    y_gt312 = (y_clean > 312.0).astype(np.float64)
    n_folds = min(5, max(1, n_tr))
    if tr_pay_time is not None and n_tr > 0:
        # Five chronological blocks for blocked cross-fitting. Each block uses
        # all OTHER training blocks, not only earlier blocks; this is not an
        # online/expanding-window encoding. Outer validation labels never enter.
        pay_ns = pd.to_datetime(tr_pay_time).to_numpy(dtype="datetime64[ns]").astype(np.int64)
        pay_ord = np.argsort(pay_ns, kind="mergesort")
        fold_ids = np.empty(n_tr, dtype=np.int32)
        fold_ids[pay_ord] = ((np.arange(n_tr, dtype=np.int64) * n_folds) // n_tr).astype(np.int32)
    else:
        fold_ids = (np.arange(n_tr, dtype=np.int32) % n_folds)

    g_mean_tr, g_mean_ev1 = _oof_global_mean(y_clean, w_tr, fold_ids, n_folds, 170.0)
    g_mean_ev = np.full(n_ev, float(g_mean_ev1[0]), dtype=np.float64)

    g_p240_tr, g_p240_ev1 = _oof_global_mean(y_gt240, w_tr, fold_ids, n_folds, 0.12)
    g_p240_ev = np.full(n_ev, float(g_p240_ev1[0]), dtype=np.float64)

    g_p312_tr, g_p312_ev1 = _oof_global_mean(y_gt312, w_tr, fold_ids, n_folds, 0.04)
    g_p312_ev = np.full(n_ev, float(g_p312_ev1[0]), dtype=np.float64)

    tot_w = float(np.sum(w_tr)) if n_tr > 0 else 1.0
    g_var = max(0.0, float(np.sum(w_tr * np.square(y_clean - g_mean_ev1[0])) / max(tot_w, 1e-9)))
    g_std_val = float(np.sqrt(g_var)) if np.isfinite(g_var) else 50.0
    g_std_tr = np.full(n_tr, g_std_val, dtype=np.float64)
    g_std_ev = np.full(n_ev, g_std_val, dtype=np.float64)

    tr_c, ev_c = tr_ids["carrier_id"], ev_ids["carrier_id"]
    tr_wh, ev_wh = tr_ids["wh_id"], ev_ids["wh_id"]
    tr_chnl, ev_chnl = tr_ids["chnl_id"], ev_ids["chnl_id"]
    tr_prvn, ev_prvn = tr_ids["prvn_id"], ev_ids["prvn_id"]
    tr_city, ev_city = tr_ids["city_id"], ev_ids["city_id"]
    tr_post, ev_post = tr_ids["post_id"], ev_ids["post_id"]
    tr_mode, ev_mode = tr_ids["mode_id"], ev_ids["mode_id"]
    tr_biz, ev_biz = tr_ids["biz_id"], ev_ids["biz_id"]
    tr_op, ev_op = tr_ids["op_id"], ev_ids["op_id"]
    tr_sa, ev_sa = tr_ids["start_air_id"], ev_ids["start_air_id"]
    tr_ea, ev_ea = tr_ids["end_air_id"], ev_ids["end_air_id"]
    tr_rt, ev_rt = tr_ids["route_id"], ev_ids["route_id"]

    v_c_tr = tr_c >= FIRST_VALID_ID
    v_c_ev = ev_c >= FIRST_VALID_ID

    # Level 1: Carrier
    te_c_mean_tr, te_c_mean_ev = _oof_te_mean(
        tr_c, ev_c, v_c_tr, v_c_ev, y_clean, w_tr, g_mean_tr, g_mean_ev, 10.0, fold_ids, n_folds
    )
    te_c_std_tr, te_c_std_ev = _oof_te_std(
        tr_c, ev_c, v_c_tr, v_c_ev, y_clean, w_tr, g_std_tr, g_std_ev, 15.0, fold_ids, n_folds
    )
    te_c_p240_tr, te_c_p240_ev = _oof_te_mean(
        tr_c, ev_c, v_c_tr, v_c_ev, y_gt240, w_tr, g_p240_tr, g_p240_ev, 10.0, fold_ids, n_folds
    )
    te_c_p312_tr, te_c_p312_ev = _oof_te_mean(
        tr_c, ev_c, v_c_tr, v_c_ev, y_gt312, w_tr, g_p312_tr, g_p312_ev, 10.0, fold_ids, n_folds
    )

    # Carrier-independent warehouse/mode OOF TEs computed FIRST so unseen carrier x warehouse / mode pairs
    # (e.g., LSP_0001 switching WH_0002+MC_0001 -> WH_0005+MC_0003) inherit additive warehouse/mode shift!
    v_wh_tr = tr_wh >= FIRST_VALID_ID
    v_wh_ev = ev_wh >= FIRST_VALID_ID
    te_wh_mean_tr, te_wh_mean_ev = _oof_te_mean(
        tr_wh, ev_wh, v_wh_tr, v_wh_ev, y_clean, w_tr, g_mean_tr, g_mean_ev, 20.0, fold_ids, n_folds
    )
    v_mode_tr = tr_mode >= FIRST_VALID_ID
    v_mode_ev = ev_mode >= FIRST_VALID_ID
    te_mode_mean_tr, te_mode_mean_ev = _oof_te_mean(
        tr_mode, ev_mode, v_mode_tr, v_mode_ev, y_clean, w_tr, g_mean_tr, g_mean_ev, 20.0, fold_ids, n_folds
    )
    prior_whm_tr = 0.5 * (te_wh_mean_tr + te_mode_mean_tr)
    prior_whm_ev = 0.5 * (te_wh_mean_ev + te_mode_mean_ev)
    k_whm_tr, k_whm_ev = _pack2_pair(tr_wh, tr_mode, ev_wh, ev_mode)
    te_wh_mode_mean_tr, te_wh_mode_mean_ev = _oof_te_mean(
        k_whm_tr, k_whm_ev,
        v_wh_tr & v_mode_tr, v_wh_ev & v_mode_ev,
        y_clean, w_tr, prior_whm_tr, prior_whm_ev, 20.0, fold_ids, n_folds,
    )
    te_chnl_mean_tr, te_chnl_mean_ev = _oof_te_mean(
        tr_chnl, ev_chnl, tr_chnl >= FIRST_VALID_ID, ev_chnl >= FIRST_VALID_ID,
        y_clean, w_tr, te_wh_mode_mean_tr, te_wh_mode_mean_ev, 20.0, fold_ids, n_folds,
    )
    te_wh_p240_tr, te_wh_p240_ev = _oof_te_mean(
        tr_wh, ev_wh, v_wh_tr, v_wh_ev, y_gt240, w_tr, g_p240_tr, g_p240_ev, 20.0, fold_ids, n_folds
    )

    # Level 2: carrier x wh / mode / biz / op (additive EB warehouse/mode priors prevent shift inversion!)
    v_cwh_tr = v_c_tr & v_wh_tr
    v_cwh_ev = v_c_ev & v_wh_ev
    k_cwh_tr, k_cwh_ev = _pack2_pair(tr_c, tr_wh, ev_c, ev_wh)

    prior_cwh_tr = np.clip(te_c_mean_tr + (te_wh_mean_tr - g_mean_tr), 1.0, 2159.9)
    prior_cwh_ev = np.clip(te_c_mean_ev + (te_wh_mean_ev - g_mean_ev), 1.0, 2159.9)
    te_cwh_mean_tr, te_cwh_mean_ev = _oof_te_mean(
        k_cwh_tr, k_cwh_ev, v_cwh_tr, v_cwh_ev, y_clean, w_tr, prior_cwh_tr, prior_cwh_ev, 20.0, fold_ids, n_folds
    )
    te_cwh_std_tr, te_cwh_std_ev = _oof_te_std(
        k_cwh_tr, k_cwh_ev, v_cwh_tr, v_cwh_ev, y_clean, w_tr, te_c_std_tr, te_c_std_ev, 25.0, fold_ids, n_folds
    )
    prior_cwh_p240_tr = np.clip(0.5 * (te_c_p240_tr + te_wh_p240_tr), 0.0, 1.0)
    prior_cwh_p240_ev = np.clip(0.5 * (te_c_p240_ev + te_wh_p240_ev), 0.0, 1.0)
    te_cwh_p240_tr, te_cwh_p240_ev = _oof_te_mean(
        k_cwh_tr, k_cwh_ev, v_cwh_tr, v_cwh_ev, y_gt240, w_tr, prior_cwh_p240_tr, prior_cwh_p240_ev, 20.0, fold_ids, n_folds
    )

    k_cmode_tr, k_cmode_ev = _pack2_pair(tr_c, tr_mode, ev_c, ev_mode)
    prior_cmode_tr = np.clip(te_c_mean_tr + (te_mode_mean_tr - g_mean_tr), 1.0, 2159.9)
    prior_cmode_ev = np.clip(te_c_mean_ev + (te_mode_mean_ev - g_mean_ev), 1.0, 2159.9)
    te_cmode_mean_tr, te_cmode_mean_ev = _oof_te_mean(
        k_cmode_tr, k_cmode_ev,
        v_c_tr & v_mode_tr, v_c_ev & v_mode_ev,
        y_clean, w_tr, prior_cmode_tr, prior_cmode_ev, 15.0, fold_ids, n_folds,
    )
    k_cbiz_tr, k_cbiz_ev = _pack2_pair(tr_c, tr_biz, ev_c, ev_biz)
    te_cbiz_mean_tr, te_cbiz_mean_ev = _oof_te_mean(
        k_cbiz_tr, k_cbiz_ev,
        v_c_tr & (tr_biz >= FIRST_VALID_ID), v_c_ev & (ev_biz >= FIRST_VALID_ID),
        y_clean, w_tr, te_c_mean_tr, te_c_mean_ev, 15.0, fold_ids, n_folds,
    )
    k_cop_tr, k_cop_ev = _pack2_pair(tr_c, tr_op, ev_c, ev_op)
    te_cop_mean_tr, te_cop_mean_ev = _oof_te_mean(
        k_cop_tr, k_cop_ev,
        v_c_tr & (tr_op >= FIRST_VALID_ID), v_c_ev & (ev_op >= FIRST_VALID_ID),
        y_clean, w_tr, te_c_mean_tr, te_c_mean_ev, 15.0, fold_ids, n_folds,
    )

    # Channel hierarchy: carrier x wh x chnl -> carrier x chnl / carrier x wh -> carrier
    # Note: unseen CH_0051 / CH_0032 have chnl_id == UNK_ID (0) -> skip chnl level and inherit c_wh_mean!
    v_cchnl_tr = v_c_tr & (tr_chnl >= FIRST_VALID_ID)
    v_cchnl_ev = v_c_ev & (ev_chnl >= FIRST_VALID_ID)
    k_cchnl_tr, k_cchnl_ev = _pack2_pair(tr_c, tr_chnl, ev_c, ev_chnl)
    te_cchnl_mean_tr, te_cchnl_mean_ev = _oof_te_mean(
        k_cchnl_tr, k_cchnl_ev, v_cchnl_tr, v_cchnl_ev,
        y_clean, w_tr, te_c_mean_tr, te_c_mean_ev, 20.0, fold_ids, n_folds,
    )
    # Blend prior for c_wh_chnl: if chnl is valid use te_cchnl, else fall back to te_cwh (which encodes warehouse!)
    prior_cwhc_tr = np.where(tr_chnl >= FIRST_VALID_ID, te_cchnl_mean_tr, te_cwh_mean_tr)
    prior_cwhc_ev = np.where(ev_chnl >= FIRST_VALID_ID, te_cchnl_mean_ev, te_cwh_mean_ev)
    k_cwhc_tr, k_cwhc_ev = _pack3_pair(tr_c, tr_wh, tr_chnl, ev_c, ev_wh, ev_chnl)
    te_cwhc_mean_tr, te_cwhc_mean_ev = _oof_te_mean(
        k_cwhc_tr, k_cwhc_ev,
        v_cwh_tr & (tr_chnl >= FIRST_VALID_ID), v_cwh_ev & (ev_chnl >= FIRST_VALID_ID),
        y_clean, w_tr, prior_cwhc_tr, prior_cwhc_ev, 20.0, fold_ids, n_folds,
    )
    te_cwhc_p240_tr, te_cwhc_p240_ev = _oof_te_mean(
        k_cwhc_tr, k_cwhc_ev,
        v_cwh_tr & (tr_chnl >= FIRST_VALID_ID), v_cwh_ev & (ev_chnl >= FIRST_VALID_ID),
        y_gt240, w_tr, te_cwh_p240_tr, te_cwh_p240_ev, 20.0, fold_ids, n_folds,
    )

    # Geo hierarchy: carrier x prvn x city -> carrier x prvn -> prvn -> carrier -> global
    v_prvn_tr = tr_prvn >= FIRST_VALID_ID
    v_prvn_ev = ev_prvn >= FIRST_VALID_ID
    te_prvn_mean_tr, te_prvn_mean_ev = _oof_te_mean(
        tr_prvn, ev_prvn, v_prvn_tr, v_prvn_ev, y_clean, w_tr, g_mean_tr, g_mean_ev, 20.0, fold_ids, n_folds
    )
    prior_cprvn_tr = 0.5 * (te_c_mean_tr + te_prvn_mean_tr)
    prior_cprvn_ev = 0.5 * (te_c_mean_ev + te_prvn_mean_ev)
    k_cprvn_tr, k_cprvn_ev = _pack2_pair(tr_c, tr_prvn, ev_c, ev_prvn)
    te_cprvn_mean_tr, te_cprvn_mean_ev = _oof_te_mean(
        k_cprvn_tr, k_cprvn_ev,
        v_c_tr & v_prvn_tr, v_c_ev & v_prvn_ev,
        y_clean, w_tr, prior_cprvn_tr, prior_cprvn_ev, 20.0, fold_ids, n_folds,
    )
    k_cpc_tr, k_cpc_ev = _pack3_pair(tr_c, tr_prvn, tr_city, ev_c, ev_prvn, ev_city)
    te_cprvn_city_tr, te_cprvn_city_ev = _oof_te_mean(
        k_cpc_tr, k_cpc_ev,
        v_c_tr & v_prvn_tr & (tr_city >= FIRST_VALID_ID),
        v_c_ev & v_prvn_ev & (ev_city >= FIRST_VALID_ID),
        y_clean, w_tr, te_cprvn_mean_tr, te_cprvn_mean_ev, 25.0, fold_ids, n_folds,
    )
    # Postcode: UNK=0 and MISSING=1 are NEVER pooled; heavy Empirical-Bayes shrinkage (alpha=200) toward te_c_prvn_city_mean
    te_post_mean_tr, te_post_mean_ev = _oof_te_mean(
        tr_post, ev_post, tr_post >= FIRST_VALID_ID, ev_post >= FIRST_VALID_ID,
        y_clean, w_tr, te_cprvn_city_tr, te_cprvn_city_ev, 200.0, fold_ids, n_folds,
    )

    # Airports pair
    k_air_tr, k_air_ev = _pack2_pair(tr_sa, tr_ea, ev_sa, ev_ea)
    te_air_mean_tr, te_air_mean_ev = _oof_te_mean(
        k_air_tr, k_air_ev,
        (tr_sa >= FIRST_VALID_ID) & (tr_ea >= FIRST_VALID_ID),
        (ev_sa >= FIRST_VALID_ID) & (ev_ea >= FIRST_VALID_ID),
        y_clean, w_tr, te_c_mean_tr, te_c_mean_ev, 20.0, fold_ids, n_folds,
    )

    # V2/V4 High-Order Severe-Tail (P(Y > 312h)) & Route/Port OOF Bayesian Target Encodings
    # Use additive Empirical-Bayes warehouse prior so unseen carrier x warehouse pairs (e.g. LSP_0001 -> WH_0005)
    # inherit the destination warehouse's severe-tail risk rather than collapsing to the old warehouse's carrier mean.
    te_wh_p312_tr, te_wh_p312_ev = _oof_te_mean(
        tr_wh, ev_wh, v_wh_tr, v_wh_ev, y_gt312, w_tr, g_p312_tr, g_p312_ev, 20.0, fold_ids, n_folds
    )
    prior_cwh_p312_tr = np.clip(te_c_p312_tr + (te_wh_p312_tr - g_p312_tr), 0.0, 1.0)
    prior_cwh_p312_ev = np.clip(te_c_p312_ev + (te_wh_p312_ev - g_p312_ev), 0.0, 1.0)
    te_cwh_p312_tr, te_cwh_p312_ev = _oof_te_mean(
        k_cwh_tr, k_cwh_ev, v_cwh_tr, v_cwh_ev, y_gt312, w_tr, prior_cwh_p312_tr, prior_cwh_p312_ev, 25.0, fold_ids, n_folds
    )
    te_cwhc_p312_tr, te_cwhc_p312_ev = _oof_te_mean(
        k_cwhc_tr, k_cwhc_ev,
        v_cwh_tr & (tr_chnl >= FIRST_VALID_ID), v_cwh_ev & (ev_chnl >= FIRST_VALID_ID),
        y_gt312, w_tr, te_cwh_p312_tr, te_cwh_p312_ev, 25.0, fold_ids, n_folds,
    )
    k_crt_tr, k_crt_ev = _pack2_pair(tr_c, tr_rt, ev_c, ev_rt)
    v_crt_tr = v_c_tr & (tr_rt >= FIRST_VALID_ID)
    v_crt_ev = v_c_ev & (ev_rt >= FIRST_VALID_ID)
    te_crt_mean_tr, te_crt_mean_ev = _oof_te_mean(
        k_crt_tr, k_crt_ev, v_crt_tr, v_crt_ev, y_clean, w_tr, te_c_mean_tr, te_c_mean_ev, 20.0, fold_ids, n_folds
    )
    te_crt_p312_tr, te_crt_p312_ev = _oof_te_mean(
        k_crt_tr, k_crt_ev, v_crt_tr, v_crt_ev, y_gt312, w_tr, te_c_p312_tr, te_c_p312_ev, 25.0, fold_ids, n_folds
    )
    k_cair_tr, k_cair_ev = _pack3_pair(tr_c, tr_sa, tr_ea, ev_c, ev_sa, ev_ea)
    v_cair_tr = v_c_tr & (tr_sa >= FIRST_VALID_ID) & (tr_ea >= FIRST_VALID_ID)
    v_cair_ev = v_c_ev & (ev_sa >= FIRST_VALID_ID) & (ev_ea >= FIRST_VALID_ID)
    te_cair_mean_tr, te_cair_mean_ev = _oof_te_mean(
        k_cair_tr, k_cair_ev, v_cair_tr, v_cair_ev, y_clean, w_tr, te_air_mean_tr, te_air_mean_ev, 25.0, fold_ids, n_folds
    )
    te_cair_p312_tr, te_cair_p312_ev = _oof_te_mean(
        k_cair_tr, k_cair_ev, v_cair_tr, v_cair_ev, y_gt312, w_tr, te_c_p312_tr, te_c_p312_ev, 25.0, fold_ids, n_folds
    )
    te_cprvn_p312_tr, te_cprvn_p312_ev = _oof_te_mean(
        k_cprvn_tr, k_cprvn_ev, v_c_tr & v_prvn_tr, v_c_ev & v_prvn_ev,
        y_gt312, w_tr, te_c_p312_tr, te_c_p312_ev, 25.0, fold_ids, n_folds
    )
    te_cpc_p312_tr, te_cpc_p312_ev = _oof_te_mean(
        k_cpc_tr, k_cpc_ev,
        v_c_tr & v_prvn_tr & (tr_city >= FIRST_VALID_ID),
        v_c_ev & v_prvn_ev & (ev_city >= FIRST_VALID_ID),
        y_gt312, w_tr, te_cprvn_p312_tr, te_cprvn_p312_ev, 30.0, fold_ids, n_folds
    )
    te_post_p312_tr, te_post_p312_ev = _oof_te_mean(
        tr_post, ev_post, tr_post >= FIRST_VALID_ID, ev_post >= FIRST_VALID_ID,
        y_gt312, w_tr, te_cpc_p312_tr, te_cpc_p312_ev, 200.0, fold_ids, n_folds
    )

    def _clip_mean(arr: np.ndarray) -> np.ndarray:
        return np.clip(arr, 0.0, 2159.9).astype(np.float32)

    def _clip_prob(arr: np.ndarray) -> np.ndarray:
        return np.clip(arr, 0.0, 1.0).astype(np.float32)

    tr_feats = {
        "te_carrier_mean": _clip_mean(te_c_mean_tr),
        "te_carrier_std": _clip_mean(te_c_std_tr),
        "te_carrier_p240": _clip_prob(te_c_p240_tr),
        "te_carrier_p312": _clip_prob(te_c_p312_tr),
        "te_c_wh_mean": _clip_mean(te_cwh_mean_tr),
        "te_c_wh_std": _clip_mean(te_cwh_std_tr),
        "te_c_wh_p240": _clip_prob(te_cwh_p240_tr),
        "te_c_mode_mean": _clip_mean(te_cmode_mean_tr),
        "te_c_biz_mean": _clip_mean(te_cbiz_mean_tr),
        "te_c_op_mean": _clip_mean(te_cop_mean_tr),
        "te_c_chnl_mean": _clip_mean(te_cchnl_mean_tr),
        "te_c_wh_chnl_mean": _clip_mean(te_cwhc_mean_tr),
        "te_c_wh_chnl_p240": _clip_prob(te_cwhc_p240_tr),
        "te_prvn_mean": _clip_mean(te_prvn_mean_tr),
        "te_c_prvn_mean": _clip_mean(te_cprvn_mean_tr),
        "te_c_prvn_city_mean": _clip_mean(te_cprvn_city_tr),
        "te_post_mean": _clip_mean(te_post_mean_tr),
        "te_airports_mean": _clip_mean(te_air_mean_tr),
        "te_wh_mean": _clip_mean(te_wh_mean_tr),
        "te_mode_mean": _clip_mean(te_mode_mean_tr),
        "te_wh_mode_mean": _clip_mean(te_wh_mode_mean_tr),
        "te_chnl_mean": _clip_mean(te_chnl_mean_tr),
        "te_wh_p240": _clip_prob(te_wh_p240_tr),
        "te_c_wh_p312": _clip_prob(te_cwh_p312_tr),
        "te_c_wh_chnl_p312": _clip_prob(te_cwhc_p312_tr),
        "te_c_route_mean": _clip_mean(te_crt_mean_tr),
        "te_c_route_p312": _clip_prob(te_crt_p312_tr),
        "te_c_air_mean": _clip_mean(te_cair_mean_tr),
        "te_c_air_p312": _clip_prob(te_cair_p312_tr),
        "te_c_prvn_p312": _clip_prob(te_cprvn_p312_tr),
        "te_c_prvn_city_p312": _clip_prob(te_cpc_p312_tr),
        "te_post_p312": _clip_prob(te_post_p312_tr),
    }
    ev_feats = {
        "te_carrier_mean": _clip_mean(te_c_mean_ev),
        "te_carrier_std": _clip_mean(te_c_std_ev),
        "te_carrier_p240": _clip_prob(te_c_p240_ev),
        "te_carrier_p312": _clip_prob(te_c_p312_ev),
        "te_c_wh_mean": _clip_mean(te_cwh_mean_ev),
        "te_c_wh_std": _clip_mean(te_cwh_std_ev),
        "te_c_wh_p240": _clip_prob(te_cwh_p240_ev),
        "te_c_mode_mean": _clip_mean(te_cmode_mean_ev),
        "te_c_biz_mean": _clip_mean(te_cbiz_mean_ev),
        "te_c_op_mean": _clip_mean(te_cop_mean_ev),
        "te_c_chnl_mean": _clip_mean(te_cchnl_mean_ev),
        "te_c_wh_chnl_mean": _clip_mean(te_cwhc_mean_ev),
        "te_c_wh_chnl_p240": _clip_prob(te_cwhc_p240_ev),
        "te_prvn_mean": _clip_mean(te_prvn_mean_ev),
        "te_c_prvn_mean": _clip_mean(te_cprvn_mean_ev),
        "te_c_prvn_city_mean": _clip_mean(te_cprvn_city_ev),
        "te_post_mean": _clip_mean(te_post_mean_ev),
        "te_airports_mean": _clip_mean(te_air_mean_ev),
        "te_wh_mean": _clip_mean(te_wh_mean_ev),
        "te_mode_mean": _clip_mean(te_mode_mean_ev),
        "te_wh_mode_mean": _clip_mean(te_wh_mode_mean_ev),
        "te_chnl_mean": _clip_mean(te_chnl_mean_ev),
        "te_wh_p240": _clip_prob(te_wh_p240_ev),
        "te_c_wh_p312": _clip_prob(te_cwh_p312_ev),
        "te_c_wh_chnl_p312": _clip_prob(te_cwhc_p312_ev),
        "te_c_route_mean": _clip_mean(te_crt_mean_ev),
        "te_c_route_p312": _clip_prob(te_crt_p312_ev),
        "te_c_air_mean": _clip_mean(te_cair_mean_ev),
        "te_c_air_p312": _clip_prob(te_cair_p312_ev),
        "te_c_prvn_p312": _clip_prob(te_cprvn_p312_ev),
        "te_c_prvn_city_p312": _clip_prob(te_cpc_p312_ev),
        "te_post_p312": _clip_prob(te_post_p312_ev),
    }
    return tr_feats, ev_feats


def _attach_stage_stats(
    tr_df: pd.DataFrame,
    ev_df: pd.DataFrame,
    st_res: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    g_stats: dict[str, float] = st_res["global_stats"]
    cs: pd.DataFrame = st_res["carrier_stats"]
    cwh: pd.DataFrame = st_res["carrier_wh_stats"]
    cchnl: pd.DataFrame = st_res["carrier_chnl_stats"]
    cmode: pd.DataFrame = st_res["carrier_mode_stats"]

    carrier_cols = (
        ("hist_stage_pack_mean", "hist_carrier_pack_mean"),
        ("hist_stage_goods_send_mean", "hist_carrier_goods_send_mean"),
        ("hist_stage_accept_mean", "hist_carrier_accept_mean"),
        ("hist_stage_outsend_mean", "hist_carrier_outsend_mean"),
        ("hist_stage_collectsign_mean", "hist_carrier_collectsign_mean"),
        ("hist_stage_collectsign_p90", "hist_carrier_collectsign_p90"),
        ("hist_stage_seg_wh_accept_mean", "hist_carrier_seg_wh_accept_mean"),
        ("hist_stage_seg_accept_outsend_mean", "hist_carrier_seg_accept_outsend_mean"),
        ("hist_stage_inv_rate", "hist_carrier_inv_rate"),
        ("hist_stage_pack_comp_rate", "hist_carrier_pack_comp_rate"),
        ("hist_stage_accept_rec14d_ratio", "hist_carrier_accept_rec14d_ratio"),
        ("hist_stage_pack_slope_1d_7d", "hist_carrier_pack_slope_1d_7d"),
        ("hist_stage_takeoff_slope_1d_7d", "hist_carrier_takeoff_slope_1d_7d"),
        ("hist_stage_accept_slope_1d_7d", "hist_carrier_accept_slope_1d_7d"),
        ("hist_stage_outsend_slope_1d_7d", "hist_carrier_outsend_slope_1d_7d"),
        ("hist_stage_collectsign_slope_1d_7d", "hist_carrier_collectsign_slope_1d_7d"),
    )

    tr_out: dict[str, np.ndarray] = {}
    ev_out: dict[str, np.ndarray] = {}

    tr_c_ser = tr_df["lgs_company_nm"]
    ev_c_ser = ev_df["lgs_company_nm"]

    for src_col, dst_col in carrier_cols:
        g_val = float(g_stats.get(src_col, st_res["global_mean"]))
        if len(cs) > 0 and src_col in cs.columns:
            c_map = dict(zip(cs["lgs_company_nm"].tolist(), cs[src_col].astype(np.float64).tolist()))
            tr_out[dst_col] = tr_c_ser.map(c_map).fillna(g_val).to_numpy(dtype=np.float32)
            ev_out[dst_col] = ev_c_ser.map(c_map).fillna(g_val).to_numpy(dtype=np.float32)
        else:
            tr_out[dst_col] = np.full(len(tr_df), g_val, dtype=np.float32)
            ev_out[dst_col] = np.full(len(ev_df), g_val, dtype=np.float32)

    def _map_pair_stat(
        stat_df: pd.DataFrame,
        key2_col: str,
        stat_col: str,
        fallback_tr: np.ndarray,
        fallback_ev: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        if len(stat_df) == 0 or stat_col not in stat_df.columns or key2_col not in tr_df.columns or key2_col not in ev_df.columns:
            return fallback_tr.astype(np.float32), fallback_ev.astype(np.float32)
        if (
            pd.api.types.is_integer_dtype(tr_df["lgs_company_nm"])
            and pd.api.types.is_integer_dtype(ev_df["lgs_company_nm"])
            and pd.api.types.is_integer_dtype(tr_df[key2_col])
            and pd.api.types.is_integer_dtype(ev_df[key2_col])
        ):
            k_stat = _pack2(stat_df["lgs_company_nm"].to_numpy(dtype=np.int64), stat_df[key2_col].to_numpy(dtype=np.int64))
            k_tr = _pack2(tr_df["lgs_company_nm"].to_numpy(dtype=np.int64), tr_df[key2_col].to_numpy(dtype=np.int64))
            k_ev = _pack2(ev_df["lgs_company_nm"].to_numpy(dtype=np.int64), ev_df[key2_col].to_numpy(dtype=np.int64))
            if k_stat.dtype == np.int64 and k_tr.dtype == np.int64 and k_ev.dtype == np.int64:
                mp = dict(zip(k_stat.tolist(), stat_df[stat_col].astype(np.float64).tolist()))
                r_tr = pd.Series(k_tr).map(mp).to_numpy(dtype=np.float64)
                r_ev = pd.Series(k_ev).map(mp).to_numpy(dtype=np.float64)
            else:
                k_stat_t = list(zip(stat_df["lgs_company_nm"].to_numpy(dtype=np.int64).tolist(), stat_df[key2_col].to_numpy(dtype=np.int64).tolist()))
                mp = dict(zip(k_stat_t, stat_df[stat_col].astype(np.float64).tolist()))
                k_tr_t = list(zip(tr_df["lgs_company_nm"].to_numpy(dtype=np.int64).tolist(), tr_df[key2_col].to_numpy(dtype=np.int64).tolist()))
                k_ev_t = list(zip(ev_df["lgs_company_nm"].to_numpy(dtype=np.int64).tolist(), ev_df[key2_col].to_numpy(dtype=np.int64).tolist()))
                r_tr = pd.Series(k_tr_t).map(mp).to_numpy(dtype=np.float64)
                r_ev = pd.Series(k_ev_t).map(mp).to_numpy(dtype=np.float64)
        else:
            k_stat = list(zip(stat_df["lgs_company_nm"].tolist(), stat_df[key2_col].tolist()))
            mp = dict(zip(k_stat, stat_df[stat_col].astype(np.float64).tolist()))
            k_tr_list = list(zip(tr_df["lgs_company_nm"].tolist(), tr_df[key2_col].tolist()))
            k_ev_list = list(zip(ev_df["lgs_company_nm"].tolist(), ev_df[key2_col].tolist()))
            r_tr = pd.Series(k_tr_list).map(mp).to_numpy(dtype=np.float64)
            r_ev = pd.Series(k_ev_list).map(mp).to_numpy(dtype=np.float64)
        r_tr = np.where(np.isfinite(r_tr), r_tr, fallback_tr).astype(np.float32)
        r_ev = np.where(np.isfinite(r_ev), r_ev, fallback_ev).astype(np.float32)
        return r_tr, r_ev

    tr_out["hist_cwh_pack_mean"], ev_out["hist_cwh_pack_mean"] = _map_pair_stat(
        cwh, "stk_cate_tp_nm", "hist_cwh_pack_mean", tr_out["hist_carrier_pack_mean"], ev_out["hist_carrier_pack_mean"]
    )
    tr_out["hist_cwh_accept_mean"], ev_out["hist_cwh_accept_mean"] = _map_pair_stat(
        cwh, "stk_cate_tp_nm", "hist_cwh_accept_mean", tr_out["hist_carrier_accept_mean"], ev_out["hist_carrier_accept_mean"]
    )
    tr_out["hist_cwh_outsend_mean"], ev_out["hist_cwh_outsend_mean"] = _map_pair_stat(
        cwh, "stk_cate_tp_nm", "hist_cwh_outsend_mean", tr_out["hist_carrier_outsend_mean"], ev_out["hist_carrier_outsend_mean"]
    )
    tr_out["hist_cchnl_outsend_mean"], ev_out["hist_cchnl_outsend_mean"] = _map_pair_stat(
        cchnl, "shpp_chnl", "hist_cchnl_outsend_mean", tr_out["hist_carrier_outsend_mean"], ev_out["hist_carrier_outsend_mean"]
    )
    tr_out["hist_cmode_outsend_mean"], ev_out["hist_cmode_outsend_mean"] = _map_pair_stat(
        cmode, "mode_category", "hist_cmode_outsend_mean", tr_out["hist_carrier_outsend_mean"], ev_out["hist_carrier_outsend_mean"]
    )
    return tr_out, ev_out


def _build_feature_matrices(
    tr_df: pd.DataFrame,
    ev_df: pd.DataFrame,
    t_cut: pd.Timestamp,
    stages_df: pd.DataFrame | None,
    cfg: Any,
    *,
    recency_ref_time: pd.Timestamp | None = None,
    stage_t_cut: pd.Timestamp | None = None,
    tr_is_censored: bool = True,
    arrival_pay_times: pd.Series | pd.DatetimeIndex | np.ndarray | None = None,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y_tr = tr_df["y_total_hours"].to_numpy(dtype=np.float64)
    w_tr = censoring.compute_ipcw_weights(
        tr_df,
        t_cut,
        y_hours=y_tr,
        recency_ref_time=recency_ref_time,
        uncensored=not tr_is_censored,
        arrival_pay_times=arrival_pay_times,
    )

    tr_ids, ev_ids, meta_tr, meta_ev = _prepare_ids_and_meta(tr_df, ev_df, cfg)
    X_tr = _build_base_features(tr_df, tr_ids)
    X_ev = _build_base_features(ev_df, ev_ids)

    cong_tr, cong_ev = _compute_causal_congestion(
        tr_df["pay_time"],
        ev_df["pay_time"],
        tr_ids,
        ev_ids,
        tr_is_censored=tr_is_censored,
        t_cut=recency_ref_time if recency_ref_time is not None else t_cut,
    )
    for k, v in cong_tr.items():
        X_tr[k] = v
    for k, v in cong_ev.items():
        X_ev[k] = v

    te_tr, te_ev = _compute_hierarchical_oof_te(tr_ids, ev_ids, y_tr, w_tr, tr_pay_time=tr_df["pay_time"])
    for k, v in te_tr.items():
        X_tr[k] = v
    for k, v in te_ev.items():
        X_ev[k] = v

    eff_stage_t_cut = stage_t_cut if stage_t_cut is not None else t_cut
    if stages_df is None:
        stages_path = Path(getattr(cfg, "TRAIN_STAGES_PARQUET", config.TRAIN_STAGES_PARQUET))
        local_stages = stage_stats.read_signal_stages(stages_path, t_cut=eff_stage_t_cut)
        st_res = stage_stats.compute_causal_stage_stats(
            tr_df, local_stages, eff_stage_t_cut, recency_ref_time=recency_ref_time
        )
        del local_stages
        gc.collect()
    else:
        st_res = stage_stats.compute_causal_stage_stats(
            tr_df, stages_df, eff_stage_t_cut, recency_ref_time=recency_ref_time
        )

    if pd.api.types.is_integer_dtype(tr_df["lgs_company_nm"]) and not pd.api.types.is_integer_dtype(ev_df["lgs_company_nm"]):
        ev_df_stats = ev_df.copy()
        for raw_col, feat_col in (
            ("lgs_company_nm", "carrier_id"),
            ("stk_cate_tp_nm", "wh_id"),
            ("shpp_chnl", "chnl_id"),
            ("mode_category", "mode_id"),
        ):
            if raw_col in ev_df_stats.columns:
                ev_df_stats[raw_col] = ev_ids[feat_col]
    else:
        ev_df_stats = ev_df

    st_tr, st_ev = _attach_stage_stats(tr_df, ev_df_stats, st_res)
    for k, v in st_tr.items():
        X_tr[k] = v
    for k, v in st_ev.items():
        X_ev[k] = v

    assert_no_stage_features(X_tr.columns)
    assert set(X_tr.columns).isdisjoint(FORBIDDEN_FEATURE_COLS)
    assert list(X_tr.columns) == list(X_ev.columns)
    assert list(X_tr.dtypes) == list(X_ev.dtypes)

    # Ensure finite numerics across all engineered columns
    for col in X_tr.columns:
        tr_vals = X_tr[col].to_numpy()
        ev_vals = X_ev[col].to_numpy()
        if not bool(np.isfinite(tr_vals).all()):
            X_tr[col] = np.nan_to_num(tr_vals, nan=0.0, posinf=2160.0, neginf=0.0).astype(X_tr[col].dtype)
        if not bool(np.isfinite(ev_vals).all()):
            X_ev[col] = np.nan_to_num(ev_vals, nan=0.0, posinf=2160.0, neginf=0.0).astype(X_ev[col].dtype)

    return X_tr, y_tr, w_tr, meta_tr, X_ev, meta_ev


def build_fold_datasets(
    split_spec: Any,
    cfg: Any = None,
    train_core_df: pd.DataFrame | None = None,
    train_stages_df: pd.DataFrame | None = None,
    arrival_pay_times: pd.Series | pd.DatetimeIndex | np.ndarray | None = None,
) -> tuple[
    tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame],
    tuple[pd.DataFrame, np.ndarray, pd.DataFrame],
]:
    """Build strictly anti-leakage (train, val) datasets for a SplitSpec."""
    cfg = cfg or config
    t_cut = pd.Timestamp(_sp_get(split_spec, "t_cut"))
    val_start = pd.Timestamp(_sp_get(split_spec, "val_start"))
    val_end = pd.Timestamp(_sp_get(split_spec, "val_end"))

    if train_core_df is None:
        core_path = Path(getattr(cfg, "TRAIN_CORE_PARQUET", config.TRAIN_CORE_PARQUET))
        core_df = pq.read_table(core_path).to_pandas()
        if arrival_pay_times is None:
            arrival_pay_times = core_df["pay_time"].copy()
        tr_df = filter_train_by_cutoff(core_df, t_cut).reset_index(drop=True)
        val_df = get_val_slice(core_df, val_start, val_end).reset_index(drop=True)
        del core_df
        gc.collect()
    else:
        if arrival_pay_times is None:
            arrival_pay_times = train_core_df["pay_time"].copy()
        tr_df = filter_train_by_cutoff(train_core_df, t_cut).reset_index(drop=True)
        val_df = get_val_slice(train_core_df, val_start, val_end).reset_index(drop=True)

    y_val = val_df["y_total_hours"].to_numpy(dtype=np.float64)
    X_tr, y_tr, w_tr, meta_tr, X_val, meta_val = _build_feature_matrices(
        tr_df=tr_df,
        ev_df=val_df,
        t_cut=t_cut,
        stages_df=train_stages_df,
        cfg=cfg,
        arrival_pay_times=arrival_pay_times,
    )
    return (X_tr, y_tr, w_tr, meta_tr), (X_val, y_val, meta_val)


def build_test_features(
    cfg: Any = None,
    train_core_df: pd.DataFrame | None = None,
    train_stages_df: pd.DataFrame | None = None,
    test_df: pd.DataFrame | None = None,
    t_cut: str | pd.Timestamp | None = None,
    *,
    use_full_train: bool = False,
    recency_ref_time: str | pd.Timestamp | None = None,
) -> tuple[
    tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame],
    tuple[pd.DataFrame, pd.DataFrame],
]:
    """Build full-train and test feature matrices (test has only the 23 decision-time columns).

    When ``use_full_train=True`` (explicitly permitted by competition spec Section 6 for final test inference),
    all completed training orders (5,267,074 rows, zero censoring loss) are retained via ``ts_cut = max(sign_time)+1d``,
    while 7-day recency weights and 43-stage 1d/7d slopes remain anchored at ``recency_ref_time = min(test.pay_time)``.
    """
    cfg = cfg or config
    if train_core_df is None:
        core_path = Path(getattr(cfg, "TRAIN_CORE_PARQUET", config.TRAIN_CORE_PARQUET))
        core_df = pq.read_table(core_path).to_pandas()
    else:
        core_df = train_core_df

    if test_df is None:
        test_path = Path(getattr(cfg, "TEST_PARQUET", config.TEST_PARQUET))
        ev_df = pq.read_table(test_path).to_pandas().reset_index(drop=True)
    else:
        ev_df = test_df.reset_index(drop=True)

    test_min_pay = pd.Timestamp(pd.to_datetime(ev_df["pay_time"]).min())
    rec_ref = pd.Timestamp(recency_ref_time) if recency_ref_time is not None else test_min_pay

    if use_full_train:
        max_sign = pd.Timestamp(pd.to_datetime(core_df["sign_time"]).max())
        cand_sign = max_sign + pd.Timedelta(days=1) if pd.notna(max_sign) else pd.NaT
        if pd.notna(cand_sign) and pd.notna(rec_ref):
            ts_cut = max(cand_sign, rec_ref)
        else:
            ts_cut = cand_sign if pd.notna(cand_sign) else rec_ref
        tr_is_censored = False
    else:
        ts_cut = test_min_pay if t_cut is None else pd.Timestamp(t_cut)
        tr_is_censored = True

    arrival_pay_times = core_df["pay_time"].copy()
    tr_df = filter_train_by_cutoff(core_df, ts_cut).reset_index(drop=True)
    if train_core_df is None:
        del core_df
        gc.collect()

    X_tr, y_tr, w_tr, meta_tr, X_test, meta_test = _build_feature_matrices(
        tr_df=tr_df,
        ev_df=ev_df,
        t_cut=ts_cut,
        stages_df=train_stages_df,
        cfg=cfg,
        recency_ref_time=rec_ref if use_full_train else None,
        stage_t_cut=rec_ref if (use_full_train and pd.notna(rec_ref)) else None,
        tr_is_censored=tr_is_censored,
        arrival_pay_times=arrival_pay_times,
    )
    return (X_tr, y_tr, w_tr, meta_tr), (X_test, meta_test)
