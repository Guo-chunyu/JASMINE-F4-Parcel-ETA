from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import norm

from src import config as default_config


def _pava_1d(arr: np.ndarray) -> np.ndarray:
    n = len(arr)
    if n <= 1:
        return arr
    b_sum: list[float] = []
    b_cnt: list[int] = []
    for val in arr:
        b_sum.append(float(val))
        b_cnt.append(1)
        while len(b_sum) >= 2 and (b_sum[-2] / b_cnt[-2]) > (b_sum[-1] / b_cnt[-1]):
            s2 = b_sum.pop()
            c2 = b_cnt.pop()
            b_sum[-1] += s2
            b_cnt[-1] += c2
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for s, c in zip(b_sum, b_cnt):
        out[pos : pos + c] = s / c
        pos += c
    return out


def _enforce_monotone_rows(
    Q: np.ndarray,
    min_val: float = 1e-3,
    max_val: float = 4320.0,
) -> np.ndarray:
    Q_out = np.asarray(Q, dtype=np.float64).copy()
    if Q_out.ndim == 1:
        Q_out = Q_out.reshape(1, -1)
    Q_out = np.nan_to_num(Q_out, nan=160.0, posinf=max_val, neginf=min_val)
    Q_out = np.clip(Q_out, min_val, max_val)
    if Q_out.shape[1] > 1:
        diffs = np.diff(Q_out, axis=1)
        bad_rows = np.flatnonzero(np.any(diffs < 0.0, axis=1))
        for r in bad_rows:
            Q_out[r] = _pava_1d(Q_out[r])
    return np.clip(Q_out, min_val, max_val)


def _compute_pchip_slopes(Q: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Vectorized Fritsch-Carlson monotone cubic Hermite slopes dF/dt at quantile knots."""
    n, k = Q.shape
    d = np.zeros((n, k), dtype=np.float64)
    if k <= 1:
        return d
    h = np.diff(Q, axis=1)
    dy = np.diff(taus)
    delta = np.where(h > 1e-9, dy[None, :] / np.maximum(h, 1e-9), 0.0)
    if k == 2:
        d[:, 0] = delta[:, 0]
        d[:, 1] = delta[:, 0]
        return d

    d_prev = delta[:, :-1]
    d_curr = delta[:, 1:]
    pos = (d_prev > 0.0) & (d_curr > 0.0)
    w1 = 2.0 * h[:, 1:] + h[:, :-1]
    w2 = h[:, 1:] + 2.0 * h[:, :-1]
    denom = np.where(pos, w1 / np.maximum(d_prev, 1e-12) + w2 / np.maximum(d_curr, 1e-12), 1.0)
    d[:, 1:-1] = np.where(pos, (w1 + w2) / np.maximum(denom, 1e-12), 0.0)

    d0 = ((2.0 * h[:, 0] + h[:, 1]) * delta[:, 0] - h[:, 0] * delta[:, 1]) / np.maximum(h[:, 0] + h[:, 1], 1e-9)
    d[:, 0] = np.where(delta[:, 0] > 0.0, np.clip(d0, 0.0, 3.0 * delta[:, 0]), 0.0)

    dn = ((2.0 * h[:, -1] + h[:, -2]) * delta[:, -1] - h[:, -1] * delta[:, -2]) / np.maximum(h[:, -1] + h[:, -2], 1e-9)
    d[:, -1] = np.where(delta[:, -1] > 0.0, np.clip(dn, 0.0, 3.0 * delta[:, -1]), 0.0)
    return d


class MonotoneCDFEvaluator:
    """Monotone, smooth conditional CDF evaluator with PCHIP interior & Lomax/GPD upper tail."""

    def __init__(
        self,
        Q: np.ndarray,
        tau_grid: np.ndarray | list[float] | tuple[float, ...],
        *,
        xi_tail: float = 0.42,
        tail_scale: float = 1.0,
        min_val: float = 1e-3,
        max_val: float = 4320.0,
    ) -> None:
        taus = np.asarray(tau_grid, dtype=np.float64)
        if taus.ndim != 1 or len(taus) == 0:
            raise ValueError("tau_grid must be a non-empty 1D sequence")
        order = np.argsort(taus)
        taus = np.clip(taus[order], 1e-6, 1.0 - 1e-6)
        Q_in = np.asarray(Q, dtype=np.float64)
        if Q_in.ndim == 1:
            Q_in = Q_in.reshape(1, -1)
        Q_in = Q_in[:, order]
        if Q_in.shape[1] != len(taus):
            raise ValueError(f"Q columns ({Q_in.shape[1]}) != len(tau_grid) ({len(taus)})")

        self.Q: np.ndarray = _enforce_monotone_rows(Q_in, min_val=min_val, max_val=max_val)
        self.tau_grid: np.ndarray = taus
        self.n_rows: int = int(self.Q.shape[0])
        self.n_taus: int = int(self.Q.shape[1])
        self.xi_tail: float = float(np.clip(xi_tail, 1e-4, 0.75))
        self.tail_scale: float = float(max(tail_scale, 0.05))
        self.min_val: float = float(min_val)
        self.max_val: float = float(max_val)

        if self.n_taus >= 2:
            gap_lo = np.maximum(0.5 * (self.Q[:, 1] - self.Q[:, 0]), 0.1 * self.Q[:, 0])
        else:
            gap_lo = 0.25 * self.Q[:, 0]
        raw_l0 = self.Q[:, 0] - gap_lo
        floor_l0 = np.where(self.Q[:, 0] > 2.0, 1.0, 1e-4)
        self.L0: np.ndarray = np.minimum(np.maximum(floor_l0, raw_l0), np.maximum(1e-4, 0.9 * self.Q[:, 0]))

        p_hi = max(1.0 - float(self.tau_grid[-1]), 1e-5)
        if self.n_taus >= 2:
            dp_top = max(float(self.tau_grid[-1] - self.tau_grid[-2]), 1e-4)
            dq_top = np.maximum(self.Q[:, -1] - self.Q[:, -2], np.maximum(1e-3, 0.02 * self.Q[:, -1]))
            sigma_raw = self.tail_scale * (p_hi / dp_top) * dq_top
        else:
            sigma_raw = self.tail_scale * 0.25 * np.maximum(self.Q[:, -1], 1.0)
        sig_floor = np.minimum(1.0, 0.05 * self.Q[:, -1])
        self.sigma_tail: np.ndarray = np.clip(sigma_raw, np.maximum(1e-3, sig_floor), 600.0)

    def _eval_chunk(self, Q_c: np.ndarray, L0_c: np.ndarray, sig_c: np.ndarray, tq_c: np.ndarray) -> np.ndarray:
        """Vectorized loop-free PCHIP + lower-linear + GPD-upper evaluation for chunk (Nc, M)."""
        taus = self.tau_grid
        k = self.n_taus
        q0 = Q_c[:, 0:1]
        q_top = Q_c[:, -1:]

        if k >= 2:
            slopes = _compute_pchip_slopes(Q_c, taus)
            idx = np.clip(np.sum(tq_c[:, :, None] >= Q_c[:, None, :], axis=2) - 1, 0, k - 2)
            xj = np.take_along_axis(Q_c, idx, axis=1)
            xj1 = np.take_along_axis(Q_c, idx + 1, axis=1)
            dj = np.take_along_axis(slopes, idx, axis=1)
            dj1 = np.take_along_axis(slopes, idx + 1, axis=1)
            yj = taus[idx]
            yj1 = taus[idx + 1]
            hj = xj1 - xj
            s = np.where(hj > 1e-12, (tq_c - xj) / np.maximum(hj, 1e-12), 1.0)
            s = np.clip(s, 0.0, 1.0)
            s2 = s * s
            s3 = s2 * s
            h00 = 2.0 * s3 - 3.0 * s2 + 1.0
            h10 = s3 - 2.0 * s2 + s
            h01 = -2.0 * s3 + 3.0 * s2
            h11 = s3 - s2
            out = h00 * yj + h10 * hj * dj + h01 * yj1 + h11 * hj * dj1
            out = np.clip(out, yj, yj1)
        else:
            out = np.full_like(tq_c, float(taus[0]), dtype=np.float64)

        # Lower tail: t < Q_0
        lo_mask = tq_c < q0
        if np.any(lo_mask):
            l0 = L0_c[:, None]
            lo_vals = taus[0] * np.clip((tq_c - l0) / np.maximum(q0 - l0, 1e-9), 0.0, 1.0)
            out = np.where(lo_mask, lo_vals, out)

        # Upper tail: t > Q_{K-1} (Lomax / GPD)
        hi_mask = tq_c > q_top
        if np.any(hi_mask):
            p_hi = max(1.0 - float(taus[-1]), 1e-6)
            xi = self.xi_tail
            exc = np.maximum(tq_c - q_top, 0.0)
            hi_vals = 1.0 - p_hi * np.power(1.0 + xi * exc / sig_c[:, None], -1.0 / xi)
            out = np.where(hi_mask, np.clip(hi_vals, float(taus[-1]), 1.0), out)

        return np.where(np.isnan(tq_c), np.nan, np.clip(out, 0.0, 1.0))

    def cdf(self, t_query: np.ndarray | float) -> np.ndarray:
        tq = np.asarray(t_query, dtype=np.float64)
        squeeze_1d = False
        if tq.ndim == 0:
            tq_2d = np.full((self.n_rows, 1), float(tq), dtype=np.float64)
            squeeze_1d = True
        elif tq.ndim == 1:
            if len(tq) == self.n_rows:
                tq_2d = tq[:, None]
                squeeze_1d = True
            else:
                tq_2d = np.broadcast_to(tq[None, :], (self.n_rows, len(tq)))
        elif tq.ndim == 2:
            if tq.shape[0] != self.n_rows:
                raise ValueError(f"2D query rows ({tq.shape[0]}) != evaluator rows ({self.n_rows})")
            tq_2d = tq
        else:
            raise ValueError(f"Unsupported t_query ndim={tq.ndim}")

        m = tq_2d.shape[1]
        out = np.empty((self.n_rows, m), dtype=np.float64)
        chunk_sz = 4096
        for start in range(0, self.n_rows, chunk_sz):
            end = min(self.n_rows, start + chunk_sz)
            out[start:end] = self._eval_chunk(
                self.Q[start:end],
                self.L0[start:end],
                self.sigma_tail[start:end],
                tq_2d[start:end],
            )
        return out[:, 0] if squeeze_1d else out

    def __call__(self, t_query: np.ndarray | float) -> np.ndarray:
        return self.cdf(t_query)

    def ppf(self, p_query: np.ndarray | float) -> np.ndarray:
        pq = np.asarray(p_query, dtype=np.float64)
        squeeze_1d = False
        if pq.ndim == 0:
            pq_2d = np.full((self.n_rows, 1), float(pq), dtype=np.float64)
            squeeze_1d = True
        elif pq.ndim == 1:
            if len(pq) == self.n_rows:
                pq_2d = pq[:, None]
                squeeze_1d = True
            else:
                pq_2d = np.broadcast_to(pq[None, :], (self.n_rows, len(pq)))
        elif pq.ndim == 2:
            if pq.shape[0] != self.n_rows:
                raise ValueError(f"2D prob rows ({pq.shape[0]}) != evaluator rows ({self.n_rows})")
            pq_2d = pq
        else:
            raise ValueError(f"Unsupported p_query ndim={pq.ndim}")

        pq_2d = np.clip(pq_2d, 0.0, 1.0 - 1e-9)
        taus = self.tau_grid
        k = self.n_taus
        out = np.full_like(pq_2d, np.nan, dtype=np.float64)

        lo_mask = pq_2d <= taus[0]
        if np.any(lo_mask):
            l0_b = np.broadcast_to(self.L0[:, None], pq_2d.shape)[lo_mask]
            q0_b = np.broadcast_to(self.Q[:, 0:1], pq_2d.shape)[lo_mask]
            out[lo_mask] = l0_b + (pq_2d[lo_mask] / max(float(taus[0]), 1e-9)) * (q0_b - l0_b)

        for j in range(k - 1):
            mid_mask = (pq_2d > taus[j]) & (pq_2d <= taus[j + 1])
            if np.any(mid_mask):
                qj = np.broadcast_to(self.Q[:, j : j + 1], pq_2d.shape)[mid_mask]
                qj1 = np.broadcast_to(self.Q[:, j + 1 : j + 2], pq_2d.shape)[mid_mask]
                w = (pq_2d[mid_mask] - taus[j]) / max(float(taus[j + 1] - taus[j]), 1e-12)
                out[mid_mask] = qj + w * (qj1 - qj)

        # Refine interior PCHIP inverse via 16-step vectorized bisection where knots are distinct
        int_mask = (pq_2d > taus[0]) & (pq_2d <= taus[-1])
        if np.any(int_mask):
            idx_seg = np.clip(np.sum(pq_2d[:, :, None] > taus[None, None, :], axis=2) - 1, 0, k - 2)
            lo_b = np.take_along_axis(self.Q, idx_seg, axis=1)
            hi_b = np.take_along_axis(self.Q, idx_seg + 1, axis=1)
            distinct = int_mask & ((hi_b - lo_b) > 1e-9)
            if np.any(distinct):
                lo_v = lo_b.copy()
                hi_v = hi_b.copy()
                for _ in range(16):
                    mid_v = 0.5 * (lo_v + hi_v)
                    f_mid = self.cdf(mid_v)
                    go_right = f_mid < pq_2d
                    lo_v = np.where(go_right, mid_v, lo_v)
                    hi_v = np.where(go_right, hi_v, mid_v)
                out = np.where(distinct, 0.5 * (lo_v + hi_v), out)

        hi_mask = pq_2d > taus[-1]
        if np.any(hi_mask):
            p_hi = max(1.0 - float(taus[-1]), 1e-6)
            xi = self.xi_tail
            qt_b = np.broadcast_to(self.Q[:, -1:], pq_2d.shape)[hi_mask]
            sig_b = np.broadcast_to(self.sigma_tail[:, None], pq_2d.shape)[hi_mask]
            ratio = np.clip(p_hi / np.maximum(1.0 - pq_2d[hi_mask], 1e-9), 1.0, 1e6)
            out[hi_mask] = qt_b + (sig_b / xi) * (np.power(ratio, xi) - 1.0)

        valid_mask = np.isfinite(pq_2d) & np.isfinite(out)
        if np.any(valid_mask):
            out[valid_mask] = np.clip(out[valid_mask], self.min_val, self.max_val)
        return out[:, 0] if squeeze_1d else out


def build_monotone_cdf_evaluator(
    Q: np.ndarray,
    tau_grid: np.ndarray | list[float] | tuple[float, ...],
    *,
    xi_tail: float = 0.42,
    tail_scale: float = 1.0,
    min_val: float = 1e-3,
    max_val: float = 4320.0,
) -> MonotoneCDFEvaluator:
    """Build a deterministic monotone conditional CDF evaluator with GPD/Lomax upper tail."""
    return MonotoneCDFEvaluator(
        Q=Q,
        tau_grid=tau_grid,
        xi_tail=xi_tail,
        tail_scale=tail_scale,
        min_val=min_val,
        max_val=max_val,
    )


def _canonical_sort_order(
    Q: np.ndarray,
    pkg_nos: np.ndarray | None = None,
    extra: np.ndarray | None = None,
) -> np.ndarray:
    """Return a row-order permutation-invariant index ordering using pkg_no + (Q, extra) tie-breakers."""
    n = len(Q)
    if n <= 1:
        return np.arange(n, dtype=np.int64)
    if pkg_nos is not None:
        p_arr = np.asarray(pkg_nos, dtype=str)
        if len(p_arr) == n and len(np.unique(p_arr)) == n:
            return np.argsort(p_arr, kind="mergesort")
    keys: list[np.ndarray] = []
    if extra is not None:
        keys.append(np.asarray(extra, dtype=np.float64).ravel())
    for j in range(Q.shape[1] - 1, -1, -1):
        keys.append(Q[:, j])
    if pkg_nos is not None:
        keys.append(np.asarray(pkg_nos, dtype=str))
    return np.lexsort(tuple(keys))


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float, max_n: int = 120_000) -> float:
    val_arr = np.asarray(values, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    fin = np.isfinite(val_arr) & np.isfinite(w_arr)
    if not np.all(fin):
        val_arr = val_arr[fin]
        w_arr = w_arr[fin]
    n = len(val_arr)
    if n == 0:
        return 0.0
    if n == 1:
        return float(val_arr[0])
    order = np.lexsort((w_arr, val_arr))
    vs = val_arr[order]
    ws = w_arr[order]
    if n > max_n:
        idx = np.linspace(0, n - 1, max_n, dtype=np.int64)
        vs = vs[idx]
        ws = ws[idx]
    tot = float(np.sum(ws))
    if tot <= 0.0:
        return float(np.quantile(vs, q))
    cw = (np.cumsum(ws) - 0.5 * ws) / tot
    return float(np.interp(q, cw, vs))


def _extract_cdf_payload(
    cdf_obj: Any, n_expected: int, default_taus: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    if isinstance(cdf_obj, dict) and "Q" in cdf_obj:
        Q = np.asarray(cdf_obj["Q"], dtype=np.float64)
        if Q.ndim == 1:
            Q = Q.reshape(1, -1)
        if Q.shape[0] != n_expected:
            raise ValueError(f"Q rows ({Q.shape[0]}) != n_expected ({n_expected})")
        taus = np.asarray(cdf_obj.get("tau_grid", default_taus), dtype=np.float64)
        mu_hat = cdf_obj.get("mu_hat", None)
        if mu_hat is not None:
            mu_arr = np.asarray(mu_hat, dtype=np.float64).reshape(-1)
            if len(mu_arr) != n_expected:
                raise ValueError(f"mu_hat length ({len(mu_arr)}) != n_expected ({n_expected})")
        else:
            mu_arr = None
        return _enforce_monotone_rows(Q, min_val=1e-3, max_val=4320.0), taus, mu_arr

    if isinstance(cdf_obj, MonotoneCDFEvaluator):
        if cdf_obj.n_rows != n_expected:
            raise ValueError(f"Evaluator rows ({cdf_obj.n_rows}) != n_expected ({n_expected})")
        return cdf_obj.Q.copy(), cdf_obj.tau_grid.copy(), None

    if callable(cdf_obj):
        if hasattr(cdf_obj, "Q") and hasattr(cdf_obj, "tau_grid"):
            Q_raw_attr = np.asarray(cdf_obj.Q, dtype=np.float64)
            if Q_raw_attr.ndim == 1:
                Q_raw_attr = Q_raw_attr.reshape(1, -1)
            if Q_raw_attr.shape[0] != n_expected:
                raise ValueError(f"Callable Q rows ({Q_raw_attr.shape[0]}) != n_expected ({n_expected})")
            Q = _enforce_monotone_rows(Q_raw_attr, min_val=1e-3, max_val=4320.0)
            taus = np.asarray(cdf_obj.tau_grid, dtype=np.float64)
            return Q, taus, None
        taus = default_taus.copy()
        grid = np.concatenate(
            [
                np.geomspace(0.05, 10.0, 25),
                np.linspace(12.0, 1200.0, 200),
                np.linspace(1215.0, 4320.0, 208),
            ]
        )
        vals = np.column_stack([cdf_obj(np.full(n_expected, g, dtype=np.float64)) for g in grid])
        Q = np.empty((n_expected, len(taus)), dtype=np.float64)
        for i in range(n_expected):
            Q[i] = np.interp(taus, vals[i], grid)
        return _enforce_monotone_rows(Q, min_val=1e-3, max_val=4320.0), taus, None

    raise TypeError(f"Unsupported cdf object type: {type(cdf_obj)}")


def _extract_vol(meta_df: pd.DataFrame) -> np.ndarray | None:
    for col in ("causal_carrier_prev24h_vol", "prev24h_vol", "vol"):
        if col in meta_df.columns:
            arr = pd.to_numeric(meta_df[col], errors="coerce").to_numpy(dtype=np.float64)
            if np.any(np.isfinite(arr) & (arr > 0.0)):
                return arr
    return None


def _cfg_get(cfg: Any, key: str, default: Any) -> Any:
    if cfg is None:
        return default
    if isinstance(cfg, dict):
        return cfg.get(key, default)
    return getattr(cfg, key, default)


def _fit_asymmetric_cqr_and_drift(
    Q_oof: np.ndarray,
    taus: np.ndarray,
    y_oof: np.ndarray,
    carriers_oof: np.ndarray,
    vol_oof: np.ndarray | None,
    fold_oof: np.ndarray | None,
    *,
    damp_pos: float,
    damp_neg: float,
    m0: float,
    recent_fold_weight: float,
    surge_alpha: float,
    surge_thresh: float,
    pkg_oof: np.ndarray | None = None,
    pay_time_oof: np.ndarray | None = None,
    sample_weight_oof: np.ndarray | None = None,
    block_drift_scale: float = 0.72,
    drift_floor_ratio: float = 0.60,
    surge_tail_floor_w: float = 1.0,
) -> dict[str, Any]:
    Q_oof = np.asarray(Q_oof, dtype=np.float64)
    y_oof = np.asarray(y_oof, dtype=np.float64)
    carriers_oof = np.asarray(carriers_oof, dtype=object)
    if vol_oof is not None:
        vol_oof = np.asarray(vol_oof, dtype=np.float64)
    if fold_oof is not None:
        fold_oof = np.asarray(fold_oof, dtype=np.int32)
    if pkg_oof is not None:
        pkg_oof = np.asarray(pkg_oof, dtype=str)
    sw_oof: np.ndarray | None = None
    if sample_weight_oof is not None and len(sample_weight_oof) == len(y_oof):
        sw_oof = np.clip(
            np.nan_to_num(np.asarray(sample_weight_oof, dtype=np.float64), nan=1.0, posinf=10.0, neginf=0.05),
            0.05,
            10.0,
        )
    day_int_oof: np.ndarray | None = None
    if pay_time_oof is not None:
        pt_s = pd.Series(pd.to_datetime(pay_time_oof, errors="coerce"))
        if bool(pt_s.notna().any()):
            pt_min = pt_s.min()
            day_int_oof = (
                ((pt_s - pt_min).dt.total_seconds() // 86400.0)
                .fillna(-1.0)
                .to_numpy(dtype=np.int64)
            )

    fin_y = np.isfinite(y_oof) & np.all(np.isfinite(Q_oof), axis=1)
    if not np.all(fin_y):
        Q_oof = Q_oof[fin_y]
        y_oof = y_oof[fin_y]
        carriers_oof = carriers_oof[fin_y]
        if vol_oof is not None:
            vol_oof = vol_oof[fin_y]
        if fold_oof is not None:
            fold_oof = fold_oof[fin_y]
        if pkg_oof is not None:
            pkg_oof = pkg_oof[fin_y]
        if sw_oof is not None:
            sw_oof = sw_oof[fin_y]
        if day_int_oof is not None:
            day_int_oof = day_int_oof[fin_y]

    n, k = Q_oof.shape
    if n == 0:
        return {
            "delta_glob": np.zeros(k, dtype=np.float64),
            "carrier_deltas": {},
            "carrier_vol_ref": {},
            "global_vol_ref": 1.0,
            "carrier_counts": {},
            "drift_r_glob": 0.010,
            "drift_s_glob": 0.006,
            "carrier_drift_r": {},
            "carrier_drift_s": {},
            "carrier_oof_upper_spread": {},
            "carrier_oof_rec_qmean": {},
            "tail_scale": 1.0,
            "surge_alpha": surge_alpha,
            "surge_thresh": surge_thresh,
            "surge_tail_floor_w": surge_tail_floor_w,
        }

    if n > 1:
        canon = _canonical_sort_order(Q_oof, pkg_nos=pkg_oof, extra=y_oof)
        Q_oof = Q_oof[canon]
        y_oof = y_oof[canon]
        carriers_oof = carriers_oof[canon]
        if vol_oof is not None:
            vol_oof = vol_oof[canon]
        if fold_oof is not None:
            fold_oof = fold_oof[canon]
        if sw_oof is not None:
            sw_oof = sw_oof[canon]
        if day_int_oof is not None:
            day_int_oof = day_int_oof[canon]

    w_cal = np.ones(n, dtype=np.float64)
    if fold_oof is not None:
        valid_folds = np.unique(fold_oof[fold_oof >= 0])
        if len(valid_folds) >= 2:
            max_f = int(np.max(valid_folds))
            w_cal = np.where(fold_oof == max_f, float(recent_fold_weight), 1.0 - float(recent_fold_weight))
            w_cal = np.clip(w_cal, 1e-3, 1.0)
    if sw_oof is not None:
        w_cal = w_cal * sw_oof
        mean_wc = float(np.mean(w_cal))
        if mean_wc > 1e-9:
            w_cal = w_cal / mean_wc

    res_all = y_oof[:, None] - Q_oof
    delta_glob = np.zeros(k, dtype=np.float64)
    for j, tau in enumerate(taus):
        raw_d = _weighted_quantile(res_all[:, j], w_cal, float(tau))
        damp = damp_pos if raw_d >= 0.0 else damp_neg
        delta_glob[j] = float(np.clip(damp * raw_d, -20.0, 45.0))

    idx_90 = int(np.argmin(np.abs(taus - 0.90)))
    idx_97 = int(np.argmin(np.abs(taus - 0.97)))

    carrier_deltas: dict[str, np.ndarray] = {}
    carrier_vol_ref: dict[str, float] = {}
    carrier_counts: dict[str, int] = {}
    carrier_drift_r: dict[str, float] = {}
    carrier_drift_s: dict[str, float] = {}
    carrier_oof_upper_spread: dict[str, np.ndarray] = {}
    carrier_oof_rec_qmean: dict[str, np.ndarray] = {}
    all_dr: list[float] = []
    all_ds: list[float] = []

    for c_val in np.unique(carriers_oof):
        mask = carriers_oof == c_val
        n_g = int(np.sum(mask))
        c_key = str(c_val)
        carrier_counts[c_key] = n_g
        if n_g == 0:
            continue

        shrink = float(n_g) / (float(n_g) + float(m0))
        res_g = res_all[mask]
        y_g = y_oof[mask]
        Q_g = Q_oof[mask]
        w_g = w_cal[mask]

        d_g = np.empty(k, dtype=np.float64)
        for j, tau in enumerate(taus):
            raw_dg = _weighted_quantile(res_g[:, j], w_g, float(tau))
            damp_g = damp_pos if raw_dg >= 0.0 else damp_neg
            glob_raw = delta_glob[j] / max(damp_pos if delta_glob[j] >= 0.0 else damp_neg, 1e-6)
            eb_dg = shrink * raw_dg + (1.0 - shrink) * glob_raw
            damp = damp_pos if eb_dg >= 0.0 else damp_neg
            d_g[j] = float(np.clip(damp * eb_dg, -20.0, 45.0))
        carrier_deltas[c_key] = d_g

        # Recent-fold carrier OOF quantile baseline & upper-tail spread above q90 (for surge spread floor & IPCW align)
        if fold_oof is not None and np.any(fold_oof[mask] >= 0):
            max_fc = int(np.max(fold_oof[mask]))
            rec_mc = fold_oof[mask] == max_fc
            Q_g_rec = Q_g[rec_mc] if int(np.sum(rec_mc)) >= 30 else Q_g
        else:
            Q_g_rec = Q_g
        if len(Q_g_rec) >= 30:
            carrier_oof_rec_qmean[c_key] = np.mean(Q_g_rec, axis=0)
            carrier_oof_upper_spread[c_key] = np.maximum(
                np.median(Q_g_rec - Q_g_rec[:, idx_90 : idx_90 + 1], axis=0), 0.0
            )

        if vol_oof is not None:
            if fold_oof is not None and np.any(fold_oof[mask] >= 0):
                max_f = int(np.max(fold_oof[mask]))
                v_sub = vol_oof[mask & (fold_oof == max_f)]
            else:
                v_sub = vol_oof[mask]
            fin_v = v_sub[np.isfinite(v_sub) & (v_sub > 0.0)]
            if len(fin_v) > 0:
                carrier_vol_ref[c_key] = float(np.mean(fin_v))

        r_blocks: list[float] = []
        s_blocks: list[float] = []
        c_valid_folds = np.unique(fold_oof[mask][fold_oof[mask] >= 0]) if fold_oof is not None else np.empty(0, dtype=np.int32)
        if fold_oof is not None and len(c_valid_folds) >= 2:
            for fv in c_valid_folds:
                fm = fold_oof[mask] == fv
                if int(np.sum(fm)) >= 50:
                    t_base = np.maximum(Q_g[fm, idx_90] + d_g[idx_90], Q_g[fm, idx_97] + d_g[idx_97] - 24.0)
                    r_blocks.append(float(np.mean(y_g[fm] <= t_base)))
                    s_blocks.append(float(np.mean((y_g[fm] - t_base) > 24.0)))
        elif n_g >= 400:
            step = n_g // 4
            for b in range(4):
                sl = slice(b * step, (b + 1) * step if b < 3 else n_g)
                t_base = np.maximum(Q_g[sl, idx_90] + d_g[idx_90], Q_g[sl, idx_97] + d_g[idx_97] - 24.0)
                r_blocks.append(float(np.mean(y_g[sl] <= t_base)))
                s_blocks.append(float(np.mean((y_g[sl] - t_base) > 24.0)))

        # Permutation-invariant 3-day temporal-block drift to prevent 2-fold std collapse (e.g. LSP_0006/0004/0008)
        dr_block_est = 0.0
        ds_block_est = 0.0
        if day_int_oof is not None and block_drift_scale > 0.0:
            dg_days = day_int_oof[mask]
            valid_d = dg_days >= 0
            if int(np.sum(valid_d)) >= 80:
                b3 = dg_days[valid_d] // 3
                y_vd = y_g[valid_d]
                q_vd = Q_g[valid_d]
                t_vd = np.maximum(q_vd[:, idx_90] + d_g[idx_90], q_vd[:, idx_97] + d_g[idx_97] - 24.0)
                rb3: list[float] = []
                sb3: list[float] = []
                for bv in np.unique(b3):
                    mb = b3 == bv
                    if int(np.sum(mb)) >= 40:
                        rb3.append(float(np.mean(y_vd[mb] <= t_vd[mb])))
                        sb3.append(float(np.mean((y_vd[mb] - t_vd[mb]) > 24.0)))
                if len(rb3) >= 2:
                    dr_block_est = float(np.std(rb3)) * float(block_drift_scale)
                    ds_block_est = float(np.std(sb3)) * float(block_drift_scale)

        if len(r_blocks) >= 2 or dr_block_est > 0.0 or ds_block_est > 0.0:
            dr_g = max(float(np.std(r_blocks)) if len(r_blocks) >= 2 else 0.0, dr_block_est)
            ds_g = max(float(np.std(s_blocks)) if len(s_blocks) >= 2 else 0.0, ds_block_est)
            carrier_drift_r[c_key] = dr_g
            carrier_drift_s[c_key] = ds_g
            all_dr.append(dr_g)
            all_ds.append(ds_g)

    global_vol_ref = 1.0
    if vol_oof is not None:
        fin = vol_oof[np.isfinite(vol_oof) & (vol_oof > 0.0)]
        if len(fin) > 0:
            global_vol_ref = float(np.mean(fin))

    drift_r_glob = float(np.clip(np.median(all_dr) if all_dr else 0.010, 0.005, 0.030))
    drift_s_glob = float(np.clip(np.median(all_ds) if all_ds else 0.006, 0.003, 0.015))
    if drift_floor_ratio > 0.0:
        r_floor = float(drift_floor_ratio) * drift_r_glob
        s_floor = float(drift_floor_ratio) * drift_s_glob
        for c_key in list(carrier_drift_r.keys()):
            carrier_drift_r[c_key] = max(carrier_drift_r[c_key], r_floor)
            carrier_drift_s[c_key] = max(carrier_drift_s[c_key], s_floor)

    q_top_oof = Q_oof[:, -1]
    if len(taus) >= 2:
        p_hi = max(1.0 - float(taus[-1]), 1e-5)
        dp_top = max(float(taus[-1] - taus[-2]), 1e-4)
        dq_top = np.maximum(Q_oof[:, -1] - Q_oof[:, -2], 1.0)
        exc_mask = y_oof > q_top_oof
        if int(np.sum(exc_mask)) >= 30 and float(np.mean(q_top_oof)) > 20.0:
            emp_mean_exc = float(np.mean(y_oof[exc_mask] - q_top_oof[exc_mask]))
            base_sig = float(np.mean((p_hi / dp_top) * dq_top))
            implied_scale = (emp_mean_exc * (1.0 - 0.40)) / max(base_sig, 1.0)
            tail_scale = float(np.clip(implied_scale, 0.85, 1.35))
        else:
            tail_scale = 1.0
    else:
        tail_scale = 1.0

    return {
        "delta_glob": delta_glob,
        "carrier_deltas": carrier_deltas,
        "carrier_vol_ref": carrier_vol_ref,
        "global_vol_ref": global_vol_ref,
        "carrier_counts": carrier_counts,
        "drift_r_glob": drift_r_glob,
        "drift_s_glob": drift_s_glob,
        "carrier_drift_r": carrier_drift_r,
        "carrier_drift_s": carrier_drift_s,
        "carrier_oof_upper_spread": carrier_oof_upper_spread,
        "carrier_oof_rec_qmean": carrier_oof_rec_qmean,
        "tail_scale": tail_scale,
        "surge_alpha": surge_alpha,
        "surge_thresh": surge_thresh,
        "surge_tail_floor_w": surge_tail_floor_w,
    }


def _apply_cqr_to_target(
    Q_tgt: np.ndarray,
    taus: np.ndarray,
    carriers_tgt: np.ndarray,
    vol_tgt: np.ndarray | None,
    cal_state: dict[str, Any],
    *,
    ipcw_align_alpha: float = 0.0,
    ipcw_align_cap: float = 6.0,
) -> tuple[np.ndarray, dict[str, float]]:
    Q_cal = Q_tgt.copy()
    idx_50 = int(np.argmin(np.abs(taus - 0.50)))
    idx_90 = int(np.argmin(np.abs(taus - 0.90)))
    upper_mask = taus >= 0.70
    tail_gt90_mask = taus > 0.90

    delta_glob = cal_state["delta_glob"]
    carrier_deltas = cal_state["carrier_deltas"]
    carrier_vol_ref = cal_state["carrier_vol_ref"]
    global_vol_ref = cal_state["global_vol_ref"]
    carrier_oof_upper_spread = cal_state.get("carrier_oof_upper_spread", {})
    carrier_oof_rec_qmean = cal_state.get("carrier_oof_rec_qmean", {})
    surge_alpha = float(cal_state.get("surge_alpha", 0.08))
    surge_thresh = float(cal_state.get("surge_thresh", 1.35))
    surge_tail_floor_w = float(cal_state.get("surge_tail_floor_w", 1.0))

    carrier_vol_ratios: dict[str, float] = {}
    for c_val in np.unique(carriers_tgt):
        mask = carriers_tgt == c_val
        c_key = str(c_val)
        d_g = carrier_deltas.get(c_key, delta_glob)
        Q_raw_g = Q_cal[mask]

        # Optional test-stage IPCW-vs-uncensored baseline alignment: restore downward body/quantile gap
        # when OOF models had IPCW upweighting and full-data uncensored test models do not.
        if ipcw_align_alpha > 0.0 and c_key in carrier_oof_rec_qmean and len(Q_raw_g) >= 50:
            q_rec_m = carrier_oof_rec_qmean[c_key]
            q_tgt_m = np.mean(Q_raw_g, axis=0)
            gap_50 = max(0.0, float(q_rec_m[idx_50] - q_tgt_m[idx_50]))
            gap_vec = np.maximum(0.0, q_rec_m - q_tgt_m)
            align_shift = float(ipcw_align_alpha) * np.minimum(
                float(ipcw_align_cap), np.maximum(gap_vec, gap_50)
            )
            Q_raw_g = Q_raw_g + align_shift[None, :]

        Q_g = Q_raw_g + d_g[None, :]

        vol_ratio_mean = 1.0
        if vol_tgt is not None and c_key in carrier_vol_ref:
            ref_v = max(float(carrier_vol_ref.get(c_key, global_vol_ref)), 1.0)
            v_g = vol_tgt[mask]
            fin_v = np.where(np.isfinite(v_g) & (v_g > 0.0), v_g, ref_v)
            row_ratios = fin_v / ref_v
            vol_ratio_mean = float(np.mean(np.sort(row_ratios)))
            # Prevent unseen-warehouse extreme-tail under-dispersion during structural surge (e.g., LSP_0001 WH5+MC3)
            if (
                surge_tail_floor_w > 0.0
                and vol_ratio_mean > surge_thresh
                and c_key in carrier_oof_upper_spread
                and np.any(tail_gt90_mask)
            ):
                sp_floor = surge_tail_floor_w * carrier_oof_upper_spread[c_key][tail_gt90_mask]
                Q_g[:, tail_gt90_mask] = np.maximum(
                    Q_g[:, tail_gt90_mask],
                    Q_g[:, idx_90 : idx_90 + 1] + sp_floor[None, :],
                )
            surge_row = np.where(
                row_ratios > surge_thresh,
                1.0 + surge_alpha * np.log(np.clip(row_ratios, 1.0, 5.0)),
                1.0,
            )
            if np.any(surge_row > 1.0):
                med_g = Q_g[:, idx_50 : idx_50 + 1]
                spread = np.maximum(Q_g[:, upper_mask] - med_g, 0.0)
                Q_g[:, upper_mask] = med_g + spread * surge_row[:, None]

        carrier_vol_ratios[c_key] = vol_ratio_mean
        Q_cal[mask] = Q_g

    Q_cal = _enforce_monotone_rows(Q_cal, min_val=1e-3, max_val=4320.0)
    return Q_cal, carrier_vol_ratios


def _build_package_candidate_grid(Q_chunk: np.ndarray, taus: np.ndarray) -> np.ndarray:
    """Build deterministic (Nc, M) candidate commitment grid in [L_i, U_i] per package."""
    q0 = Q_chunk[:, 0]
    q_top = Q_chunk[:, -1]

    idx_50 = int(np.argmin(np.abs(taus - 0.50)))
    idx_70 = int(np.argmin(np.abs(taus - 0.70)))
    q50 = Q_chunk[:, idx_50]
    q70 = Q_chunk[:, idx_70]

    L_i = np.where(q0 > 2.0, np.maximum(1.0, 0.5 * q0), np.maximum(1e-3, 0.5 * q0))
    U_i = np.minimum(4320.0, np.maximum(q_top * 1.35, q_top + 160.0))
    U_i = np.maximum(U_i, L_i + 1.0)

    lo_focus = np.maximum(L_i, np.minimum(q50, q70 - 24.0))
    hi_focus = np.minimum(U_i, np.maximum(q_top + 60.0, q_top * 1.12))
    hi_focus = np.maximum(hi_focus, lo_focus + 1e-2)

    w_pre = np.linspace(0.0, 1.0, 4, dtype=np.float64)[:-1]
    w_mid = np.linspace(0.0, 1.0, 48, dtype=np.float64)
    w_post = np.linspace(0.0, 1.0, 9, dtype=np.float64)[1:]

    g_pre = L_i[:, None] + w_pre[None, :] * (lo_focus - L_i)[:, None]
    g_mid = lo_focus[:, None] + w_mid[None, :] * (hi_focus - lo_focus)[:, None]
    g_post = hi_focus[:, None] + w_post[None, :] * (U_i - hi_focus)[:, None]

    q_shift = np.clip(Q_chunk - 24.0, L_i[:, None], U_i[:, None])
    grid = np.concatenate([g_pre, g_mid, g_post, Q_chunk, q_shift], axis=1)
    grid.sort(axis=1)
    return np.clip(grid, L_i[:, None], U_i[:, None])


def _solve_carrier_lagrangian_2d(
    t_grid: np.ndarray,
    F_t: np.ndarray,
    F_t24: np.ndarray,
    nu: float,
    dual_cap: float,
    r_target: float,
    s_target: float,
    n_bisect: int = 26,
) -> tuple[np.ndarray, float, float]:
    """Solve per-carrier (lambda_tilde, gamma_tilde) in [0, dual_cap]^2 via 2-stage 1D bisection."""
    cap = float(max(dual_cap, 0.0))
    rows = np.arange(len(t_grid))

    def _eval_dual(lam: float, gam: float) -> tuple[np.ndarray, float, float]:
        obj = nu * t_grid - lam * F_t - gam * F_t24
        idx = np.argmin(obj, axis=1)
        t_sel = t_grid[rows, idx]
        r_exp = float(np.mean(F_t[rows, idx]))
        s_exp = float(1.0 - np.mean(F_t24[rows, idx]))
        return t_sel, r_exp, s_exp

    _, _, s_zero = _eval_dual(0.0, 0.0)
    if s_zero <= s_target or cap <= 0.0:
        gam_star = 0.0
    else:
        _, _, s_max = _eval_dual(0.0, cap)
        if s_max > s_target:
            gam_star = cap
        else:
            lo, hi = 0.0, cap
            for _ in range(n_bisect):
                mid = 0.5 * (lo + hi)
                _, _, s_mid = _eval_dual(0.0, mid)
                if s_mid <= s_target:
                    hi = mid
                else:
                    lo = mid
            gam_star = hi

    t_out, r_curr, _ = _eval_dual(0.0, gam_star)
    if r_curr >= r_target or cap <= 0.0:
        lam_star = 0.0
    else:
        _, r_max, _ = _eval_dual(cap, gam_star)
        if r_max < r_target:
            lam_star = cap
            t_out, _, _ = _eval_dual(lam_star, gam_star)
        else:
            lo, hi = 0.0, cap
            for _ in range(n_bisect):
                mid = 0.5 * (lo + hi)
                _, r_mid, _ = _eval_dual(mid, gam_star)
                if r_mid >= r_target:
                    hi = mid
                else:
                    lo = mid
            lam_star = hi
            t_out, _, _ = _eval_dual(lam_star, gam_star)

    return t_out, lam_star, gam_star


def _precompute_carrier_grids(
    ev: MonotoneCDFEvaluator,
    Q_c: np.ndarray,
    taus: np.ndarray,
    idx_sub: np.ndarray,
    chunk_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_sub = len(idx_sub)
    Q_sub = Q_c[idx_sub]
    L0_sub = ev.L0[idx_sub]
    sig_sub = ev.sigma_tail[idx_sub]
    t_grid = _build_package_candidate_grid(Q_sub, taus)
    m = t_grid.shape[1]
    F_t = np.empty((n_sub, m), dtype=np.float64)
    F_t24 = np.empty((n_sub, m), dtype=np.float64)
    for start in range(0, n_sub, chunk_size):
        end = min(n_sub, start + chunk_size)
        F_t[start:end] = ev._eval_chunk(Q_sub[start:end], L0_sub[start:end], sig_sub[start:end], t_grid[start:end])
        F_t24[start:end] = ev._eval_chunk(
            Q_sub[start:end], L0_sub[start:end], sig_sub[start:end], t_grid[start:end] + default_config.SEVERE_OVER_HOURS
        )
    return t_grid, F_t, F_t24


def _apply_dual_to_carrier_full(
    ev: MonotoneCDFEvaluator,
    Q_c: np.ndarray,
    taus: np.ndarray,
    idx_all: np.ndarray,
    nu: float,
    lam: float,
    gam: float,
    chunk_size: int = 4096,
) -> np.ndarray:
    n_g = len(idx_all)
    out = np.empty(n_g, dtype=np.float64)
    for start in range(0, n_g, chunk_size):
        end = min(n_g, start + chunk_size)
        sub_idx = idx_all[start:end]
        Q_sub = Q_c[sub_idx]
        L0_sub = ev.L0[sub_idx]
        sig_sub = ev.sigma_tail[sub_idx]
        t_g = _build_package_candidate_grid(Q_sub, taus)
        F_t = ev._eval_chunk(Q_sub, L0_sub, sig_sub, t_g)
        F_t24 = ev._eval_chunk(Q_sub, L0_sub, sig_sub, t_g + default_config.SEVERE_OVER_HOURS)
        obj = nu * t_g - lam * F_t - gam * F_t24
        best = np.argmin(obj, axis=1)
        out[start:end] = t_g[np.arange(len(sub_idx)), best]
    return out


def calibrate_and_optimize(
    cdf_oof: Any,
    meta_oof: pd.DataFrame | dict[str, Any] | None,
    y_oof: np.ndarray | list[float] | None,
    cdf_target: Any,
    meta_target: pd.DataFrame | dict[str, Any],
    config: Any = None,
) -> np.ndarray:
    """
    Out-of-time causal CDF calibration + Per-Carrier Lagrangian Dual + Stochastic Newsvendor Optimizer.

    Deterministic, supports dict or callable CDF inputs, handles minimal meta frames
    (['pkg_no', 'lgs_company_nm']), protects small/surging carriers, and handles Regime 1 & Regime 2.
    """
    default_taus = np.asarray(_cfg_get(config, "TAU_GRID", default_config.TAU_GRID), dtype=np.float64)
    meta_tgt_df = meta_target if isinstance(meta_target, pd.DataFrame) else pd.DataFrame(meta_target)
    n_tgt = len(meta_tgt_df)
    if n_tgt == 0:
        return np.empty(0, dtype=np.float64)

    Q_tgt, taus_tgt, mu_tgt = _extract_cdf_payload(cdf_target, n_tgt, default_taus)
    carriers_tgt = meta_tgt_df["lgs_company_nm"].astype(str).to_numpy(dtype=object)
    pkg_tgt = meta_tgt_df["pkg_no"].astype(str).to_numpy(dtype=str) if "pkg_no" in meta_tgt_df.columns else None
    vol_tgt = _extract_vol(meta_tgt_df)

    use_cqr = bool(_cfg_get(config, "use_cqr", True))
    damp_pos = float(_cfg_get(config, "damp_pos", 0.55))
    damp_neg = float(_cfg_get(config, "damp_neg", 0.15))
    m0 = float(_cfg_get(config, "eb_m0", 1000.0))
    recent_fold_weight = float(_cfg_get(config, "recent_fold_weight", 0.95))
    xi_tail = float(_cfg_get(config, "xi_tail", 0.40))
    tail_scale_override = _cfg_get(config, "tail_scale_override", None)
    newsvendor_scale = float(_cfg_get(config, "newsvendor_scale", 1.0))
    surge_alpha = float(_cfg_get(config, "surge_alpha", 0.08))
    surge_thresh = float(_cfg_get(config, "surge_thresh", 1.35))
    max_dual_solve_rows = int(_cfg_get(config, "max_dual_solve_rows", 40_000))
    tail_clf_blend = float(_cfg_get(config, "tail_clf_blend", 0.55))
    severe_buffer_scale = float(_cfg_get(config, "severe_buffer_scale", 1.0))
    closed_loop_sev_gain = float(_cfg_get(config, "closed_loop_sev_gain", 0.0))
    overcomp_relax_gain = float(_cfg_get(config, "overcomp_relax_gain", 0.0))
    tail3d_slowdown_weight = float(_cfg_get(config, "tail3d_slowdown_weight", 0.55))
    carrier_mean_guardrail_cap = float(_cfg_get(config, "carrier_mean_guardrail_cap", 0.0))
    block_drift_scale = float(_cfg_get(config, "block_drift_scale", 0.72))
    drift_floor_ratio = float(_cfg_get(config, "drift_floor_ratio", 0.60))
    surge_tail_floor_w = float(_cfg_get(config, "surge_tail_floor_w", 1.0))
    ipcw_align_alpha = float(_cfg_get(config, "ipcw_align_alpha", 0.0))
    ipcw_align_cap = float(_cfg_get(config, "ipcw_align_cap", 6.0))
    p_sev_tgt = None
    t0_sev_tgt = None
    if isinstance(cdf_target, dict) and "p_severe" in cdf_target and cdf_target["p_severe"] is not None:
        p_sev_tgt = np.asarray(cdf_target["p_severe"], dtype=np.float64)
        if "T0_severe" in cdf_target and cdf_target["T0_severe"] is not None:
            t0_sev_tgt = np.asarray(cdf_target["T0_severe"], dtype=np.float64)

    has_oof = (
        cdf_oof is not None
        and meta_oof is not None
        and y_oof is not None
        and len(y_oof) > 0
    )

    n_oof = 0
    sw_oof_arr: np.ndarray | None = None
    if has_oof:
        meta_oof_df = meta_oof if isinstance(meta_oof, pd.DataFrame) else pd.DataFrame(meta_oof)
        y_oof_arr = np.asarray(y_oof, dtype=np.float64)
        n_oof_raw = len(y_oof_arr)
        Q_oof, taus_oof, mu_oof = _extract_cdf_payload(cdf_oof, n_oof_raw, taus_tgt)
        if isinstance(cdf_oof, dict) and "sample_weight" in cdf_oof and cdf_oof["sample_weight"] is not None:
            sw_raw = np.asarray(cdf_oof["sample_weight"], dtype=np.float64).reshape(-1)
            if len(sw_raw) == n_oof_raw:
                sw_oof_arr = sw_raw
        finite_mask = np.isfinite(y_oof_arr)
        if mu_oof is not None:
            finite_mask = finite_mask & np.isfinite(mu_oof)
        if not np.all(finite_mask):
            y_oof_arr = y_oof_arr[finite_mask]
            Q_oof = Q_oof[finite_mask]
            if mu_oof is not None:
                mu_oof = mu_oof[finite_mask]
            if sw_oof_arr is not None:
                sw_oof_arr = sw_oof_arr[finite_mask]
            meta_oof_df = meta_oof_df.loc[finite_mask].reset_index(drop=True)
        n_oof = len(y_oof_arr)

    if n_oof > 0:
        carriers_oof = meta_oof_df["lgs_company_nm"].astype(str).to_numpy(dtype=object)
        pkg_oof = meta_oof_df["pkg_no"].astype(str).to_numpy(dtype=str) if "pkg_no" in meta_oof_df.columns else None
        vol_oof = _extract_vol(meta_oof_df)
        fold_oof = (
            pd.to_numeric(meta_oof_df["fold_idx"], errors="coerce").fillna(-1).to_numpy(dtype=np.int32)
            if "fold_idx" in meta_oof_df.columns
            else None
        )
        pay_time_oof = meta_oof_df["pay_time"].to_numpy() if "pay_time" in meta_oof_df.columns else None

        cal_state = _fit_asymmetric_cqr_and_drift(
            Q_oof=Q_oof,
            taus=taus_oof,
            y_oof=y_oof_arr,
            carriers_oof=carriers_oof,
            vol_oof=vol_oof,
            fold_oof=fold_oof,
            damp_pos=damp_pos,
            damp_neg=damp_neg,
            m0=m0,
            recent_fold_weight=recent_fold_weight,
            surge_alpha=surge_alpha,
            surge_thresh=surge_thresh,
            pkg_oof=pkg_oof,
            pay_time_oof=pay_time_oof,
            sample_weight_oof=sw_oof_arr,
            block_drift_scale=block_drift_scale,
            drift_floor_ratio=drift_floor_ratio,
            surge_tail_floor_w=surge_tail_floor_w,
        )
        if use_cqr:
            Q_cal, carrier_vol_ratios = _apply_cqr_to_target(
                Q_tgt=Q_tgt,
                taus=taus_tgt,
                carriers_tgt=carriers_tgt,
                vol_tgt=vol_tgt,
                cal_state=cal_state,
                ipcw_align_alpha=ipcw_align_alpha,
                ipcw_align_cap=ipcw_align_cap,
            )
        else:
            Q_cal = Q_tgt
            carrier_vol_ratios = {str(c): 1.0 for c in np.unique(carriers_tgt)}

        eff_tail_scale = float(tail_scale_override) if tail_scale_override is not None else float(cal_state["tail_scale"])
        mu_oof_bias = float(np.mean(np.sort(y_oof_arr)) - np.mean(np.sort(mu_oof))) if mu_oof is not None else 0.0
        y_oof_mean = float(np.mean(np.sort(y_oof_arr)))

        # V5 Empirical SLA Closed-Loop Residual + Late-Window 3d Slowdown + Over-Compliance Relaxation
        # (100% strictly causal on most recent prior OOF fold)
        carrier_cl_sev_excess: dict[str, float] = {}
        carrier_cl_overcomp_damp: dict[str, float] = {}
        if closed_loop_sev_gain > 0.0 or overcomp_relax_gain > 0.0:
            idx_90_oof = int(np.argmin(np.abs(taus_oof - default_config.ONTIME_TARGET)))
            idx_97_oof = int(np.argmin(np.abs(taus_oof - (1.0 - default_config.SEVERE_TARGET))))
            if fold_oof is not None and len(np.unique(fold_oof[fold_oof >= 0])) >= 1:
                rec_f = int(np.max(fold_oof))
                rec_mask = fold_oof == rec_f
            else:
                rec_mask = np.ones(n_oof, dtype=bool)
            Q_rec = Q_oof[rec_mask]
            y_rec = y_oof_arr[rec_mask]
            c_rec = carriers_oof[rec_mask]
            sw_rec = (
                np.clip(np.nan_to_num(sw_oof_arr[rec_mask], nan=1.0, posinf=10.0, neginf=0.05), 0.05, 10.0)
                if sw_oof_arr is not None
                else np.ones(len(y_rec), dtype=np.float64)
            )
            day_rec: np.ndarray | None = None
            if pay_time_oof is not None:
                pt_r = pd.Series(pd.to_datetime(pay_time_oof[rec_mask], errors="coerce"))
                if bool(pt_r.notna().any()):
                    day_rec = (
                        ((pt_r - pt_r.min()).dt.total_seconds() // 86400.0)
                        .fillna(-1.0)
                        .to_numpy(dtype=np.int64)
                    )
            d_glob = cal_state["delta_glob"]
            c_deltas = cal_state["carrier_deltas"]
            for c_val in np.unique(c_rec):
                mc = c_rec == c_val
                c_key = str(c_val)
                n_c = int(np.sum(mc))
                if n_c < 50:
                    continue
                d_g = c_deltas.get(c_key, d_glob) if use_cqr else np.zeros_like(d_glob)
                q90_c = Q_rec[mc, idx_90_oof] + d_g[idx_90_oof]
                q97_c = Q_rec[mc, idx_97_oof] + d_g[idx_97_oof]
                t0_c = np.maximum.reduce([q90_c, q97_c - default_config.SEVERE_OVER_HOURS, np.ones(n_c)])
                w_c = sw_rec[mc]
                w_c_sum = max(float(np.sum(w_c)), 1e-9)
                sev_ind = (y_rec[mc] > (t0_c + default_config.SEVERE_OVER_HOURS)).astype(np.float64)
                ont_ind = (y_rec[mc] <= t0_c).astype(np.float64)
                s_emp = float(np.sum(w_c * sev_ind) / w_c_sum)
                r_emp = float(np.sum(w_c * ont_ind) / w_c_sum)
                s_emp_eff = s_emp
                if day_rec is not None and tail3d_slowdown_weight > 0.0:
                    dc = day_rec[mc]
                    valid_dc = dc >= 0
                    if bool(np.any(valid_dc)):
                        max_dc = int(np.max(dc[valid_dc]))
                        m_t3 = valid_dc & (dc >= (max_dc - 2))
                        n_t3 = int(np.sum(m_t3))
                        if n_t3 >= 80:
                            w_t3_sum = max(float(np.sum(w_c[m_t3])), 1e-9)
                            s_tail3 = float(np.sum(w_c[m_t3] * sev_ind[m_t3]) / w_t3_sum)
                            eb_t3 = float(n_t3) / (float(n_t3) + 400.0)
                            s_tail3_eb = eb_t3 * s_tail3 + (1.0 - eb_t3) * s_emp
                            s_emp_eff = max(
                                s_emp,
                                (1.0 - tail3d_slowdown_weight) * s_emp + tail3d_slowdown_weight * s_tail3_eb,
                            )
                eb_w = float(n_c) / (float(n_c) + 1500.0)
                if closed_loop_sev_gain > 0.0:
                    carrier_cl_sev_excess[c_key] = eb_w * max(0.0, s_emp_eff - 0.028)
                # Strictly causal over-compliance relaxation: when a carrier simultaneously exhibits
                # extreme on-time surplus (r_emp > 0.955) and tiny severe tail (s_emp_eff < 0.014)
                # on the prior OOF fold (e.g. LSP_0003), gently trim excess Newsvendor padding.
                if overcomp_relax_gain > 0.0 and n_c >= 500 and s_emp_eff < 0.014 and r_emp > 0.955:
                    margin_s = float(np.clip((0.014 - s_emp_eff) / 0.014, 0.0, 1.0))
                    margin_r = float(np.clip((r_emp - 0.955) / 0.035, 0.0, 1.0))
                    relax_frac = eb_w * overcomp_relax_gain * min(margin_s, margin_r)
                    carrier_cl_overcomp_damp[c_key] = float(np.clip(1.0 - relax_frac, 0.45, 1.0))
    else:
        carrier_cl_sev_excess = {}
        carrier_cl_overcomp_damp = {}
        n_oof = 0
        cal_state = {
            "carrier_counts": {},
            "drift_r_glob": 0.010,
            "drift_s_glob": 0.006,
            "carrier_drift_r": {},
            "carrier_drift_s": {},
        }
        Q_cal = Q_tgt
        carrier_vol_ratios = {str(c): 1.0 for c in np.unique(carriers_tgt)}
        eff_tail_scale = float(tail_scale_override) if tail_scale_override is not None else 1.0
        mu_oof_bias = 0.0
        if mu_tgt is not None and np.any(np.isfinite(mu_tgt)):
            fin_mu = mu_tgt[np.isfinite(mu_tgt)]
            y_oof_mean = float(np.mean(np.sort(fin_mu)))
        else:
            y_oof_mean = float(np.mean(np.sort(Q_cal[:, int(np.argmin(np.abs(taus_tgt - 0.50)))])))

    ev = build_monotone_cdf_evaluator(
        Q_cal,
        taus_tgt,
        xi_tail=xi_tail,
        tail_scale=eff_tail_scale,
        min_val=1e-3,
        max_val=4320.0,
    )

    # V2 Stage-2 Tail Classifier Fusion: adjust per-package GPD tail scale & upper quantiles
    # to match calibrated P(Y > T0 + 24 | X) from the dedicated binary tail classifier
    if p_sev_tgt is not None and len(p_sev_tgt) == n_tgt and tail_clf_blend > 0.0:
        idx_90 = int(np.argmin(np.abs(taus_tgt - 0.90)))
        idx_97 = int(np.argmin(np.abs(taus_tgt - 0.97)))
        if t0_sev_tgt is None or len(t0_sev_tgt) != n_tgt:
            t0_ref = np.maximum.reduce(
                [Q_cal[:, idx_90], Q_cal[:, idx_97] - default_config.SEVERE_OVER_HOURS, np.ones(n_tgt, dtype=np.float64)]
            )
        else:
            t0_ref = t0_sev_tgt
        t_eval = (t0_ref + default_config.SEVERE_OVER_HOURS)[:, None]
        f_cdf = np.empty(n_tgt, dtype=np.float64)
        for st in range(0, n_tgt, 32_768):
            en = min(n_tgt, st + 32_768)
            f_cdf[st:en] = ev._eval_chunk(Q_cal[st:en], ev.L0[st:en], ev.sigma_tail[st:en], t_eval[st:en])[:, 0]
        p_cdf = np.clip(1.0 - f_cdf, 1e-4, 0.95)
        p_clf = np.clip(np.nan_to_num(p_sev_tgt, nan=0.03, posinf=0.95, neginf=1e-4), 1e-4, 0.95)
        p_fused = np.clip((1.0 - tail_clf_blend) * p_cdf + tail_clf_blend * p_clf, 1e-4, 0.95)
        # Within-carrier relative risk redistribution: packages with above-carrier-mean tail risk get expanded
        # upper-tail scale sigma_tail, while average/safe packages stay tight -> cuts pen_severe at near-zero ME cost!
        raw_ratio = p_fused / np.maximum(p_cdf, 1e-4)
        tail_mult = np.ones(n_tgt, dtype=np.float64)
        for c_val in np.unique(carriers_tgt):
            m_c = carriers_tgt == c_val
            r_c = raw_ratio[m_c]
            med_r = max(float(np.median(r_c)), 1e-4)
            # Normalize relative to carrier median so carrier-wide mean commitment is not double-inflated
            rel_r = r_c / med_r
            tail_mult[m_c] = np.clip(np.power(rel_r, 0.35), 0.90, 1.65)
        ev.sigma_tail = np.clip(ev.sigma_tail * tail_mult, 1.0, 900.0)
        # Apply gentle surgical quantile lift only to top-risk packages (tail_mult > 1.05) at tau >= 0.95
        idx_50 = int(np.argmin(np.abs(taus_tgt - 0.50)))
        hi_mask = taus_tgt >= 0.95
        if np.any(hi_mask):
            med = Q_cal[:, idx_50 : idx_50 + 1]
            lift = np.maximum(tail_mult - 1.05, 0.0) * 0.45
            Q_cal = Q_cal.copy()
            Q_cal[:, hi_mask] = med + np.maximum(Q_cal[:, hi_mask] - med, 0.0) * (1.0 + lift[:, None])
            Q_cal = _enforce_monotone_rows(Q_cal, min_val=1e-3, max_val=4320.0)
            ev.Q = Q_cal

    ontime_target = float(_cfg_get(config, "ONTIME_TARGET", default_config.ONTIME_TARGET))
    severe_target = float(_cfg_get(config, "SEVERE_TARGET", default_config.SEVERE_TARGET))
    penalty_weight = float(_cfg_get(config, "PENALTY_WEIGHT", default_config.PENALTY_WEIGHT))

    unique_carriers = sorted(np.unique(carriers_tgt).tolist())
    carrier_indices: dict[str, np.ndarray] = {}
    carrier_canon_indices: dict[str, np.ndarray] = {}
    carrier_solve_grids: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    carrier_shares: dict[str, float] = {}
    carrier_neff: dict[str, float] = {}

    for c_key in unique_carriers:
        idx_all = np.flatnonzero(carriers_tgt == c_key)
        pkg_c = None if pkg_tgt is None else pkg_tgt[idx_all]
        mu_c = None if mu_tgt is None else mu_tgt[idx_all]
        canon_pos = _canonical_sort_order(Q_cal[idx_all], pkg_nos=pkg_c, extra=mu_c)
        idx_canon = idx_all[canon_pos]
        carrier_indices[c_key] = idx_all
        carrier_canon_indices[c_key] = idx_canon
        n_g_tgt = len(idx_all)
        n_g_oof = int(cal_state["carrier_counts"].get(c_key, 0))

        if n_tgt < 100 and n_oof > 0 and n_g_oof > 0:
            w_g = float(n_g_oof) / float(n_oof)
        else:
            w_g = float(n_g_tgt) / float(n_tgt)
        carrier_shares[c_key] = max(w_g, 1e-6)

        if n_g_oof > 0:
            n_eff = 1.0 / (1.0 / float(n_g_oof) + 1.0 / float(max(n_g_tgt, 1)))
        else:
            n_eff = float(max(n_g_tgt, 1))
        carrier_neff[c_key] = n_eff

        if n_g_tgt <= max_dual_solve_rows:
            sub_idx = idx_canon
        else:
            step_pos = np.linspace(0, n_g_tgt - 1, max_dual_solve_rows, dtype=np.int64)
            sub_idx = idx_canon[step_pos]
        carrier_solve_grids[c_key] = _precompute_carrier_grids(ev, Q_cal, taus_tgt, sub_idx)

    def _solve_all_carriers(nu_val: float) -> np.ndarray:
        T_out = np.empty(n_tgt, dtype=np.float64)
        for c_key in unique_carriers:
            idx_all = carrier_indices[c_key]
            t_g, F_t, F_t24 = carrier_solve_grids[c_key]
            w_g = carrier_shares[c_key]
            eff_w = min(w_g, 0.05) if len(unique_carriers) == 1 else w_g
            dual_cap = penalty_weight / eff_w

            t_nom, lam_0, gam_0 = _solve_carrier_lagrangian_2d(
                t_g, F_t, F_t24, nu=nu_val, dual_cap=dual_cap,
                r_target=ontime_target, s_target=severe_target,
            )

            if newsvendor_scale > 0.0:
                n_eff = carrier_neff[c_key]
                dr = float(cal_state["carrier_drift_r"].get(c_key, cal_state["drift_r_glob"]))
                ds = float(cal_state["carrier_drift_s"].get(c_key, cal_state["drift_s_glob"]))
                vol_r = float(carrier_vol_ratios.get(c_key, 1.0))
                if vol_r > surge_thresh:
                    surge_extra = 0.004 * float(np.log(np.clip(vol_r, 1.0, 5.0)))
                    dr += surge_extra
                    ds += surge_extra

                sig_r = float(np.sqrt(0.09 / max(n_eff, 1.0) + dr * dr))
                sig_s = float(np.sqrt(0.0291 / max(n_eff, 1.0) + ds * ds))

                p_nv_s = float(np.clip(1.0 - (eff_w * gam_0) / penalty_weight, 0.50, 0.992))
                # Smooth, jump-free Newsvendor fractile for on-time constraint: uses true on-time shadow
                # price lam_0 when active, and caps gam_0 cleanly so severe-dual saturation (e.g. LSP_0006)
                # never collapses the on-time drift buffer or introduces a step discontinuity.
                if lam_0 > 0.0:
                    p_nv_r = float(np.clip(1.0 - (eff_w * lam_0) / penalty_weight, 0.50, 0.992))
                else:
                    r_eff_dual = min(gam_0, 0.08 * dual_cap)
                    p_nv_r = float(np.clip(1.0 - (eff_w * r_eff_dual) / penalty_weight, 0.50, 0.92))
                z_s = max(0.0, float(norm.ppf(p_nv_s)))
                z_r = max(0.0, float(norm.ppf(p_nv_r)))

                # Exact inverse-share severe protection: strictly 1.0x for major carriers (w_g >= 0.10, e.g. LSP_0006/0002/0007),
                # ramping smoothly via (sqrt(0.10 / w_g) - 1) ONLY for small-share carriers (w_g < 0.10) where the equal-weight
                # 500x severe penalty slope dominates their tiny global ME weight w_g.
                if severe_buffer_scale > 1.0 and eff_w < 0.10:
                    inv_excess = float(np.clip(np.sqrt(0.10 / max(eff_w, 0.005)) - 1.0, 0.0, 1.85))
                    eff_sev_scale = 1.0 + (severe_buffer_scale - 1.0) * inv_excess
                else:
                    eff_sev_scale = 1.0 if severe_buffer_scale >= 1.0 else severe_buffer_scale
                # Closed-loop empirical SLA excess & over-compliance relaxation:
                # top up ONLY uncovered residual beyond Newsvendor buffer, and gently relax excess buffer
                # for carriers with huge prior-fold safety surplus (e.g. LSP_0003).
                oc_damp = float(carrier_cl_overcomp_damp.get(c_key, 1.0))
                raw_cl_exc = float(carrier_cl_sev_excess.get(c_key, 0.0))
                nv_buf_s = float(newsvendor_scale * eff_sev_scale * oc_damp * z_s * sig_s)
                cl_extra_s = float(closed_loop_sev_gain * max(0.0, raw_cl_exc - nv_buf_s))
                delta_s = float(np.clip(nv_buf_s + cl_extra_s, 0.0, 0.028))
                delta_r = float(np.clip(newsvendor_scale * oc_damp * z_r * sig_r, 0.0, 0.035))

                r_tgt_safe = min(0.96, ontime_target + delta_r)
                s_tgt_safe = max(0.002, severe_target - delta_s)
                t_sub, lam_star, gam_star = _solve_carrier_lagrangian_2d(
                    t_g, F_t, F_t24, nu=nu_val, dual_cap=dual_cap,
                    r_target=r_tgt_safe, s_target=s_tgt_safe,
                )
            else:
                t_sub, lam_star, gam_star = t_nom, lam_0, gam_0

            if len(idx_all) <= max_dual_solve_rows:
                T_out[carrier_canon_indices[c_key]] = t_sub
            else:
                T_out[idx_all] = _apply_dual_to_carrier_full(
                    ev, Q_cal, taus_tgt, idx_all, nu=nu_val, lam=lam_star, gam=gam_star,
                )
        return T_out

    T_pred = _solve_all_carriers(nu_val=1.0)

    # V3 Per-Carrier Mean Drift Guardrail: prevent small carriers from runaway mean inflation
    # when no structural volume surge (vol_ratio <= surge_thresh) is present, while preserving package ranking.
    if carrier_mean_guardrail_cap > 1.0:
        idx_90_g = int(np.argmin(np.abs(taus_tgt - default_config.ONTIME_TARGET)))
        idx_97_g = int(np.argmin(np.abs(taus_tgt - (1.0 - default_config.SEVERE_TARGET))))
        T0_raw_all = np.maximum.reduce(
            [Q_tgt[:, idx_90_g], Q_tgt[:, idx_97_g] - default_config.SEVERE_OVER_HOURS, np.ones(n_tgt, dtype=np.float64)]
        )
        for c_key in unique_carriers:
            idx_all = carrier_indices[c_key]
            vol_r = float(carrier_vol_ratios.get(c_key, 1.0))
            eff_cap = carrier_mean_guardrail_cap * (1.0 + 0.12 * float(np.log(np.clip(vol_r, 1.0, 5.0)))) if vol_r > surge_thresh else carrier_mean_guardrail_cap
            raw_m = max(float(np.mean(T0_raw_all[idx_all])), 1.0)
            cur_m = float(np.mean(T_pred[idx_all]))
            max_allowed_m = raw_m * eff_cap
            if cur_m > max_allowed_m:
                # Smoothly compress excess shift above T0_raw_all so per-package tail ranking stays intact
                excess = T_pred[idx_all] - T0_raw_all[idx_all]
                cur_exc_m = float(np.mean(excess))
                tgt_exc_m = max_allowed_m - raw_m
                if cur_exc_m > 1e-6:
                    scale_f = np.clip(tgt_exc_m / cur_exc_m, 0.0, 1.0)
                    T_pred[idx_all] = T0_raw_all[idx_all] + excess * scale_f

    if mu_tgt is not None and np.all(np.isfinite(mu_tgt)):
        y_bar_est = float(np.mean(np.sort(mu_tgt))) + (mu_oof_bias if abs(mu_oof_bias) < 50.0 else 0.0)
    else:
        y_bar_est = y_oof_mean

    mean_t_pred = float(np.mean(np.sort(T_pred)))
    if mean_t_pred < y_bar_est - 1e-6:
        T_zero_nu = _solve_all_carriers(nu_val=0.0)
        if float(np.mean(np.sort(T_zero_nu))) >= y_bar_est:
            lo_nu, hi_nu = 0.0, 1.0
            for _ in range(12):
                mid_nu = 0.5 * (lo_nu + hi_nu)
                t_mid = _solve_all_carriers(nu_val=mid_nu)
                if float(np.mean(np.sort(t_mid))) >= y_bar_est:
                    lo_nu = mid_nu
                else:
                    hi_nu = mid_nu
            T_pred = _solve_all_carriers(nu_val=lo_nu)
        else:
            slack = y_bar_est - mean_t_pred
            T_pred = T_pred + slack

    min_floor = 1.0 if float(np.median(Q_cal)) > 10.0 else 1e-3
    return np.clip(np.nan_to_num(T_pred, nan=160.0, posinf=4319.0, neginf=min_floor), min_floor, 4319.0).astype(np.float64)


def calibrate_from_oof_artifacts(
    Q_target: np.ndarray,
    tau_grid: np.ndarray | list[float] | tuple[float, ...],
    mu_target: np.ndarray,
    meta_target: pd.DataFrame,
    *,
    artifacts_dir: Path | None = None,
    config: Any = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Load M3 OOF quantile/meta artifacts cleanly and run out-of-time M4 calibration."""
    art_dir = Path(artifacts_dir or default_config.ARTIFACTS_DIR)
    npz_path = art_dir / "m3_oof_quantiles.npz"
    meta_path = art_dir / "m3_oof_meta.parquet"

    cdf_tgt = {"Q": Q_target, "tau_grid": np.asarray(tau_grid, dtype=np.float64), "mu_hat": mu_target}

    if not npz_path.exists() or not meta_path.exists():
        T_pred = calibrate_and_optimize(None, None, None, cdf_tgt, meta_target, config=config)
        return T_pred, {"used_oof": False}

    with np.load(npz_path, allow_pickle=False) as z:
        Q_raw_oof = np.asarray(z["Q_raw"], dtype=np.float64)
        taus_oof = np.asarray(z["tau_grid"], dtype=np.float64)
        blend_weights = np.asarray(z["blend_weights"], dtype=np.float64) if "blend_weights" in z else None
        model_names = [str(m) for m in z["model_names"]] if "model_names" in z else []

    from src.models import ensemble

    meta_oof_df = pq.read_table(meta_path).to_pandas()
    mu_oof, _ = ensemble.quantiles_to_moments(Q_raw_oof, taus_oof)
    y_oof = meta_oof_df["y_total_hours"].to_numpy(dtype=np.float64)

    # Use recent folds (roll_sep03 & hold_sep12) for test calibration by excluding fold 0 truncation bias
    fold_arr = (
        pd.to_numeric(meta_oof_df["fold_idx"], errors="coerce").fillna(-1).to_numpy(dtype=np.int32)
        if "fold_idx" in meta_oof_df.columns
        else np.zeros(len(meta_oof_df), dtype=np.int32)
    )
    keep_mask = fold_arr >= 1 if int(np.max(fold_arr)) >= 2 else np.ones(len(meta_oof_df), dtype=bool)
    meta_cols = [
        c for c in ("pkg_no", "lgs_company_nm", "pay_time", "fold_idx", "causal_carrier_prev24h_vol")
        if c in meta_oof_df.columns
    ]
    meta_cal = meta_oof_df.loc[keep_mask, meta_cols].reset_index(drop=True)
    cdf_oof = {
        "Q": Q_raw_oof[keep_mask],
        "tau_grid": taus_oof,
        "mu_hat": mu_oof[keep_mask],
    }
    y_cal = y_oof[keep_mask]

    cal_cfg = {
        "use_cqr": True,
        "damp_pos": 0.55,
        "damp_neg": 0.15,
        "eb_m0": 1000.0,
        "recent_fold_weight": 0.95,
        "xi_tail": 0.40,
        "newsvendor_scale": 1.0,
        "surge_alpha": 0.08,
        "surge_thresh": 1.35,
    }
    if isinstance(config, dict):
        cal_cfg.update(config)

    T_pred = calibrate_and_optimize(
        cdf_oof=cdf_oof,
        meta_oof=meta_cal,
        y_oof=y_cal,
        cdf_target=cdf_tgt,
        meta_target=meta_target,
        config=cal_cfg,
    )
    info = {
        "used_oof": True,
        "n_oof_cal": int(len(y_cal)),
        "blend_weights": None if blend_weights is None else blend_weights.tolist(),
        "model_names": model_names,
    }
    return T_pred, info
