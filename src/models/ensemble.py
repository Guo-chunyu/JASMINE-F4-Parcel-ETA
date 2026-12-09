from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from scipy.optimize import minimize

from src import config


def _stable_carrier_seed(seed: int, carrier: str) -> int:
    """Derive a reproducible sampling seed independent of PYTHONHASHSEED."""
    digest = hashlib.sha256(str(carrier).encode("utf-8")).digest()
    return (int(seed) + int.from_bytes(digest[:8], "big")) % (2**64)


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


def enforce_monotone_quantiles(
    Q: np.ndarray,
    min_val: float = 1.0,
    max_val: float = 2159.0,
) -> np.ndarray:
    """Exact row-wise PAVA projection onto the monotone non-decreasing cone, clipped to [min_val, max_val]."""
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


def _weighted_pinball(y: np.ndarray, q_pred: np.ndarray, tau: float, w: np.ndarray | None = None) -> float:
    err = y - q_pred
    loss = np.maximum(tau * err, (tau - 1.0) * err)
    if w is None:
        return float(np.mean(loss))
    return float(np.sum(w * loss) / max(float(np.sum(w)), 1e-12))


def fit_quantile_blend_weights(
    Q_oof_list: list[np.ndarray],
    y_oof: np.ndarray,
    tau_grid: tuple[float, ...] | list[float] | np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
    l2_shrink: float = 0.05,
    max_fit_rows: int = 250_000,
    seed: int = config.RANDOM_SEED,
) -> np.ndarray:
    """Fit per-quantile convex simplex blend weights (M, K) minimizing pinball loss + L2 uniform shrinkage."""
    if not Q_oof_list:
        raise ValueError("Q_oof_list must be non-empty")
    m = len(Q_oof_list)
    q0 = np.asarray(Q_oof_list[0], dtype=np.float64)
    if q0.ndim != 2:
        raise ValueError(f"Q_oof entries must be 2D (N, K), got shape {q0.shape}")
    n, k = q0.shape
    taus = np.asarray(tau_grid if tau_grid is not None else config.TAU_GRID, dtype=np.float64)
    if len(taus) != k:
        raise ValueError(f"tau_grid length {len(taus)} != quantile columns {k}")

    if m == 1:
        return np.ones((1, k), dtype=np.float64)
    if n == 0:
        return np.full((m, k), 1.0 / float(m), dtype=np.float64)

    y_arr = np.asarray(y_oof, dtype=np.float64)
    if n > max_fit_rows:
        rng = np.random.default_rng(seed)
        idx = np.sort(rng.choice(n, size=max_fit_rows, replace=False))
        y_sub = y_arr[idx]
        w_sub = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)[idx]
        Q_subs = [np.asarray(Q, dtype=np.float64)[idx] for Q in Q_oof_list]
    else:
        y_sub = y_arr
        w_sub = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        Q_subs = [np.asarray(Q, dtype=np.float64) for Q in Q_oof_list]

    fin_mask = np.isfinite(y_sub)
    if w_sub is not None:
        fin_mask = fin_mask & np.isfinite(w_sub)
    for Q_s in Q_subs:
        if Q_s.shape != (len(y_sub), k):
            raise ValueError(f"Q_oof shape mismatch: expected {(len(y_sub), k)}, got {Q_s.shape}")
        fin_mask = fin_mask & np.all(np.isfinite(Q_s), axis=1)
    if not np.all(fin_mask):
        y_sub = y_sub[fin_mask]
        if w_sub is not None:
            w_sub = w_sub[fin_mask]
        Q_subs = [Q_s[fin_mask] for Q_s in Q_subs]
    if len(y_sub) == 0:
        return np.full((m, k), 1.0 / float(m), dtype=np.float64)

    if w_sub is not None:
        w_sub = np.clip(w_sub, 1e-6, 1e6)
        w_sub = w_sub / max(float(np.mean(w_sub)), 1e-12)

    W_raw = np.empty((m, k), dtype=np.float64)
    w_unif = np.full(m, 1.0 / float(m), dtype=np.float64)
    bounds = [(0.0, 1.0)] * m
    cons = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},)

    for j in range(k):
        tau = float(taus[j])
        cols = np.column_stack([Q_subs[i][:, j] for i in range(m)])
        unif_pred = cols @ w_unif
        base_pin = max(_weighted_pinball(y_sub, unif_pred, tau, w_sub), 1e-4)

        def _obj(w_vec: np.ndarray) -> float:
            pred = cols @ w_vec
            pin = _weighted_pinball(y_sub, pred, tau, w_sub) / base_pin
            reg = float(l2_shrink) * float(np.sum((w_vec - w_unif) ** 2))
            return pin + reg

        res = minimize(
            _obj,
            w_unif.copy(),
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"maxiter": 100, "ftol": 1e-7},
        )
        w_opt = np.clip(res.x if res.success else w_unif, 0.0, 1.0)
        s = float(np.sum(w_opt))
        W_raw[:, j] = w_opt / s if s > 0.0 else w_unif

    # Gentle [0.2, 0.6, 0.2] tri-diagonal smoothing across adjacent quantiles
    if k >= 3:
        W_smooth = W_raw.copy()
        for j in range(k):
            if j == 0:
                W_smooth[:, j] = 0.8 * W_raw[:, 0] + 0.2 * W_raw[:, 1]
            elif j == k - 1:
                W_smooth[:, j] = 0.2 * W_raw[:, k - 2] + 0.8 * W_raw[:, k - 1]
            else:
                W_smooth[:, j] = 0.2 * W_raw[:, j - 1] + 0.6 * W_raw[:, j] + 0.2 * W_raw[:, j + 1]
        W_smooth = np.clip(W_smooth, 0.0, 1.0)
        col_sums = np.maximum(np.sum(W_smooth, axis=0, keepdims=True), 1e-12)
        return W_smooth / col_sums
    return W_raw


def blend_quantiles(
    Q_list: list[np.ndarray] | tuple[np.ndarray, ...],
    weights: np.ndarray | list[float] | None = None,
    enforce_monotone: bool = True,
) -> np.ndarray:
    """Blend M quantile matrices (N, K) using uniform, 1D (M,), or 2D (M, K) simplex weights."""
    if not Q_list:
        raise ValueError("Q_list must be non-empty")
    mats = [np.asarray(Q, dtype=np.float64) for Q in Q_list]
    m = len(mats)
    for idx, mat in enumerate(mats):
        if mat.ndim != 2:
            raise ValueError(f"Q_list[{idx}] must be 2D (N, K), got shape {mat.shape}")
    n, k = mats[0].shape
    for mat in mats[1:]:
        if mat.shape != (n, k):
            raise ValueError(f"Shape mismatch in Q_list: expected {(n, k)}, got {mat.shape}")

    if weights is None:
        w = np.full((m, k), 1.0 / float(m), dtype=np.float64)
    else:
        w_arr = np.asarray(weights, dtype=np.float64)
        if not np.isfinite(w_arr).all():
            raise ValueError("weights must contain only finite values (no NaN or Inf)")
        if w_arr.ndim == 1:
            if len(w_arr) != m:
                raise ValueError(f"1D weights length {len(w_arr)} != {m}")
            w_norm = np.clip(w_arr, 0.0, None)
            s = float(np.sum(w_norm))
            w_norm = w_norm / s if s > 0.0 else np.full(m, 1.0 / float(m))
            w = np.repeat(w_norm[:, None], k, axis=1)
        elif w_arr.ndim == 2:
            if w_arr.shape != (m, k):
                raise ValueError(f"2D weights shape {w_arr.shape} != {(m, k)}")
            w = np.clip(w_arr, 0.0, None)
            s = np.sum(w, axis=0, keepdims=True)
            w = np.where(s > 0.0, w / np.maximum(s, 1e-12), 1.0 / float(m))
        else:
            raise ValueError("weights must be 1D (M,) or 2D (M, K)")

    Q_blend = np.zeros((n, k), dtype=np.float64)
    for i in range(m):
        pos_cols = w[i] > 0.0
        if np.any(pos_cols):
            Q_blend[:, pos_cols] += mats[i][:, pos_cols] * w[i][pos_cols][None, :]

    if enforce_monotone:
        return enforce_monotone_quantiles(Q_blend)
    return np.clip(np.nan_to_num(Q_blend, nan=160.0, posinf=2159.0, neginf=1.0), 1.0, 2159.0)


def quantiles_to_moments(
    Q: np.ndarray,
    tau_grid: tuple[float, ...] | list[float] | np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract conditional (mu_hat, sigma_hat) via piecewise-linear interior + exponential upper tail."""
    taus = np.asarray(tau_grid if tau_grid is not None else config.TAU_GRID, dtype=np.float64)
    Q_m = enforce_monotone_quantiles(Q)
    n, k = Q_m.shape
    if k != len(taus):
        raise ValueError(f"Q columns {k} != len(tau_grid) {len(taus)}")
    if k == 1:
        mu = Q_m[:, 0].copy()
        sig = np.full(n, 40.0, dtype=np.float64)
        return mu, sig

    # Lower tail [L0, q_0] with mass tau_0
    p_lo = float(taus[0])
    L0 = np.maximum(1.0, Q_m[:, 0] - np.maximum(0.5 * (Q_m[:, 1] - Q_m[:, 0]), 0.1 * Q_m[:, 0]))
    e1 = p_lo * 0.5 * (L0 + Q_m[:, 0])
    e2 = p_lo * (L0**2 + L0 * Q_m[:, 0] + Q_m[:, 0] ** 2) / 3.0

    # Interior bins [q_{j-1}, q_j]
    for j in range(1, k):
        dp = float(taus[j] - taus[j - 1])
        a = Q_m[:, j - 1]
        b = Q_m[:, j]
        e1 += dp * 0.5 * (a + b)
        e2 += dp * (a**2 + a * b + b**2) / 3.0

    # Exponential upper tail (q_{K-1}, inf) with mass 1 - tau_{K-1}
    p_hi = max(1.0 - float(taus[-1]), 1e-5)
    denom = max(float(np.log(max(1.0 - float(taus[-2]), 1e-6) / p_hi)), 1e-4)
    beta_hi = np.clip((Q_m[:, -1] - Q_m[:, -2]) / denom, 1.0, 250.0)
    q_top = Q_m[:, -1]
    e1 += p_hi * (q_top + beta_hi)
    e2 += p_hi * (q_top**2 + 2.0 * q_top * beta_hi + 2.0 * beta_hi**2)

    mu_hat = np.clip(e1, 1.0, 2160.0)
    var_hat = np.maximum(e2 - mu_hat**2, 1.0)
    sigma_hat = np.clip(np.sqrt(var_hat), 1.0, 600.0)
    return mu_hat, sigma_hat


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    val_arr = np.asarray(values, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    fin = np.isfinite(val_arr) & np.isfinite(w_arr)
    if not np.all(fin):
        val_arr = val_arr[fin]
        w_arr = w_arr[fin]
    if len(val_arr) == 0:
        return 0.0
    order = np.argsort(val_arr)
    vs = val_arr[order]
    ws = w_arr[order]
    cw = np.cumsum(ws)
    tot = float(cw[-1])
    if tot <= 0.0:
        return float(np.quantile(val_arr, q))
    cw = cw / tot
    return float(np.interp(q, cw, vs))


def fit_conformal_drift_calibrator(
    Q_ref: np.ndarray,
    y_ref: np.ndarray,
    carriers_ref: np.ndarray | list[str] | None,
    tau_grid: tuple[float, ...] | list[float] | np.ndarray | None = None,
    *,
    sample_weight: np.ndarray | None = None,
    vol_ref: np.ndarray | None = None,
    m0: float = 500.0,
    damp_factor: float = 0.70,
) -> dict[str, Any]:
    """Fit strictly causal Empirical-Bayes CQR + tail-temperature + surge calibrator from prior folds."""
    taus = np.asarray(tau_grid if tau_grid is not None else config.TAU_GRID, dtype=np.float64)
    Q_m = enforce_monotone_quantiles(Q_ref)
    n, k = Q_m.shape
    y_arr = np.asarray(y_ref, dtype=np.float64)
    w_arr = np.ones(n, dtype=np.float64) if sample_weight is None else np.clip(np.asarray(sample_weight, dtype=np.float64), 1e-6, 1e6)

    if n == 0:
        return {
            "tau_grid": taus,
            "delta_glob": np.zeros(k, dtype=np.float64),
            "carrier_deltas": {},
            "carrier_kappa": {},
            "carrier_vol_ref": {},
            "global_vol_ref": 1.0,
        }

    # Global damped CQR shift per quantile
    delta_glob = np.zeros(k, dtype=np.float64)
    for j, tau in enumerate(taus):
        res_j = y_arr - Q_m[:, j]
        raw_d = _weighted_quantile(res_j, w_arr, float(tau))
        delta_glob[j] = float(np.clip(damp_factor * raw_d, -40.0, 60.0))

    idx_50 = int(np.argmin(np.abs(taus - 0.50)))
    idx_97 = int(np.argmin(np.abs(taus - 0.97)))

    carrier_deltas: dict[str, np.ndarray] = {}
    carrier_kappa: dict[str, float] = {}
    carrier_vol_ref: dict[str, float] = {}

    if carriers_ref is not None:
        c_arr = np.asarray(carriers_ref, dtype=object)
        uniq_c = np.unique(c_arr)
        for c_val in uniq_c:
            mask = c_arr == c_val
            n_g = int(np.sum(mask))
            if n_g == 0:
                continue
            shrink = float(n_g) / (float(n_g) + float(m0))
            w_g = w_arr[mask]
            y_g = y_arr[mask]
            Q_g = Q_m[mask]

            d_g = np.empty(k, dtype=np.float64)
            for j, tau in enumerate(taus):
                raw_dg = damp_factor * _weighted_quantile(y_g - Q_g[:, j], w_g, float(tau))
                d_g[j] = float(np.clip(shrink * raw_dg + (1.0 - shrink) * delta_glob[j], -50.0, 80.0))
            carrier_deltas[str(c_val)] = d_g

            # Upper-tail spread temperature kappa_g
            med_g = Q_g[:, idx_50]
            obs_tail = _weighted_quantile(y_g - med_g, w_g, 0.97)
            pred_tail = max(float(np.mean(Q_g[:, idx_97] - med_g)), 10.0)
            raw_kappa = float(np.clip(obs_tail / pred_tail, 0.85, 1.35))
            # Blend gently around 1.0 (avoid double-counting with d_g)
            kappa_g = 1.0 + 0.35 * shrink * (raw_kappa - 1.0)
            carrier_kappa[str(c_val)] = float(np.clip(kappa_g, 0.90, 1.25))

            if vol_ref is not None:
                v_g = np.asarray(vol_ref, dtype=np.float64)[mask]
                fin_v = v_g[np.isfinite(v_g) & (v_g > 0.0)]
                if len(fin_v) > 0:
                    carrier_vol_ref[str(c_val)] = float(np.mean(fin_v))

    global_vol_ref = 1.0
    if vol_ref is not None:
        v_all = np.asarray(vol_ref, dtype=np.float64)
        fin = v_all[np.isfinite(v_all) & (v_all > 0.0)]
        if len(fin) > 0:
            global_vol_ref = float(np.mean(fin))

    return {
        "tau_grid": taus,
        "delta_glob": delta_glob,
        "carrier_deltas": carrier_deltas,
        "carrier_kappa": carrier_kappa,
        "carrier_vol_ref": carrier_vol_ref,
        "global_vol_ref": global_vol_ref,
    }


def apply_conformal_drift_calibration(
    Q_eval: np.ndarray,
    calibrator: dict[str, Any],
    carriers_eval: np.ndarray | list[str] | None = None,
    vol_eval: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Apply fitted causal CQR + carrier tail-temperature + surge dispersion uplift."""
    taus = np.asarray(calibrator["tau_grid"], dtype=np.float64)
    Q_m = enforce_monotone_quantiles(Q_eval)
    n, k = Q_m.shape
    delta_glob = np.asarray(calibrator["delta_glob"], dtype=np.float64)
    carrier_deltas: dict[str, np.ndarray] = calibrator.get("carrier_deltas", {})
    carrier_kappa: dict[str, float] = calibrator.get("carrier_kappa", {})
    carrier_vol_ref: dict[str, float] = calibrator.get("carrier_vol_ref", {})
    global_vol_ref = float(calibrator.get("global_vol_ref", 1.0))

    idx_50 = int(np.argmin(np.abs(taus - 0.50)))
    upper_mask = taus >= 0.70

    Q_cal = Q_m.copy()
    if carriers_eval is None:
        Q_cal = Q_cal + delta_glob[None, :]
    else:
        c_arr = np.asarray(carriers_eval, dtype=object)
        v_arr = None if vol_eval is None else np.asarray(vol_eval, dtype=np.float64)
        for c_val in np.unique(c_arr):
            mask = c_arr == c_val
            c_key = str(c_val)
            d_g = carrier_deltas.get(c_key, delta_glob)
            kappa_g = float(carrier_kappa.get(c_key, 1.0))

            surge_mult = 1.0
            if v_arr is not None:
                v_g = v_arr[mask]
                fin_v = v_g[np.isfinite(v_g) & (v_g > 0.0)]
                if len(fin_v) > 0:
                    ref_v = max(float(carrier_vol_ref.get(c_key, global_vol_ref)), 1.0)
                    vol_ratio = float(np.mean(fin_v)) / ref_v
                    if vol_ratio > 1.25:
                        surge_mult = 1.0 + 0.08 * float(np.log(np.clip(vol_ratio, 1.0, 5.0)))

            Q_g = Q_cal[mask] + d_g[None, :]
            if abs(kappa_g - 1.0) > 1e-6 or surge_mult > 1.0:
                med_g = Q_g[:, idx_50 : idx_50 + 1]
                spread = np.maximum(Q_g[:, upper_mask] - med_g, 0.0)
                Q_g[:, upper_mask] = med_g + spread * (kappa_g * surge_mult)
            Q_cal[mask] = Q_g

    Q_cal = enforce_monotone_quantiles(Q_cal)
    mu_hat, sigma_hat = quantiles_to_moments(Q_cal, taus)
    return {
        "Q": Q_cal,
        "mu_hat": mu_hat,
        "sigma_hat": sigma_hat,
        "tau_grid": taus,
    }


def fit_carrier_quantile_stack_weights(
    Q_oof_list: list[np.ndarray],
    y_oof: np.ndarray,
    carriers_oof: np.ndarray,
    tau_grid: tuple[float, ...] | list[float] | np.ndarray | None = None,
    sample_weight: np.ndarray | None = None,
    l2_shrink: float = 0.04,
    eb_m0: float = 5000.0,
    max_fit_rows_per_carrier: int = 80_000,
    prior_weights: np.ndarray | list[float] | None = None,
    seed: int = config.RANDOM_SEED,
) -> dict[str, Any]:
    """Fit per-carrier, per-quantile convex stacking weights with Empirical-Bayes shrinkage toward global/prior weights."""
    taus = np.asarray(tau_grid if tau_grid is not None else config.TAU_GRID, dtype=np.float64)
    m = len(Q_oof_list)
    k = len(taus)
    if prior_weights is not None:
        pw = np.asarray(prior_weights, dtype=np.float64)
        pw = np.clip(pw, 0.0, None)
        pw = pw / max(float(np.sum(pw)), 1e-12)
        W_prior = np.repeat(pw[:, None], k, axis=1)
        W_emp = fit_quantile_blend_weights(
            Q_oof_list,
            y_oof,
            tau_grid=taus,
            sample_weight=sample_weight,
            l2_shrink=max(l2_shrink, 0.25),
            seed=seed,
        )
        # Anchor global weights strongly to domain-verified prior so extreme tails never distort spread
        anchor_alpha = float(np.clip(1.0 / (1.0 + l2_shrink), 0.15, 0.85))
        W_global = anchor_alpha * W_emp + (1.0 - anchor_alpha) * W_prior
        W_global = W_global / np.maximum(np.sum(W_global, axis=0, keepdims=True), 1e-12)
    else:
        W_global = fit_quantile_blend_weights(
            Q_oof_list,
            y_oof,
            tau_grid=taus,
            sample_weight=sample_weight,
            l2_shrink=l2_shrink,
            seed=seed,
        )
    m, k = W_global.shape
    c_arr = np.asarray(carriers_oof, dtype=object)
    y_arr = np.asarray(y_oof, dtype=np.float64)
    w_arr = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)

    carrier_weights: dict[str, np.ndarray] = {}
    if m == 1 or len(y_arr) == 0:
        return {"global": W_global, "per_carrier": carrier_weights, "taus": taus}

    bounds = [(0.0, 1.0)] * m
    cons = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)},)

    for c_val in sorted(set(str(x) for x in c_arr)):
        mask = c_arr == c_val
        n_g = int(np.sum(mask))
        if n_g < 100:
            carrier_weights[c_val] = W_global.copy()
            continue

        idx_g = np.flatnonzero(mask)
        if n_g > max_fit_rows_per_carrier:
            rng = np.random.default_rng(_stable_carrier_seed(seed, c_val))
            idx_g = np.sort(rng.choice(idx_g, size=max_fit_rows_per_carrier, replace=False))

        y_sub = y_arr[idx_g]
        w_sub = None if w_arr is None else w_arr[idx_g]
        Q_subs = [np.asarray(Q, dtype=np.float64)[idx_g] for Q in Q_oof_list]

        W_raw = np.empty((m, k), dtype=np.float64)
        for j in range(k):
            tau = float(taus[j])
            tau_eff = min(0.997, tau + 0.08 * (1.0 - tau)) if tau >= 0.90 else tau
            w_prior = W_global[:, j]
            cols = np.column_stack([Q_subs[i][:, j] for i in range(m)])
            prior_pred = cols @ w_prior
            base_pin = max(_weighted_pinball(y_sub, prior_pred, tau_eff, w_sub), 1e-4)

            def _obj(w_vec: np.ndarray) -> float:
                pred = cols @ w_vec
                pin = _weighted_pinball(y_sub, pred, tau_eff, w_sub) / base_pin
                reg = float(l2_shrink) * float(np.sum((w_vec - w_prior) ** 2))
                return pin + reg

            res = minimize(
                _obj,
                w_prior.copy(),
                method="SLSQP",
                bounds=bounds,
                constraints=cons,
                options={"maxiter": 80, "ftol": 1e-7},
            )
            w_opt = np.clip(res.x if res.success else w_prior, 0.0, 1.0)
            s = float(np.sum(w_opt))
            W_raw[:, j] = w_opt / s if s > 0.0 else w_prior

        # Empirical-Bayes shrinkage toward global weights + adjacent-quantile smoothing
        eb_alpha = float(n_g) / (float(n_g) + float(eb_m0))
        W_shrunk = eb_alpha * W_raw + (1.0 - eb_alpha) * W_global
        if k >= 3:
            W_sm = W_shrunk.copy()
            for j in range(k):
                if j == 0:
                    W_sm[:, j] = 0.8 * W_shrunk[:, 0] + 0.2 * W_shrunk[:, 1]
                elif j == k - 1:
                    W_sm[:, j] = 0.2 * W_shrunk[:, k - 2] + 0.8 * W_shrunk[:, k - 1]
                else:
                    W_sm[:, j] = 0.2 * W_shrunk[:, j - 1] + 0.6 * W_shrunk[:, j] + 0.2 * W_shrunk[:, j + 1]
            W_shrunk = W_sm
        W_shrunk = np.clip(W_shrunk, 0.0, 1.0)
        W_shrunk = W_shrunk / np.maximum(np.sum(W_shrunk, axis=0, keepdims=True), 1e-12)
        carrier_weights[c_val] = W_shrunk

    return {"global": W_global, "per_carrier": carrier_weights, "taus": taus}


def blend_quantiles_per_carrier(
    Q_list: list[np.ndarray] | tuple[np.ndarray, ...],
    carriers: np.ndarray,
    stack_weights: dict[str, Any],
    enforce_monotone: bool = True,
) -> np.ndarray:
    """Blend M quantile matrices (N, K) using per-carrier, per-quantile simplex stacking weights."""
    mats = [np.asarray(Q, dtype=np.float64) for Q in Q_list]
    n, k = mats[0].shape
    W_global = np.asarray(stack_weights["global"], dtype=np.float64)
    per_carrier: dict[str, np.ndarray] = stack_weights.get("per_carrier", {})
    c_arr = np.asarray(carriers, dtype=object)

    Q_out = np.empty((n, k), dtype=np.float64)
    for c_val in np.unique(c_arr):
        mask = c_arr == c_val
        c_key = str(c_val)
        W_g = per_carrier.get(c_key, W_global)
        sub_mats = [mat[mask] for mat in mats]
        Q_out[mask] = blend_quantiles(sub_mats, weights=W_g, enforce_monotone=enforce_monotone)
    return Q_out


def fit_predict_quantiles(
    X_train: Any,
    y_train: np.ndarray,
    w_train: np.ndarray | None,
    X_eval: Any,
    tau_grid: tuple[float, ...] | list[float] | np.ndarray | None = None,
    seed: int = config.RANDOM_SEED,
) -> np.ndarray:
    """Direct E2E-compatible quantile interface blending HGBR + Linear Quantile."""
    from src.models import hgbr, linear_quantile

    taus = np.asarray(tau_grid if tau_grid is not None else config.TAU_GRID, dtype=np.float64)
    q_hgbr = hgbr.fit_predict_quantiles(X_train, y_train, w_train, X_eval, tau_grid=taus, seed=seed)
    q_lin = linear_quantile.fit_predict_quantiles(X_train, y_train, w_train, X_eval, tau_grid=taus, seed=seed)
    return blend_quantiles([q_hgbr, q_lin], weights=[0.70, 0.30], enforce_monotone=True)
