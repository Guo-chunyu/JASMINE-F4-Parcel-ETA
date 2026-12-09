from __future__ import annotations

import gc
import os
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import norm

from src import config

_PREFERRED_SPLINE_COLS: tuple[str, ...] = (
    "te_c_wh_chnl_mean",
    "te_wh_mode_mean",
    "te_c_prvn_city_mean",
    "te_post_mean",
    "log_weight",
    "log_issue_lag",
    "hist_carrier_collectsign_p90",
    "hist_cwh_outsend_mean",
)

_INTERACTION_CONT_COLS: tuple[str, ...] = (
    "te_c_wh_chnl_mean",
    "te_wh_mode_mean",
    "log_issue_lag",
    "log_weight",
)


class _LinearSplineBasis:
    """Schema-agnostic orthogonal basis: standardized continuous + 4-knot splines + one-hot + interactions."""

    def __init__(self, max_spline_cols: int = 8, max_onehot_card: int = 30) -> None:
        self.max_spline_cols = int(max_spline_cols)
        self.max_onehot_card = int(max_onehot_card)
        self.all_cols: list[str] = []
        self.cont_cols: list[str] = []
        self.cont_col_indices: list[int] = []
        self.cont_means: np.ndarray = np.empty(0, dtype=np.float64)
        self.cont_stds: np.ndarray = np.empty(0, dtype=np.float64)
        self.cont_active: np.ndarray = np.empty(0, dtype=np.float64)
        self.spline_cols: list[str] = []
        self.spline_knots: dict[str, np.ndarray] = {}
        self.onehot_specs: list[tuple[str, list[int]]] = []
        self.wh_mode_pairs: list[tuple[int, int]] = []
        self.carrier_inter_levels: list[int] = []
        self.carrier_inter_cont: list[str] = []
        self.n_features_out: int = 1

    @staticmethod
    def _extract_numeric_df(X: pd.DataFrame | np.ndarray, columns: list[str] | None = None) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            if columns is None:
                return X.select_dtypes(include=[np.number]).copy()
            out = {}
            n = len(X)
            for c in columns:
                if c in X.columns:
                    out[c] = X[c].to_numpy()
                else:
                    out[c] = np.zeros(n, dtype=np.float32)
            return pd.DataFrame(out, copy=False)
        arr = np.asarray(X, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 1)
        cols = columns if columns is not None else [f"f_{i}" for i in range(arr.shape[1])]
        if arr.shape[1] >= len(cols):
            return pd.DataFrame(arr[:, : len(cols)], columns=cols, copy=False)
        out = {c: (arr[:, i] if i < arr.shape[1] else np.zeros(len(arr), dtype=np.float32)) for i, c in enumerate(cols)}
        return pd.DataFrame(out, copy=False)

    def fit(self, X_train: pd.DataFrame | np.ndarray) -> _LinearSplineBasis:
        df = self._extract_numeric_df(X_train)
        all_cols = list(df.columns)
        self.all_cols = all_cols
        id_cols = [c for c in all_cols if c.endswith("_id") and pd.api.types.is_integer_dtype(df[c])]
        self.cont_cols = [c for c in all_cols if c not in id_cols]
        self.cont_col_indices = [all_cols.index(c) for c in self.cont_cols]

        if self.cont_cols and len(df) > 0:
            mat = df[self.cont_cols].to_numpy(dtype=np.float64, copy=False)
            mat = np.nan_to_num(mat, nan=0.0, posinf=2160.0, neginf=0.0)
            self.cont_means = np.mean(mat, axis=0)
            sds = np.std(mat, axis=0)
            self.cont_active = (sds > 1e-5).astype(np.float64)
            self.cont_stds = np.where(sds > 1e-5, sds, 1.0)
        elif self.cont_cols:
            self.cont_means = np.zeros(len(self.cont_cols), dtype=np.float64)
            self.cont_stds = np.ones(len(self.cont_cols), dtype=np.float64)
            self.cont_active = np.zeros(len(self.cont_cols), dtype=np.float64)
        else:
            self.cont_means = np.empty(0, dtype=np.float64)
            self.cont_stds = np.empty(0, dtype=np.float64)
            self.cont_active = np.empty(0, dtype=np.float64)

        # Select up to 8 spline columns (domain preferred first, then highest variance)
        selected_spline: list[str] = [c for c in _PREFERRED_SPLINE_COLS if c in self.cont_cols]
        if len(selected_spline) < self.max_spline_cols and self.cont_cols:
            rem = [c for c in self.cont_cols if c not in selected_spline]
            if rem:
                rem_vars = []
                for c in rem:
                    idx = self.cont_cols.index(c)
                    rem_vars.append((float(self.cont_stds[idx]), c))
                rem_vars.sort(reverse=True)
                for _, c in rem_vars[: self.max_spline_cols - len(selected_spline)]:
                    selected_spline.append(c)
        self.spline_cols = selected_spline[: self.max_spline_cols]
        self.spline_knots = {}
        for c in self.spline_cols:
            idx = self.cont_cols.index(c)
            col_std = np.clip((np.nan_to_num(df[c].to_numpy(dtype=np.float64), nan=0.0) - self.cont_means[idx]) / self.cont_stds[idx], -6.0, 6.0)
            if len(col_std) >= 10:
                knots = np.quantile(col_std, [0.15, 0.40, 0.65, 0.85])
            else:
                knots = np.array([-0.75, -0.25, 0.25, 0.75], dtype=np.float64)
            self.spline_knots[c] = np.unique(knots)

        # Low-cardinality one-hot columns (dropping first level)
        self.onehot_specs = []
        for c in id_cols:
            vals = df[c].to_numpy(dtype=np.int64, copy=False)
            uniq = np.unique(vals)
            if 2 <= len(uniq) <= self.max_onehot_card:
                self.onehot_specs.append((c, [int(u) for u in uniq[1:]]))

        # wh_id x mode_id pair interactions
        self.wh_mode_pairs = []
        if "wh_id" in id_cols and "mode_id" in id_cols:
            wh_v = df["wh_id"].to_numpy(dtype=np.int64)
            md_v = df["mode_id"].to_numpy(dtype=np.int64)
            pairs = set(zip(wh_v.tolist(), md_v.tolist()))
            sorted_pairs = sorted(pairs)
            if len(sorted_pairs) > 1:
                self.wh_mode_pairs = sorted_pairs[1:41]

        # carrier_id x key continuous slope interactions
        self.carrier_inter_levels = []
        self.carrier_inter_cont = [c for c in _INTERACTION_CONT_COLS if c in self.cont_cols]
        if "carrier_id" in id_cols and self.carrier_inter_cont:
            c_uniq = sorted(int(u) for u in np.unique(df["carrier_id"].to_numpy(dtype=np.int64)))
            if len(c_uniq) > 1:
                self.carrier_inter_levels = c_uniq[1:16]

        d_total = 1 + len(self.cont_cols)
        d_total += sum(len(k) for k in self.spline_knots.values())
        d_total += sum(len(lvls) for _, lvls in self.onehot_specs)
        d_total += len(self.wh_mode_pairs)
        d_total += len(self.carrier_inter_levels) * len(self.carrier_inter_cont)
        self.n_features_out = d_total
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame):
            req_cols = list(self.cont_cols) + [c for c, _ in self.onehot_specs]
            for c in ("wh_id", "mode_id", "carrier_id"):
                if c not in req_cols and c in X.columns:
                    req_cols.append(c)
            df = self._extract_numeric_df(X, columns=req_cols)
        else:
            arr = np.asarray(X, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1) if max(len(self.all_cols), len(self.cont_cols)) > 1 else arr.reshape(-1, 1)
            if self.all_cols and arr.shape[1] == len(self.all_cols):
                df = pd.DataFrame(arr, columns=self.all_cols, copy=False)
            elif self.cont_col_indices and arr.shape[1] != len(self.cont_cols) and arr.shape[1] > max(self.cont_col_indices):
                df = pd.DataFrame(arr[:, self.cont_col_indices], columns=self.cont_cols, copy=False)
            else:
                df = self._extract_numeric_df(arr, columns=self.cont_cols)
        n = len(df)
        B = np.empty((n, self.n_features_out), dtype=np.float32)
        B[:, 0] = 1.0
        pos = 1

        std_cont: dict[str, np.ndarray] = {}
        if self.cont_cols:
            mat = df[self.cont_cols].to_numpy(dtype=np.float64, copy=False)
            mat = np.nan_to_num(mat, nan=0.0, posinf=2160.0, neginf=0.0)
            z = np.clip((mat - self.cont_means[None, :]) / self.cont_stds[None, :], -6.0, 6.0)
            z = (z * self.cont_active[None, :]).astype(np.float32)
            k_c = z.shape[1]
            B[:, pos : pos + k_c] = z
            pos += k_c
            for j, c in enumerate(self.cont_cols):
                std_cont[c] = z[:, j]

        for c in self.spline_cols:
            v = std_cont[c]
            for knot in self.spline_knots[c]:
                B[:, pos] = np.maximum(0.0, v - np.float32(knot))
                pos += 1

        for c, lvls in self.onehot_specs:
            vals = df[c].to_numpy(dtype=np.int64, copy=False) if c in df.columns else np.zeros(n, dtype=np.int64)
            for lvl in lvls:
                B[:, pos] = (vals == lvl).astype(np.float32)
                pos += 1

        if self.wh_mode_pairs:
            wh_v = df["wh_id"].to_numpy(dtype=np.int64) if "wh_id" in df.columns else np.zeros(n, dtype=np.int64)
            md_v = df["mode_id"].to_numpy(dtype=np.int64) if "mode_id" in df.columns else np.zeros(n, dtype=np.int64)
            for w_lvl, m_lvl in self.wh_mode_pairs:
                B[:, pos] = ((wh_v == w_lvl) & (md_v == m_lvl)).astype(np.float32)
                pos += 1

        if self.carrier_inter_levels and self.carrier_inter_cont:
            car_v = df["carrier_id"].to_numpy(dtype=np.int64) if "carrier_id" in df.columns else np.zeros(n, dtype=np.int64)
            for c_lvl in self.carrier_inter_levels:
                mask = (car_v == c_lvl).astype(np.float32)
                for cont_c in self.carrier_inter_cont:
                    B[:, pos] = mask * std_cont[cont_c]
                    pos += 1

        return B


def _carrier_stratified_indices(
    X_train: pd.DataFrame | np.ndarray,
    n_train: int,
    max_train_rows: int,
    per_carrier_cap: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if n_train <= max_train_rows:
        return np.arange(n_train, dtype=np.int64), np.ones(n_train, dtype=np.float64)

    rng = np.random.default_rng(seed)
    if isinstance(X_train, pd.DataFrame) and "carrier_id" in X_train.columns:
        c_arr = X_train["carrier_id"].to_numpy()
        uniq_c, counts = np.unique(c_arr, return_counts=True)
        eff_cap = int(per_carrier_cap)
        if int(np.sum(np.minimum(counts, eff_cap))) > max_train_rows:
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
        mult = np.concatenate(mult_parts)
        order = np.argsort(keep_idx)
        return keep_idx[order], mult[order]

    keep_idx = np.sort(rng.choice(n_train, size=max_train_rows, replace=False))
    mult = np.full(len(keep_idx), float(n_train) / float(max_train_rows), dtype=np.float64)
    return keep_idx, mult


def _weighted_ridge_solve(B: np.ndarray, target: np.ndarray, w: np.ndarray, l2_reg: float) -> np.ndarray:
    """Solve (B^T W B + diag(reg)) beta = B^T W y in float64 with unpenalized intercept."""
    n, d = B.shape
    w_sqrt = np.sqrt(np.maximum(w, 1e-9))
    Bw = B.astype(np.float64) * w_sqrt[:, None]
    yw = target.astype(np.float64) * w_sqrt
    gram = Bw.T @ Bw
    rhs = Bw.T @ yw
    reg = np.full(d, float(l2_reg), dtype=np.float64)
    reg[0] = 1e-6
    gram[np.diag_indices(d)] += reg
    try:
        beta = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        beta = np.linalg.lstsq(gram, rhs, rcond=None)[0]
    return beta


def _postprocess_quantiles(Q: np.ndarray) -> np.ndarray:
    Q_clean = np.nan_to_num(np.asarray(Q, dtype=np.float64), nan=160.0, posinf=2160.0, neginf=1.0)
    Q_clean = np.clip(Q_clean, 1.0, 2160.0)
    if Q_clean.shape[1] > 1:
        Q_clean = np.maximum.accumulate(Q_clean, axis=1)
    return np.clip(Q_clean, 1.0, 2160.0)


def fit_predict_quantiles(
    X_train: pd.DataFrame | np.ndarray,
    y_train: np.ndarray,
    w_train: np.ndarray | None,
    X_eval: pd.DataFrame | np.ndarray,
    tau_grid: tuple[float, ...] | list[float] | np.ndarray | None = None,
    seed: int = config.RANDOM_SEED,
    *,
    return_aux: bool = False,
    max_train_rows: int = 600_000,
    per_carrier_cap: int = 100_000,
    epochs: int = 25,
) -> np.ndarray | dict[str, Any]:
    """Fit orthogonal Joint Multi-Quantile Spline-Interaction model and predict quantiles."""
    taus = np.asarray(tau_grid if tau_grid is not None else config.TAU_GRID, dtype=np.float64)
    if taus.ndim != 1 or len(taus) == 0:
        raise ValueError("tau_grid must be a non-empty 1D sequence")

    y_raw = np.nan_to_num(np.asarray(y_train, dtype=np.float64), nan=160.0, posinf=2160.0, neginf=1.0)
    y_arr = np.clip(y_raw, 1.0, 2160.0)
    n_tr = len(y_arr)
    w_arr = (
        np.ones(n_tr, dtype=np.float64)
        if w_train is None
        else np.clip(
            np.nan_to_num(np.asarray(w_train, dtype=np.float64), nan=1.0, posinf=1e6, neginf=1e-6),
            1e-6,
            1e6,
        )
    )
    if n_tr == 0:
        n_ev = len(X_eval)
        Q_empty = np.full((n_ev, len(taus)), 160.0, dtype=np.float64)
        if not return_aux:
            return Q_empty
        return {
            "Q": Q_empty,
            "mu_hat": np.full(n_ev, 160.0, dtype=np.float64),
            "sigma_hat": np.full(n_ev, 40.0, dtype=np.float64),
            "tau_grid": taus,
        }

    keep_idx, mult = _carrier_stratified_indices(
        X_train, n_tr, max_train_rows=max_train_rows, per_carrier_cap=per_carrier_cap, seed=seed
    )
    if len(keep_idx) < n_tr:
        X_sub = X_train.iloc[keep_idx].reset_index(drop=True) if isinstance(X_train, pd.DataFrame) else np.asarray(X_train)[keep_idx]
        y_sub = y_arr[keep_idx]
        w_sub = w_arr[keep_idx] * mult
    else:
        X_sub = X_train
        y_sub = y_arr
        w_sub = w_arr.copy()

    n_sub = len(y_sub)
    mean_w = float(np.mean(w_sub)) if n_sub > 0 else 1.0
    if mean_w > 0.0:
        w_sub /= mean_w

    basis = _LinearSplineBasis().fit(X_sub)
    B_tr = basis.transform(X_sub)
    B_ev = basis.transform(X_eval)

    l2_ridge = min(50.0, max(0.5, 0.05 * float(n_sub)))
    beta_mu = _weighted_ridge_solve(B_tr, y_sub, w_sub, l2_reg=l2_ridge)
    mu_tr_in = np.clip(B_tr @ beta_mu, 1.0, 2160.0)
    mu_ev = np.clip((B_ev @ beta_mu).astype(np.float64), 1.0, 2160.0)

    log_res = np.log1p(np.abs(y_sub - mu_tr_in))
    beta_sig = _weighted_ridge_solve(B_tr, log_res, w_sub, l2_reg=l2_ridge)
    sigma_ev = np.clip(np.expm1(B_ev @ beta_sig).astype(np.float64), 1.0, 600.0)

    if n_sub < 30:
        res_tr = y_sub - mu_tr_in
        order = np.argsort(res_tr)
        rs = res_tr[order]
        cw = np.cumsum(w_sub[order])
        cw = cw / max(float(cw[-1]), 1e-9) if len(cw) else cw
        q_res = np.array([float(np.interp(t, cw, rs)) if len(cw) else 0.0 for t in taus], dtype=np.float64)
        Q_ev = _postprocess_quantiles(mu_ev[:, None] + q_res[None, :])
        if not return_aux:
            return Q_ev
        return {"Q": Q_ev, "mu_hat": mu_ev, "sigma_hat": sigma_ev, "tau_grid": taus}

    # Step 2: Joint Multi-Quantile Smooth Pinball optimization on CPU Torch
    torch.manual_seed(int(seed))
    torch.set_num_threads(min(16, os.cpu_count() or 8))

    d_basis = B_tr.shape[1]
    k_taus = len(taus)
    res_tr = y_sub - mu_tr_in
    sig_scale = float(np.sqrt(np.average(res_tr**2, weights=w_sub)))
    sig_scale = max(sig_scale, 5.0)

    W_init = np.repeat(beta_mu[:, None], k_taus, axis=1).astype(np.float32)
    z_taus = norm.ppf(np.clip(taus, 1e-4, 1.0 - 1e-4))
    W_init[0, :] += (sig_scale * z_taus).astype(np.float32)

    W_param = torch.nn.Parameter(torch.from_numpy(W_init))
    taus_t = torch.tensor(taus, dtype=torch.float32).unsqueeze(0)

    t_B = torch.from_numpy(np.ascontiguousarray(B_tr, dtype=np.float32))
    t_y = torch.from_numpy(np.ascontiguousarray(y_sub, dtype=np.float32))
    t_w = torch.from_numpy(np.ascontiguousarray(w_sub, dtype=np.float32))

    eff_epochs = int(epochs) if n_sub >= 1000 else max(int(epochs), 40)
    batch_size = min(32_768, max(64, n_sub // 8)) if n_sub >= 512 else n_sub
    optimizer = torch.optim.Adam([W_param], lr=0.08)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, eff_epochs), eta_min=0.005)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed) + 29)

    for _ in range(eff_epochs):
        order_t = torch.randperm(n_sub, generator=gen)
        for start in range(0, n_sub, batch_size):
            b_idx = order_t[start : start + batch_size]
            xb = t_B[b_idx]
            yb = t_y[b_idx]
            wb = t_w[b_idx]

            optimizer.zero_grad(set_to_none=True)
            q_pred = xb @ W_param
            err = yb.unsqueeze(1) - q_pred
            l_pin = (wb.unsqueeze(1) * torch.maximum(taus_t * err, (taus_t - 1.0) * err)).mean()
            if k_taus > 1:
                l_nc = 0.5 * F.relu(q_pred[:, :-1] - q_pred[:, 1:]).mean()
            else:
                l_nc = q_pred.sum() * 0.0
            l_reg = 1e-4 * torch.mean(W_param[1:, :] ** 2)
            loss = l_pin + l_nc + l_reg
            loss.backward()
            optimizer.step()
        scheduler.step()

    with torch.no_grad():
        t_Bev = torch.from_numpy(np.ascontiguousarray(B_ev, dtype=np.float32))
        Q_ev = (t_Bev @ W_param).numpy().astype(np.float64)

    Q_ev = _postprocess_quantiles(Q_ev)
    del t_B, t_y, t_w, B_tr, B_ev, W_param
    gc.collect()

    if not return_aux:
        return Q_ev
    return {
        "Q": Q_ev,
        "mu_hat": mu_ev,
        "sigma_hat": sigma_ev,
        "tau_grid": taus,
    }


def fit(
    X_train: pd.DataFrame | np.ndarray,
    y_train: np.ndarray,
    sample_weight: np.ndarray | None = None,
    *,
    seed: int = config.RANDOM_SEED,
    max_train_rows: int = 600_000,
    per_carrier_cap: int = 100_000,
    epochs: int = 25,
) -> dict[str, Any]:
    return {
        "X_train": X_train,
        "y_train": np.asarray(y_train, dtype=np.float64),
        "sample_weight": None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64),
        "seed": int(seed),
        "max_train_rows": int(max_train_rows),
        "per_carrier_cap": int(per_carrier_cap),
        "epochs": int(epochs),
    }


def predict_distribution(
    fitted: dict[str, Any],
    X_eval: pd.DataFrame | np.ndarray,
    tau_grid: tuple[float, ...] | list[float] | np.ndarray | None = None,
) -> dict[str, Any]:
    return fit_predict_quantiles(
        fitted["X_train"],
        fitted["y_train"],
        fitted["sample_weight"],
        X_eval,
        tau_grid=tau_grid,
        seed=fitted["seed"],
        return_aux=True,
        max_train_rows=fitted["max_train_rows"],
        per_carrier_cap=fitted["per_carrier_cap"],
        epochs=fitted["epochs"],
    )


def predict_quantiles(
    fitted: dict[str, Any],
    X_eval: pd.DataFrame | np.ndarray,
    tau_grid: tuple[float, ...] | list[float] | np.ndarray | None = None,
) -> np.ndarray:
    return predict_distribution(fitted, X_eval, tau_grid=tau_grid)["Q"]
