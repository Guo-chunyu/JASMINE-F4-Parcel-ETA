from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CATEGORICAL_ID_COLS: tuple[str, ...] = (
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


def _norm_ppf_approx(p: np.ndarray) -> np.ndarray:
    """Pure-NumPy inverse standard normal CDF (Beasley-Springer-Moro) needing no SciPy."""
    p_clip = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    a = np.array([-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02,
                  1.383577518672690e02, -3.066479806614716e01, 2.506628277459239e00])
    b = np.array([-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02,
                  6.680131188771972e01, -1.328068155288572e01])
    c = np.array([-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00,
                  -2.549732539343734e00, 4.374664141464968e00, 2.938163982698783e00])
    d = np.array([7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00,
                  3.754408661907416e00])
    plow = 0.02425
    phigh = 1.0 - plow
    out = np.empty_like(p_clip)

    lo = p_clip < plow
    if np.any(lo):
        q = np.sqrt(-2.0 * np.log(p_clip[lo]))
        out[lo] = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )

    hi = p_clip > phigh
    if np.any(hi):
        q = np.sqrt(-2.0 * np.log(1.0 - p_clip[hi]))
        out[hi] = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )

    mid = (~lo) & (~hi)
    if np.any(mid):
        q = p_clip[mid] - 0.5
        r = q * q
        out[mid] = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
            ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0
        )
    return out


class _CrossLayer(nn.Module):
    def __init__(self, d_in: int, rank: int) -> None:
        super().__init__()
        self.v = nn.Linear(d_in, rank, bias=False)
        self.u = nn.Linear(rank, d_in, bias=True)
        nn.init.xavier_uniform_(self.v.weight, gain=0.5)
        nn.init.zeros_(self.u.weight)
        nn.init.zeros_(self.u.bias)

    def forward(self, x0: torch.Tensor, xl: torch.Tensor) -> torch.Tensor:
        return x0 * self.u(self.v(xl)) + xl


class _ResBlock(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(hidden_dim)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.fc1(self.norm(x)))
        h = self.drop(h)
        h = self.fc2(h)
        h = self.drop(h)
        return x + h


class TabularDCNResQuantileNet(nn.Module):
    def __init__(
        self,
        d_cont: int,
        cat_dims: list[int],
        tau_grid: np.ndarray,
        y_log_mean: float,
        y_log_std: float,
        hidden_dim: int = 256,
        n_cross: int = 2,
        n_res: int = 3,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.embeddings = nn.ModuleList()
        emb_total = 0
        for dim in cat_dims:
            ed = min(32, max(4, int(round(1.6 * (float(dim) ** 0.56)))))
            self.embeddings.append(nn.Embedding(int(dim), ed))
            emb_total += ed

        self.emb_drop = nn.Dropout(0.05) if emb_total > 0 else nn.Identity()
        d_in = d_cont + emb_total
        self.in_norm = nn.LayerNorm(d_in)

        rank = min(64, max(16, d_in // 2))
        self.cross_layers = nn.ModuleList([_CrossLayer(d_in, rank) for _ in range(n_cross)])

        self.res_proj = nn.Linear(d_in, hidden_dim)
        self.res_blocks = nn.ModuleList([_ResBlock(hidden_dim, dropout=dropout) for _ in range(n_res)])

        self.fuse_norm = nn.LayerNorm(hidden_dim + d_in)
        self.fuse_fc = nn.Linear(hidden_dim + d_in, hidden_dim)

        self.dist_head = nn.Linear(hidden_dim, 2)
        nn.init.zeros_(self.dist_head.weight)
        with torch.no_grad():
            self.dist_head.bias[0] = float(y_log_mean)
            self.dist_head.bias[1] = float(math.log(max(math.exp(max(y_log_std, 0.15)) - 1.0, 0.1)))

        k = len(tau_grid)
        self.q_head = nn.Linear(hidden_dim, k)
        nn.init.zeros_(self.q_head.weight)
        with torch.no_grad():
            z_init = _norm_ppf_approx(tau_grid) * max(y_log_std, 0.25)
            # Monotone cumulative softplus parameterization:
            # col 0 = base offset from mu_log; cols 1..K-1 = positive log-space increments via softplus
            b_init = np.empty(k, dtype=np.float32)
            b_init[0] = float(z_init[0])
            if k > 1:
                dz = np.maximum(np.diff(z_init), 0.02)
                # inverse softplus: log(exp(dz) - 1)
                b_init[1:] = np.log(np.expm1(dz)).astype(np.float32)
            self.q_head.bias.copy_(torch.tensor(b_init, dtype=torch.float32))

    def forward(
        self,
        x_cont: torch.Tensor,
        x_cat: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if len(self.embeddings) > 0 and x_cat is not None and x_cat.shape[1] > 0:
            emb_list = [emb(x_cat[:, i]) for i, emb in enumerate(self.embeddings)]
            e = self.emb_drop(torch.cat(emb_list, dim=1))
            x = torch.cat([x_cont, e], dim=1)
        else:
            x = x_cont

        x0 = self.in_norm(x)
        xc = x0
        for cl in self.cross_layers:
            xc = cl(x0, xc)

        hr = self.res_proj(x0)
        for rb in self.res_blocks:
            hr = rb(hr)

        h = F.silu(self.fuse_fc(self.fuse_norm(torch.cat([xc, hr], dim=1))))
        dist = self.dist_head(h)
        mu_log = dist[:, 0]
        sigma_log = F.softplus(dist[:, 1]).clamp(0.05, 2.0)

        raw_q = self.q_head(h)
        if raw_q.shape[1] > 1:
            z0 = (mu_log + raw_q[:, 0]).unsqueeze(1)
            dz = F.softplus(raw_q[:, 1:]) + 1e-4
            z_q = torch.cat([z0, z0 + torch.cumsum(dz, dim=1)], dim=1)
        else:
            z_q = (mu_log + raw_q[:, 0]).unsqueeze(1)
        q_hat = torch.exp(torch.clamp(z_q, 0.0, 7.6778))
        return q_hat, z_q, mu_log, sigma_log


def _pava_monotone_1d(arr: np.ndarray) -> np.ndarray:
    """Fast 1D Pool Adjacent Violators Algorithm for non-decreasing projection."""
    n = len(arr)
    if n <= 1:
        return arr
    blocks_sum = []
    blocks_cnt = []
    for val in arr:
        blocks_sum.append(float(val))
        blocks_cnt.append(1)
        while len(blocks_sum) >= 2 and (blocks_sum[-2] / blocks_cnt[-2]) > (blocks_sum[-1] / blocks_cnt[-1]):
            s2 = blocks_sum.pop()
            c2 = blocks_cnt.pop()
            blocks_sum[-1] += s2
            blocks_cnt[-1] += c2
    out = np.empty(n, dtype=np.float64)
    pos = 0
    for s, c in zip(blocks_sum, blocks_cnt):
        out[pos : pos + c] = s / c
        pos += c
    return out


def _postprocess_quantiles(Q: np.ndarray) -> np.ndarray:
    Q_clean = np.nan_to_num(np.asarray(Q, dtype=np.float64), nan=160.0, posinf=2159.0, neginf=1.0)
    Q_clean = np.clip(Q_clean, 1.0, 2159.0)
    if Q_clean.shape[1] > 1:
        # Fast path: only run PAVA on rows with crossings
        diffs = np.diff(Q_clean, axis=1)
        bad_rows = np.flatnonzero(np.any(diffs < 0.0, axis=1))
        for r in bad_rows:
            Q_clean[r] = _pava_monotone_1d(Q_clean[r])
    return np.clip(Q_clean, 1.0, 2159.0)


def _train_and_predict_torch(
    X_cont_tr: np.ndarray,
    X_cat_tr: np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_cont_ev: np.ndarray,
    X_cat_ev: np.ndarray,
    cat_dims: list[int],
    tau_grid: np.ndarray,
    hparams: dict[str, Any],
    device_str: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    seed = int(hparams.get("seed", 42))
    epochs = int(hparams.get("epochs", 20))
    batch_size = int(hparams.get("batch_size", 4096))
    lr = float(hparams.get("lr", 1.5e-3))
    hidden_dim = int(hparams.get("hidden_dim", 320))
    n_cross = int(hparams.get("n_cross", 3))
    n_res = int(hparams.get("n_res", 4))
    dropout = float(hparams.get("dropout", 0.1))

    np.random.seed(seed)
    torch.manual_seed(seed)
    if device_str.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    device = torch.device(device_str)
    if device.type == "cpu":
        torch.set_num_threads(min(16, os.cpu_count() or 8))

    n_tr, d_cont = X_cont_tr.shape
    n_ev = X_cont_ev.shape[0]
    if n_tr < 5:
        q_vals = np.quantile(y_tr, np.clip(tau_grid, 0.0, 1.0)) if n_tr > 0 else np.full(len(tau_grid), 160.0)
        Q_ev = _postprocess_quantiles(np.tile(q_vals, (n_ev, 1)))
        mu_l = np.full(n_ev, float(np.mean(np.log(np.maximum(y_tr, 1.0)))) if n_tr > 0 else math.log(160.0))
        sig_l = np.full(n_ev, 0.35)
        return Q_ev, mu_l, sig_l

    # Chronological tail validation split for OOT-aligned early stopping (instead of random-row leakage!)
    if n_tr >= 100:
        n_val = min(50_000, max(20, int(0.10 * n_tr)))
        tr_idx = np.arange(0, n_tr - n_val, dtype=np.int64)
        val_idx = np.arange(n_tr - n_val, n_tr, dtype=np.int64)
    else:
        tr_idx = np.arange(0, n_tr, dtype=np.int64)
        val_idx = np.empty(0, dtype=np.int64)

    y_log_tr = np.log(np.maximum(y_tr[tr_idx], 1.0))
    y_log_mean = float(np.average(y_log_tr, weights=w_tr[tr_idx]))
    y_log_var = float(np.average((y_log_tr - y_log_mean) ** 2, weights=w_tr[tr_idx]))
    y_log_std = float(math.sqrt(max(y_log_var, 0.04)))

    model = TabularDCNResQuantileNet(
        d_cont=d_cont,
        cat_dims=cat_dims,
        tau_grid=tau_grid,
        y_log_mean=y_log_mean,
        y_log_std=y_log_std,
        hidden_dim=hidden_dim,
        n_cross=n_cross,
        n_res=n_res,
        dropout=dropout,
    ).to(device)

    taus_t = torch.tensor(tau_grid, dtype=torch.float32, device=device).unsqueeze(0)
    # Exact trapezoidal CRPS quadrature weights across tau_grid + upper-tail emphasis (tau >= 0.85)
    k_tau = len(tau_grid)
    if k_tau >= 2:
        dt = np.diff(tau_grid)
        crps_w_np = np.zeros(k_tau, dtype=np.float32)
        crps_w_np[0] = 0.5 * float(dt[0])
        crps_w_np[-1] = 0.5 * float(dt[-1])
        if k_tau > 2:
            crps_w_np[1:-1] = 0.5 * (dt[:-1] + dt[1:])
        crps_w_np = 2.0 * crps_w_np / max(float(np.sum(crps_w_np)), 1e-6)
    else:
        crps_w_np = np.ones(k_tau, dtype=np.float32)
    tail_w_np = np.where(tau_grid >= 0.90, 2.5, np.where(tau_grid >= 0.80, 1.6, 1.0)).astype(np.float32)
    tail_w_np = tail_w_np / max(float(np.mean(tail_w_np)), 1e-6)
    crps_w_t = torch.tensor(crps_w_np, dtype=torch.float32, device=device).unsqueeze(0)
    tail_w_t = torch.tensor(tail_w_np, dtype=torch.float32, device=device).unsqueeze(0)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=5e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=max(1e-5, lr * 0.01))

    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    has_cat = X_cat_tr.shape[1] > 0

    # Keep training tensors on GPU only if <= 1.5 GB total
    est_bytes = n_tr * (d_cont * 4 + X_cat_tr.shape[1] * 4 + 8)
    keep_on_device = device.type == "cuda" and est_bytes < int(1.5 * 1024**3)

    t_cont_tr = torch.from_numpy(np.ascontiguousarray(X_cont_tr[tr_idx], dtype=np.float32))
    t_cat_tr = torch.from_numpy(np.ascontiguousarray(X_cat_tr[tr_idx], dtype=np.int64)) if has_cat else None
    t_y_tr = torch.from_numpy(np.ascontiguousarray(y_tr[tr_idx], dtype=np.float32))
    t_w_tr = torch.from_numpy(np.ascontiguousarray(w_tr[tr_idx], dtype=np.float32))

    if keep_on_device:
        t_cont_tr = t_cont_tr.to(device)
        if t_cat_tr is not None:
            t_cat_tr = t_cat_tr.to(device)
        t_y_tr = t_y_tr.to(device)
        t_w_tr = t_w_tr.to(device)

    if len(val_idx) > 0:
        t_cont_va = torch.from_numpy(np.ascontiguousarray(X_cont_tr[val_idx], dtype=np.float32))
        t_cat_va = torch.from_numpy(np.ascontiguousarray(X_cat_tr[val_idx], dtype=np.int64)) if has_cat else None
        t_y_va = torch.from_numpy(np.ascontiguousarray(y_tr[val_idx], dtype=np.float32))
        t_w_va = torch.from_numpy(np.ascontiguousarray(w_tr[val_idx], dtype=np.float32))
    else:
        t_cont_va = t_cat_va = t_y_va = t_w_va = None

    n_sub_tr = len(tr_idx)
    eff_bs = min(batch_size, max(16, n_sub_tr))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + 19)

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0
    patience = 5

    for epoch in range(epochs):
        model.train()
        order = torch.randperm(n_sub_tr, generator=gen)
        if keep_on_device:
            order = order.to(device)

        for start in range(0, n_sub_tr, eff_bs):
            b_idx = order[start : start + eff_bs]
            xb_cont = t_cont_tr[b_idx]
            xb_cat = t_cat_tr[b_idx] if t_cat_tr is not None else None
            yb = t_y_tr[b_idx]
            wb = t_w_tr[b_idx]
            if not keep_on_device:
                xb_cont = xb_cont.to(device, non_blocking=False)
                if xb_cat is not None:
                    xb_cat = xb_cat.to(device, non_blocking=False)
                yb = yb.to(device, non_blocking=False)
                wb = wb.to(device, non_blocking=False)

            optimizer.zero_grad(set_to_none=True)
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    q_hat, z_q, mu_log, sigma_log = model(xb_cont, xb_cat)
            else:
                q_hat, z_q, mu_log, sigma_log = model(xb_cont, xb_cat)

            q_f = q_hat.float()

            err = yb.unsqueeze(1) - q_f
            pin_mat = torch.maximum(taus_t * err, (taus_t - 1.0) * err)
            # Pure proper-scoring CRPS + Right-Tail Pinball Joint Loss (removed Gaussian log-NLL
            # which pulled right-skewed upper quantiles downward toward the geometric mean!)
            l_crps = (wb.unsqueeze(1) * pin_mat * crps_w_t).mean() / 50.0
            l_pin_tail = (wb.unsqueeze(1) * pin_mat * tail_w_t).mean() / 50.0
            loss = 0.45 * l_crps + 0.55 * l_pin_tail

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        scheduler.step()

        if t_cont_va is not None and len(val_idx) > 0:
            model.eval()
            val_loss_sum = 0.0
            val_w_sum = 0.0
            eval_bs = 32_768
            with torch.no_grad():
                for vs in range(0, len(val_idx), eval_bs):
                    ve = min(len(val_idx), vs + eval_bs)
                    vx_c = t_cont_va[vs:ve].to(device)
                    vx_cat = t_cat_va[vs:ve].to(device) if t_cat_va is not None else None
                    vy = t_y_va[vs:ve].to(device)
                    vw = t_w_va[vs:ve].to(device)
                    if use_amp:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            vq, _, _, _ = model(vx_c, vx_cat)
                    else:
                        vq, _, _, _ = model(vx_c, vx_cat)
                    verr = vy.unsqueeze(1) - vq.float()
                    vpin = (vw.unsqueeze(1) * torch.maximum(taus_t * verr, (taus_t - 1.0) * verr)).mean(dim=1)
                    val_loss_sum += float(vpin.sum().item())
                    val_w_sum += float(vw.sum().item())
            cur_val = val_loss_sum / max(val_w_sum, 1e-9)
            if cur_val < best_val_loss - 1e-6:
                best_val_loss = cur_val
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience and epoch >= 5:
                    break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    del t_cont_tr, t_cat_tr, t_y_tr, t_w_tr, t_cont_va, t_cat_va, t_y_va, t_w_va
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model.eval()
    Q_out = np.empty((n_ev, len(tau_grid)), dtype=np.float64)
    mu_log_out = np.empty(n_ev, dtype=np.float64)
    sig_log_out = np.empty(n_ev, dtype=np.float64)
    pred_bs = 32_768
    with torch.no_grad():
        for es in range(0, n_ev, pred_bs):
            ee = min(n_ev, es + pred_bs)
            ex_c = torch.from_numpy(np.ascontiguousarray(X_cont_ev[es:ee], dtype=np.float32)).to(device)
            ex_cat = (
                torch.from_numpy(np.ascontiguousarray(X_cat_ev[es:ee], dtype=np.int64)).to(device)
                if has_cat
                else None
            )
            if use_amp:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    eq, _, emu, esig = model(ex_c, ex_cat)
            else:
                eq, _, emu, esig = model(ex_c, ex_cat)
            Q_out[es:ee] = eq.float().cpu().numpy()
            mu_log_out[es:ee] = emu.float().cpu().numpy()
            sig_log_out[es:ee] = esig.float().cpu().numpy()

    Q_out = _postprocess_quantiles(Q_out)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()
    return Q_out, mu_log_out, sig_log_out


def _carrier_stratified_indices(
    X_train: Any,
    n_train: int,
    max_train_rows: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    if n_train <= max_train_rows:
        return np.arange(n_train, dtype=np.int64), np.ones(n_train, dtype=np.float64)

    rng = np.random.default_rng(seed)
    if hasattr(X_train, "columns") and "carrier_id" in X_train.columns:
        c_arr = X_train["carrier_id"].to_numpy()
        uniq_c, counts = np.unique(c_arr, return_counts=True)
        # Keep small carriers 100%, cap large carriers so total <= max_train_rows
        lo, hi = 1, int(np.max(counts))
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


def _prepare_nn_arrays(
    X_train: Any,
    y_train: np.ndarray,
    w_train: np.ndarray | None,
    X_eval: Any,
    max_train_rows: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[int]]:
    import pandas as pd

    y_raw = np.nan_to_num(np.asarray(y_train, dtype=np.float64), nan=160.0, posinf=2160.0, neginf=1.0)
    y_arr = np.clip(y_raw, 1.0, 2160.0)
    n_tr = len(y_arr)
    w_arr = (
        np.ones(n_tr, dtype=np.float64)
        if w_train is None
        else np.clip(
            np.nan_to_num(np.asarray(w_train, dtype=np.float64), nan=1.0, posinf=50.0, neginf=1e-4),
            1e-4,
            50.0,
        )
    )

    keep_idx, mult = _carrier_stratified_indices(X_train, n_tr, max_train_rows=max_train_rows, seed=seed)
    if len(keep_idx) < n_tr:
        X_tr_sub = X_train.iloc[keep_idx] if isinstance(X_train, pd.DataFrame) else np.asarray(X_train)[keep_idx]
        y_sub = y_arr[keep_idx]
        w_sub = w_arr[keep_idx] * mult
    else:
        X_tr_sub = X_train
        y_sub = y_arr
        w_sub = w_arr.copy()

    mean_w = float(np.mean(w_sub)) if len(w_sub) > 0 else 1.0
    if mean_w > 0.0:
        w_sub = w_sub / mean_w

    is_df_tr = isinstance(X_tr_sub, pd.DataFrame)
    if is_df_tr:
        num_df_tr = X_tr_sub.select_dtypes(include=[np.number])
        cat_cols = [
            c for c in CATEGORICAL_ID_COLS
            if c in num_df_tr.columns and pd.api.types.is_integer_dtype(num_df_tr[c])
        ]
        cont_cols = [c for c in num_df_tr.columns if c not in cat_cols]
        is_df_ev = isinstance(X_eval, pd.DataFrame)
        n_ev = len(X_eval)

        tr_cols = list(num_df_tr.columns)
        cont_indices = [tr_cols.index(c) for c in cont_cols]
        max_cat_id = 10_000

        arr_ev_raw: np.ndarray | None = None
        if not is_df_ev:
            arr_ev_raw = np.asarray(X_eval, dtype=np.float32)
            if arr_ev_raw.ndim == 1:
                arr_ev_raw = arr_ev_raw.reshape(1, -1) if len(tr_cols) > 1 else arr_ev_raw.reshape(-1, 1)

        cat_dims: list[int] = []
        if cat_cols:
            X_cat_tr = np.empty((len(num_df_tr), len(cat_cols)), dtype=np.int32)
            X_cat_ev = np.empty((n_ev, len(cat_cols)), dtype=np.int32)
            for j, c in enumerate(cat_cols):
                tr_v = num_df_tr[c].to_numpy(dtype=np.int64, copy=False)
                valid_tr = tr_v[(tr_v >= 0) & (tr_v <= max_cat_id)]
                max_v = max(1, int(np.max(valid_tr))) if len(valid_tr) > 0 else 1
                dim = max_v + 2
                cat_dims.append(dim)
                X_cat_tr[:, j] = np.where((tr_v >= 0) & (tr_v < dim), tr_v, 0).astype(np.int32)
                if is_df_ev and c in X_eval.columns:
                    ev_v = np.nan_to_num(X_eval[c].to_numpy(dtype=np.float64), nan=0.0).astype(np.int64)
                    X_cat_ev[:, j] = np.where((ev_v >= 0) & (ev_v < dim), ev_v, 0).astype(np.int32)
                elif arr_ev_raw is not None and arr_ev_raw.shape[1] == len(tr_cols):
                    c_idx = tr_cols.index(c)
                    ev_v = np.nan_to_num(arr_ev_raw[:, c_idx].astype(np.float64), nan=0.0).astype(np.int64)
                    X_cat_ev[:, j] = np.where((ev_v >= 0) & (ev_v < dim), ev_v, 0).astype(np.int32)
                else:
                    X_cat_ev[:, j] = 0
        else:
            X_cat_tr = np.zeros((len(num_df_tr), 0), dtype=np.int32)
            X_cat_ev = np.zeros((n_ev, 0), dtype=np.int32)

        if cont_cols:
            raw_tr = num_df_tr[cont_cols].to_numpy(dtype=np.float32, copy=True)
            if is_df_ev:
                raw_ev = np.column_stack(
                    [
                        X_eval[c].to_numpy(dtype=np.float32) if c in X_eval.columns else np.zeros(n_ev, dtype=np.float32)
                        for c in cont_cols
                    ]
                ).astype(np.float32, copy=False)
            else:
                assert arr_ev_raw is not None
                if arr_ev_raw.shape[1] == len(tr_cols) or (
                    arr_ev_raw.shape[1] != len(cont_cols) and arr_ev_raw.shape[1] > max(cont_indices)
                ):
                    raw_ev = arr_ev_raw[:, cont_indices]
                else:
                    raw_ev = arr_ev_raw[:, : len(cont_cols)]
        else:
            raw_tr = np.zeros((len(num_df_tr), 1), dtype=np.float32)
            raw_ev = np.zeros((n_ev, 1), dtype=np.float32)
    else:
        arr_tr = np.asarray(X_tr_sub, dtype=np.float32)
        arr_ev = np.asarray(X_eval, dtype=np.float32)
        if arr_tr.ndim == 1:
            arr_tr = arr_tr.reshape(-1, 1)
        if arr_ev.ndim == 1:
            arr_ev = arr_ev.reshape(1, -1)
        raw_tr = arr_tr.copy()
        raw_ev = arr_ev.copy()
        cat_dims = []
        X_cat_tr = np.zeros((len(raw_tr), 0), dtype=np.int32)
        X_cat_ev = np.zeros((len(raw_ev), 0), dtype=np.int32)

    # Fit robust scaling strictly on raw_tr
    d_cont = raw_tr.shape[1]
    X_cont_tr = np.empty_like(raw_tr, dtype=np.float32)
    X_cont_ev = np.empty_like(raw_ev, dtype=np.float32)

    for j in range(d_cont):
        col_tr = raw_tr[:, j].astype(np.float64, copy=False)
        col_ev = raw_ev[:, j].astype(np.float64, copy=False)
        fin_tr = col_tr[np.isfinite(col_tr)]
        fill_v = float(np.median(fin_tr)) if len(fin_tr) > 0 else 0.0
        if not np.all(np.isfinite(col_tr)):
            col_tr = np.where(np.isfinite(col_tr), col_tr, fill_v)
        if not np.all(np.isfinite(col_ev)):
            col_ev = np.where(np.isfinite(col_ev), col_ev, fill_v)

        sd_raw = float(np.std(col_tr)) if len(col_tr) > 1 else 0.0
        # Zero-variance constant columns on train (e.g., is_post_unk/is_chnl_unk/is_city_unk=0 on all train rows)
        # carry zero learned signal; zeroing both train and eval prevents +10,000 OOD explosions on test!
        if sd_raw < 1e-6:
            X_cont_tr[:, j] = 0.0
            X_cont_ev[:, j] = 0.0
            continue

        is_binary_col = (float(np.min(col_tr)) >= 0.0) and (float(np.max(col_tr)) <= 1.0) and (
            len(np.unique(col_tr[: min(len(col_tr), 10_000)])) <= 2
        )
        if not is_binary_col and len(col_tr) >= 10:
            q01, q25, q50, q75, q99 = np.quantile(col_tr, [0.01, 0.25, 0.50, 0.75, 0.99])
            tr_min = float(np.min(col_tr))
            if tr_min >= 0.0 and (q99 - q50) > 5.0 * max(q50 - q01, 1e-3):
                col_tr = np.log1p(np.maximum(col_tr, 0.0))
                col_ev = np.log1p(np.maximum(col_ev, 0.0))
            elif sd_raw > 1e-4 and abs(float(np.mean(col_tr)) - q50) > 0.75 * sd_raw:
                col_tr = np.arcsinh(col_tr)
                col_ev = np.arcsinh(col_ev)

        med = float(np.median(col_tr)) if len(col_tr) > 0 else 0.0
        iqr = float(np.quantile(col_tr, 0.75) - np.quantile(col_tr, 0.25)) if len(col_tr) > 1 else 1.0
        sd = float(np.std(col_tr)) if len(col_tr) > 1 else 1.0
        min_scale = 0.5 if is_binary_col else 1e-3
        scale = max(iqr, sd, min_scale)
        tr_sc = np.clip((col_tr - med) / scale, -8.0, 8.0)
        lo_ev = max(-8.0, float(np.min(tr_sc)) - 1.5)
        hi_ev = min(8.0, float(np.max(tr_sc)) + 1.5)
        X_cont_tr[:, j] = tr_sc.astype(np.float32)
        X_cont_ev[:, j] = np.clip((col_ev - med) / scale, lo_ev, hi_ev).astype(np.float32)

    return (
        X_cont_tr,
        X_cat_tr,
        y_sub.astype(np.float32),
        w_sub.astype(np.float32),
        X_cont_ev,
        X_cat_ev,
        cat_dims,
    )


def fit_predict_distributional(
    X_train: Any,
    y_train: np.ndarray,
    w_train: np.ndarray | None,
    X_eval: Any,
    tau_grid: tuple[float, ...] | list[float] | np.ndarray | None = None,
    seed: int = 42,
    *,
    epochs: int = 20,
    batch_size: int = 4096,
    max_train_rows: int = 2_000_000,
    use_gpu: bool = True,
    timeout_sec: int = 900,
) -> dict[str, np.ndarray]:
    """Fit Tabular DCNv2+ResNet+LogNormal model (CUDA via GPU_PYTHON or CPU fallback)."""
    from src import config

    taus = np.asarray(tau_grid if tau_grid is not None else config.TAU_GRID, dtype=np.float64)
    if taus.ndim != 1 or len(taus) == 0:
        raise ValueError("tau_grid must be a non-empty 1D sequence")

    X_cont_tr, X_cat_tr, y_sub, w_sub, X_cont_ev, X_cat_ev, cat_dims = _prepare_nn_arrays(
        X_train, y_train, w_train, X_eval, max_train_rows=max_train_rows, seed=seed
    )
    n_sub = len(y_sub)

    if n_sub < 2000:
        eff_epochs = max(int(epochs), 35)
        eff_bs = min(128, max(16, n_sub // 4))
        eff_hidden = 128
        eff_lr = 3e-3
        eff_drop = 0.05
    else:
        eff_epochs = int(epochs)
        eff_bs = int(batch_size)
        eff_hidden = 256
        eff_lr = 1.5e-3
        eff_drop = 0.1

    hparams: dict[str, Any] = {
        "seed": int(seed),
        "epochs": eff_epochs,
        "batch_size": eff_bs,
        "lr": eff_lr,
        "hidden_dim": eff_hidden,
        "n_cross": 2,
        "n_res": 3,
        "dropout": eff_drop,
    }

    env_skip = os.environ.get("F4_SKIP_GPU", "0") == "1"
    gpu_py = Path(config.GPU_PYTHON)
    ran_gpu = False
    Q_eval: np.ndarray
    mu_log: np.ndarray
    sig_log: np.ndarray

    if use_gpu and not env_skip and n_sub >= 200 and gpu_py.exists():
        tmp_dir = Path(config.TMP_DIR) / f"torch_nn_{uuid.uuid4().hex[:10]}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        in_path = tmp_dir / "payload.npz"
        out_path = tmp_dir / "preds.npz"
        try:
            np.savez(
                in_path,
                X_cont_tr=X_cont_tr,
                X_cat_tr=X_cat_tr,
                y_tr=y_sub,
                w_tr=w_sub,
                X_cont_ev=X_cont_ev,
                X_cat_ev=X_cat_ev,
                cat_dims=np.asarray(cat_dims, dtype=np.int32),
                tau_grid=taus,
                hparams_json=np.asarray(json.dumps(hparams)),
            )
            env = config.get_w_subprocess_env({"CUBLAS_WORKSPACE_CONFIG": ":4096:8"})
            proc = subprocess.run(
                [
                    str(gpu_py),
                    "-m",
                    "src.models.torch_nn",
                    "--worker-in",
                    str(in_path),
                    "--worker-out",
                    str(out_path),
                ],
                cwd=str(config.ROOT_DIR),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
            if proc.returncode == 0 and out_path.exists():
                with np.load(out_path, allow_pickle=False) as res:
                    Q_eval = np.asarray(res["Q"], dtype=np.float64)
                    mu_log = np.asarray(res["mu_log"], dtype=np.float64)
                    sig_log = np.asarray(res["sigma_log"], dtype=np.float64)
                ran_gpu = True
            else:
                # Only fall back if CUDA device unavailable; surface genuine worker errors
                err_txt = (proc.stderr or "") + "\n" + (proc.stdout or "")
                if "CUDA_UNAVAILABLE" in err_txt:
                    ran_gpu = False
                else:
                    raise RuntimeError(
                        f"GPU_PYTHON torch_nn worker failed (rc={proc.returncode}): {err_txt.strip()[-1200:]}"
                    )
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    if not ran_gpu:
        Q_eval, mu_log, sig_log = _train_and_predict_torch(
            X_cont_tr=X_cont_tr,
            X_cat_tr=X_cat_tr,
            y_tr=y_sub,
            w_tr=w_sub,
            X_cont_ev=X_cont_ev,
            X_cat_ev=X_cat_ev,
            cat_dims=cat_dims,
            tau_grid=taus,
            hparams=hparams,
            device_str="cpu",
        )

    Q_eval = _postprocess_quantiles(Q_eval)
    mu_log = np.nan_to_num(mu_log, nan=float(math.log(160.0)), posinf=7.6778, neginf=0.0)
    sig_log = np.clip(np.nan_to_num(sig_log, nan=0.35, posinf=2.0, neginf=0.05), 0.05, 2.0)
    mu_hat = np.clip(np.exp(np.clip(mu_log + 0.5 * sig_log**2, 0.0, 7.6778)), 1.0, 2160.0)
    sigma_hat = np.clip(mu_hat * np.sqrt(np.maximum(np.expm1(sig_log**2), 1e-4)), 1.0, 600.0)
    return {
        "Q": Q_eval,
        "mu_hat": mu_hat,
        "sigma_hat": sigma_hat,
        "mu_log": mu_log,
        "sigma_log": sig_log,
        "tau_grid": taus,
    }


def fit_predict_quantiles(
    X_train: Any,
    y_train: np.ndarray,
    w_train: np.ndarray | None,
    X_eval: Any,
    tau_grid: tuple[float, ...] | list[float] | np.ndarray | None = None,
    seed: int = 42,
    *,
    return_aux: bool = False,
    epochs: int = 20,
    batch_size: int = 4096,
    max_train_rows: int = 2_000_000,
    use_gpu: bool = True,
    timeout_sec: int = 900,
) -> np.ndarray | dict[str, np.ndarray]:
    """Train Tabular DCNv2+ResNet+LogNormal network and return conditional quantiles."""
    out = fit_predict_distributional(
        X_train=X_train,
        y_train=y_train,
        w_train=w_train,
        X_eval=X_eval,
        tau_grid=tau_grid,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        max_train_rows=max_train_rows,
        use_gpu=use_gpu,
        timeout_sec=timeout_sec,
    )
    return out if return_aux else out["Q"]


def fit(
    X_train: Any,
    y_train: np.ndarray,
    sample_weight: np.ndarray | None = None,
    *,
    seed: int = 42,
    epochs: int = 20,
    batch_size: int = 4096,
    max_train_rows: int = 2_000_000,
    use_gpu: bool = True,
) -> dict[str, Any]:
    """Deferred state wrapper matching fit/predict_quantiles adapter."""
    return {
        "X_train": X_train,
        "y_train": np.asarray(y_train, dtype=np.float64),
        "sample_weight": None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64),
        "seed": int(seed),
        "epochs": int(epochs),
        "batch_size": int(batch_size),
        "max_train_rows": int(max_train_rows),
        "use_gpu": bool(use_gpu),
    }


def predict_quantiles(
    fitted: dict[str, Any],
    X_eval: Any,
    tau_grid: tuple[float, ...] | list[float] | np.ndarray | None = None,
) -> np.ndarray:
    return fit_predict_quantiles(
        fitted["X_train"],
        fitted["y_train"],
        fitted["sample_weight"],
        X_eval,
        tau_grid=tau_grid,
        seed=fitted["seed"],
        epochs=fitted["epochs"],
        batch_size=fitted["batch_size"],
        max_train_rows=fitted["max_train_rows"],
        use_gpu=fitted["use_gpu"],
    )


def _run_worker(in_path: str, out_path: str) -> int:
    if not torch.cuda.is_available():
        sys.stderr.write("CUDA_UNAVAILABLE\n")
        return 2

    with np.load(in_path, allow_pickle=False) as data:
        X_cont_tr = np.asarray(data["X_cont_tr"], dtype=np.float32)
        X_cat_tr = np.asarray(data["X_cat_tr"], dtype=np.int32)
        y_tr = np.asarray(data["y_tr"], dtype=np.float32)
        w_tr = np.asarray(data["w_tr"], dtype=np.float32)
        X_cont_ev = np.asarray(data["X_cont_ev"], dtype=np.float32)
        X_cat_ev = np.asarray(data["X_cat_ev"], dtype=np.int32)
        cat_dims = [int(v) for v in np.asarray(data["cat_dims"], dtype=np.int32).tolist()]
        tau_grid = np.asarray(data["tau_grid"], dtype=np.float64)
        hparams = json.loads(str(data["hparams_json"].item()))

    gc.collect()
    Q_eval, mu_log, sig_log = _train_and_predict_torch(
        X_cont_tr=X_cont_tr,
        X_cat_tr=X_cat_tr,
        y_tr=y_tr,
        w_tr=w_tr,
        X_cont_ev=X_cont_ev,
        X_cat_ev=X_cat_ev,
        cat_dims=cat_dims,
        tau_grid=tau_grid,
        hparams=hparams,
        device_str="cuda:0",
    )
    np.savez(
        out_path,
        Q=Q_eval.astype(np.float64),
        mu_log=mu_log.astype(np.float64),
        sigma_log=sig_log.astype(np.float64),
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="torch_nn GPU worker entrypoint")
    parser.add_argument("--worker-in", type=str, required=True)
    parser.add_argument("--worker-out", type=str, required=True)
    args = parser.parse_args(argv)
    return _run_worker(args.worker_in, args.worker_out)


if __name__ == "__main__":
    raise SystemExit(main())
