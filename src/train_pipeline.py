from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src import config, cv_split, features, metrics, stage_stats
from src.models import ensemble, hgbr, linear_quantile, torch_nn

_MODEL_META: dict[str, tuple[str, Any]] = {
    "hgbr": ("m3_iter1_hgbr", hgbr),
    "torch_nn": ("m3_iter2_torch_nn", torch_nn),
    "linear_quantile": ("m3_iter3_linear_quantile", linear_quantile),
}


def _quantile_policy_pred(Q: np.ndarray, taus: np.ndarray) -> np.ndarray:
    idx_90 = int(np.argmin(np.abs(taus - config.ONTIME_TARGET)))
    idx_97 = int(np.argmin(np.abs(taus - (1.0 - config.SEVERE_TARGET))))
    return np.maximum.reduce([Q[:, idx_90], Q[:, idx_97] - config.SEVERE_OVER_HOURS, np.ones(len(Q), dtype=np.float64)])


def _compute_probabilistic_metrics(Q: np.ndarray, y: np.ndarray, taus: np.ndarray) -> dict[str, Any]:
    pin_by_tau: dict[str, float] = {}
    pin_vec = np.empty(len(taus), dtype=np.float64)
    for j, t in enumerate(taus):
        err = y - Q[:, j]
        p = float(np.mean(np.maximum(float(t) * err, (float(t) - 1.0) * err)))
        pin_vec[j] = p
        pin_by_tau[f"{float(t):.3f}"] = p

    mean_pin = float(np.mean(pin_vec))
    if len(taus) >= 2:
        trapz_fn = getattr(np, "trapezoid", None) or np.trapz
        crps = float(2.0 * trapz_fn(pin_vec, taus))
    else:
        crps = float(2.0 * mean_pin)

    idx_90 = int(np.argmin(np.abs(taus - 0.90)))
    idx_97 = int(np.argmin(np.abs(taus - 0.97)))
    cov_90 = float(np.mean(y <= Q[:, idx_90]))
    cov_97 = float(np.mean(y <= Q[:, idx_97]))
    return {
        "mean_pinball": mean_pin,
        "crps_trapz": crps,
        "q90_coverage": cov_90,
        "q97_coverage": cov_97,
        "pinball_per_tau": pin_by_tau,
    }


def _cap_train_rows_stratified(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    max_train_rows: int,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    n = len(X_tr)
    if n <= max_train_rows:
        return X_tr, y_tr, w_tr
    rng = np.random.default_rng(seed)
    if "carrier_id" in X_tr.columns:
        c_arr = X_tr["carrier_id"].to_numpy()
        uniq_c, counts = np.unique(c_arr, return_counts=True)
        lo, hi = 1, int(np.max(counts))
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if int(np.sum(np.minimum(counts, mid))) <= max_train_rows:
                lo = mid
            else:
                hi = mid - 1
        eff_cap = max(1, lo)
        keep_parts = []
        mult_parts = []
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
        keep_idx = keep_idx[order]
        mult = mult[order]
    else:
        keep_idx = np.sort(rng.choice(n, size=max_train_rows, replace=False))
        mult = np.full(len(keep_idx), float(n) / float(max_train_rows), dtype=np.float64)

    w_new = w_tr[keep_idx] * mult
    w_mean = float(np.mean(w_new)) if len(w_new) > 0 else 1.0
    if w_mean > 0.0:
        w_new = w_new / w_mean
    return X_tr.iloc[keep_idx].reset_index(drop=True), y_tr[keep_idx], w_new


def run_train_pipeline(
    splits: list[str] | None = None,
    models: list[str] | None = None,
    max_train_rows: int | None = None,
    hgbr_max_iter: int = 150,
    nn_epochs: int = 20,
    nn_batch_size: int = 4096,
    skip_gpu: bool = False,
    seed: int = config.RANDOM_SEED,
    log: bool = True,
    cfg: Any = None,
    ledger_path: Path | None = None,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Run sequential multi-family probabilistic M3 CV pipeline, ensemble, causal calibration, and artifact logging."""
    cfg = cfg or config
    if hasattr(cfg, "ensure_project_dirs"):
        cfg.ensure_project_dirs()
    else:
        config.ensure_project_dirs()

    all_splits = cv_split.get_temporal_splits(include_aug=True)
    if splits:
        wanted = set(splits)
        selected_splits = [sp for sp in all_splits if sp.name in wanted]
        if not selected_splits:
            raise ValueError(f"No matching splits for {splits}; available={[s.name for s in all_splits]}")
    else:
        selected_splits = all_splits

    if models:
        selected_models = [m.strip() for m in models if m.strip()]
        for m in selected_models:
            if m not in _MODEL_META:
                raise ValueError(f"Unknown model family '{m}'; valid={list(_MODEL_META.keys())}")
    else:
        selected_models = ["hgbr", "torch_nn", "linear_quantile"]

    core_path = Path(getattr(cfg, "TRAIN_CORE_PARQUET", config.TRAIN_CORE_PARQUET))
    stages_path = Path(getattr(cfg, "TRAIN_STAGES_PARQUET", config.TRAIN_STAGES_PARQUET))
    if not core_path.exists():
        raise FileNotFoundError(f"Missing train_core parquet: {core_path}")

    core_df = pq.read_table(core_path).to_pandas()
    stages_df = stage_stats.read_signal_stages(stages_path) if stages_path.exists() else None

    target_ledger = Path(ledger_path or getattr(cfg, "LEDGER_PATH", config.LEDGER_PATH))
    target_art = Path(artifacts_dir or getattr(cfg, "ARTIFACTS_DIR", config.ARTIFACTS_DIR))
    target_art.mkdir(parents=True, exist_ok=True)

    taus = np.asarray(config.TAU_GRID, dtype=np.float64)

    family_fold_Q: dict[str, list[np.ndarray]] = {m: [] for m in selected_models}
    family_fold_mu: dict[str, list[np.ndarray]] = {m: [] for m in selected_models}
    family_fold_sig: dict[str, list[np.ndarray]] = {m: [] for m in selected_models}
    family_fold_truth: list[pd.DataFrame] = []
    meta_oof_parts: list[pd.DataFrame] = []
    vol_oof_parts: list[np.ndarray] = []
    fold_idx_parts: list[np.ndarray] = []
    split_name_parts: list[str] = []

    for f_idx, sp in enumerate(selected_splits):
        print(f"[M3] Building causal fold datasets for {sp.name} (t_cut={sp.t_cut})...")
        (X_tr, y_tr, w_tr, meta_tr), (X_val, y_val, meta_val) = features.build_fold_datasets(
            sp,
            cfg=cfg,
            train_core_df=core_df,
            train_stages_df=stages_df,
        )
        del meta_tr

        if max_train_rows is not None and len(X_tr) > max_train_rows:
            X_tr, y_tr, w_tr = _cap_train_rows_stratified(X_tr, y_tr, w_tr, max_train_rows=max_train_rows, seed=seed + f_idx)

        val_vol = (
            X_val["causal_carrier_prev24h_vol"].to_numpy(dtype=np.float32)
            if "causal_carrier_prev24h_vol" in X_val.columns
            else np.ones(len(X_val), dtype=np.float32)
        )
        truth_df = pd.DataFrame(
            {
                "pkg_no": meta_val["pkg_no"].astype(str).to_numpy(),
                "lgs_company_nm": meta_val["lgs_company_nm"].astype(str).to_numpy(),
                "y_total_hours": y_val.astype(np.float64),
            }
        )
        meta_part = pd.DataFrame(
            {
                "pkg_no": meta_val["pkg_no"].astype(str).to_numpy(),
                "lgs_company_nm": meta_val["lgs_company_nm"].astype(str).to_numpy(),
                "pay_time": pd.to_datetime(meta_val["pay_time"]).to_numpy(),
                "issue_time": pd.to_datetime(meta_val["issue_time"]).to_numpy(),
                "y_total_hours": y_val.astype(np.float64),
                "split_name": np.full(len(y_val), sp.name, dtype=object),
                "fold_idx": np.full(len(y_val), f_idx, dtype=np.int32),
                "causal_carrier_prev24h_vol": val_vol,
            }
        )
        family_fold_truth.append(truth_df)
        meta_oof_parts.append(meta_part)
        vol_oof_parts.append(val_vol)
        fold_idx_parts.append(np.full(len(y_val), f_idx, dtype=np.int32))
        split_name_parts.append(sp.name)

        for m_name in selected_models:
            print(f"[M3][{sp.name}] Fitting {m_name} on n_train={len(X_tr):,}, n_val={len(X_val):,}...")
            if m_name == "hgbr":
                res = hgbr.fit_predict_quantiles(
                    X_tr,
                    y_tr,
                    w_tr,
                    X_val,
                    tau_grid=taus,
                    seed=seed,
                    return_aux=True,
                    max_iter=hgbr_max_iter,
                )
            elif m_name == "torch_nn":
                res = torch_nn.fit_predict_quantiles(
                    X_tr,
                    y_tr,
                    w_tr,
                    X_val,
                    tau_grid=taus,
                    seed=seed,
                    return_aux=True,
                    epochs=nn_epochs,
                    batch_size=nn_batch_size,
                    use_gpu=not skip_gpu,
                )
            else:
                res = linear_quantile.fit_predict_quantiles(
                    X_tr,
                    y_tr,
                    w_tr,
                    X_val,
                    tau_grid=taus,
                    seed=seed,
                    return_aux=True,
                )

            Q_f = np.asarray(res["Q"], dtype=np.float64)
            mu_f = np.asarray(res["mu_hat"], dtype=np.float64)
            sig_f = np.asarray(res["sigma_hat"], dtype=np.float64)
            family_fold_Q[m_name].append(Q_f)
            family_fold_mu[m_name].append(mu_f)
            family_fold_sig[m_name].append(sig_f)

            prob_m = _compute_probabilistic_metrics(Q_f, y_val, taus)
            print(
                f"[M3][{sp.name}][{m_name}] mean_pinball={prob_m['mean_pinball']:.4f} "
                f"crps={prob_m['crps_trapz']:.4f} cov90={prob_m['q90_coverage']:.4f} cov97={prob_m['q97_coverage']:.4f}"
            )
            gc.collect()

        del X_tr, X_val, y_tr, w_tr, meta_val, y_val
        gc.collect()

    del core_df, stages_df
    gc.collect()

    pooled_truth = pd.concat(family_fold_truth, ignore_index=True)
    pooled_meta = pd.concat(meta_oof_parts, ignore_index=True)
    y_oof = pooled_truth["y_total_hours"].to_numpy(dtype=np.float64)
    carriers_oof = pooled_truth["lgs_company_nm"].to_numpy(dtype=object)
    vol_oof = np.concatenate(vol_oof_parts).astype(np.float64)
    fold_idx_oof = np.concatenate(fold_idx_parts)
    pooled_split_label = "+".join(split_name_parts)

    summary: dict[str, Any] = {
        "splits": split_name_parts,
        "models": selected_models,
        "tau_grid": taus.tolist(),
        "families": {},
    }

    family_oof_Q: dict[str, np.ndarray] = {}
    for m_name in selected_models:
        exp_base, _ = _MODEL_META[m_name]
        Q_list = family_fold_Q[m_name]
        mu_list = family_fold_mu[m_name]
        sig_list = family_fold_sig[m_name]

        for f_idx, sp in enumerate(selected_splits):
            pred_f = _quantile_policy_pred(Q_list[f_idx], taus)
            pred_df_f = pd.DataFrame(
                {"pkg_no": family_fold_truth[f_idx]["pkg_no"].to_numpy(), "pred_hours": pred_f}
            )
            res_f = metrics.evaluate_predictions(
                family_fold_truth[f_idx],
                pred_df_f,
                exp_id=exp_base,
                notes=f"M3 {m_name} quantile policy ({sp.name})",
                log=log,
                split_name=sp.name,
                ledger_path=target_ledger,
            )
            print(f"[{sp.name}][{exp_base}] A={res_f['A']:.4f} B={res_f['B']:.4f} ME={res_f['ME']:.4f}")

        Q_oof_m = np.vstack(Q_list)
        mu_oof_m = np.concatenate(mu_list)
        sig_oof_m = np.concatenate(sig_list)
        family_oof_Q[m_name] = Q_oof_m

        pred_oof_m = _quantile_policy_pred(Q_oof_m, taus)
        pred_df_oof_m = pd.DataFrame({"pkg_no": pooled_truth["pkg_no"].to_numpy(), "pred_hours": pred_oof_m})
        res_oof_m = metrics.evaluate_predictions(
            pooled_truth,
            pred_df_oof_m,
            exp_id=f"{exp_base}_oof",
            notes=f"M3 {m_name} pooled OOF ({pooled_split_label})",
            log=log,
            split_name="pooled_oof",
            ledger_path=target_ledger,
        )
        prob_oof_m = _compute_probabilistic_metrics(Q_oof_m, y_oof, taus)
        summary["families"][m_name] = {
            "score": {k: res_oof_m[k] for k in ("ME", "pen_ontime", "pen_severe", "B", "A")},
            "probabilistic": prob_oof_m,
        }
        print(
            f"[pooled_oof][{exp_base}_oof] A={res_oof_m['A']:.4f} B={res_oof_m['B']:.4f} "
            f"pinball={prob_oof_m['mean_pinball']:.4f} crps={prob_oof_m['crps_trapz']:.4f}"
        )

        if log:
            np.savez(
                target_art / f"m3_oof_{m_name}.npz",
                Q=Q_oof_m.astype(np.float32),
                tau_grid=taus,
                mu_hat=mu_oof_m.astype(np.float32),
                sigma_hat=sig_oof_m.astype(np.float32),
                fold_idx=fold_idx_oof,
            )

    # Iter 4: Causal per-fold Ensemble Raw (weights fitted strictly on prior folds f' < f)
    Q_oof_list = [family_oof_Q[m] for m in selected_models]
    n_total = len(y_oof)
    n_models = len(selected_models)
    Q_raw_oof = np.empty((n_total, len(taus)), dtype=np.float64)

    for f_idx, sp in enumerate(selected_splits):
        f_mask = fold_idx_oof == f_idx
        prior_mask = fold_idx_oof < f_idx
        if int(np.sum(prior_mask)) >= 50:
            w_fold = ensemble.fit_quantile_blend_weights(
                [q[prior_mask] for q in Q_oof_list],
                y_oof[prior_mask],
                tau_grid=taus,
                seed=seed + f_idx,
            )
        else:
            w_fold = np.full((n_models, len(taus)), 1.0 / float(n_models), dtype=np.float64)
        Q_raw_f = ensemble.blend_quantiles([q[f_mask] for q in Q_oof_list], weights=w_fold, enforce_monotone=True)
        Q_raw_oof[f_mask] = Q_raw_f

        pred_raw_f = _quantile_policy_pred(Q_raw_f, taus)
        pred_df_raw_f = pd.DataFrame({"pkg_no": family_fold_truth[f_idx]["pkg_no"].to_numpy(), "pred_hours": pred_raw_f})
        res_raw_f = metrics.evaluate_predictions(
            family_fold_truth[f_idx],
            pred_df_raw_f,
            exp_id="m3_iter4_ensemble_raw",
            notes=f"M3 raw multi-family ensemble ({sp.name})",
            log=log,
            split_name=sp.name,
            ledger_path=target_ledger,
        )
        print(f"[{sp.name}][m3_iter4_ensemble_raw] A={res_raw_f['A']:.4f} B={res_raw_f['B']:.4f} ME={res_raw_f['ME']:.4f}")

    pred_raw_oof = _quantile_policy_pred(Q_raw_oof, taus)
    res_raw_oof = metrics.evaluate_predictions(
        pooled_truth,
        pd.DataFrame({"pkg_no": pooled_truth["pkg_no"].to_numpy(), "pred_hours": pred_raw_oof}),
        exp_id="m3_iter4_ensemble_raw_oof",
        notes=f"M3 raw multi-family ensemble pooled OOF ({pooled_split_label})",
        log=log,
        split_name="pooled_oof",
        ledger_path=target_ledger,
    )
    prob_raw_oof = _compute_probabilistic_metrics(Q_raw_oof, y_oof, taus)
    summary["ensemble_raw"] = {
        "score": {k: res_raw_oof[k] for k in ("ME", "pen_ontime", "pen_severe", "B", "A")},
        "probabilistic": prob_raw_oof,
    }
    print(
        f"[pooled_oof][m3_iter4_ensemble_raw_oof] A={res_raw_oof['A']:.4f} B={res_raw_oof['B']:.4f} "
        f"pinball={prob_raw_oof['mean_pinball']:.4f} crps={prob_raw_oof['crps_trapz']:.4f}"
    )

    # Full-OOF blend weights saved for downstream M4 / full-train test inference
    blend_weights_full = ensemble.fit_quantile_blend_weights(Q_oof_list, y_oof, tau_grid=taus, seed=seed)

    # Iter 5: Strictly causal prior-fold CQR + carrier surge/drift calibration
    Q_cal_oof = np.empty_like(Q_raw_oof)
    for f_idx, sp in enumerate(selected_splits):
        f_mask = fold_idx_oof == f_idx
        prior_mask = fold_idx_oof < f_idx
        if int(np.sum(prior_mask)) >= 50:
            # Recency weights across prior folds
            prior_folds = fold_idx_oof[prior_mask]
            max_pf = int(np.max(prior_folds))
            w_ref = np.where(prior_folds == max_pf, 0.70, 0.30)
            damp = 0.45 if f_idx == 1 else 0.65
            cal = ensemble.fit_conformal_drift_calibrator(
                Q_raw_oof[prior_mask],
                y_oof[prior_mask],
                carriers_oof[prior_mask],
                tau_grid=taus,
                sample_weight=w_ref,
                vol_ref=vol_oof[prior_mask],
                damp_factor=damp,
            )
            cal_res = ensemble.apply_conformal_drift_calibration(
                Q_raw_oof[f_mask],
                cal,
                carriers_eval=carriers_oof[f_mask],
                vol_eval=vol_oof[f_mask],
            )
            Q_cal_f = cal_res["Q"]
        else:
            Q_cal_f = ensemble.enforce_monotone_quantiles(Q_raw_oof[f_mask])
        Q_cal_oof[f_mask] = Q_cal_f

        pred_cal_f = _quantile_policy_pred(Q_cal_f, taus)
        res_cal_f = metrics.evaluate_predictions(
            family_fold_truth[f_idx],
            pd.DataFrame({"pkg_no": family_fold_truth[f_idx]["pkg_no"].to_numpy(), "pred_hours": pred_cal_f}),
            exp_id="m3_iter5_ensemble_cal",
            notes=f"M3 causal CQR+drift calibrated ensemble ({sp.name})",
            log=log,
            split_name=sp.name,
            ledger_path=target_ledger,
        )
        print(f"[{sp.name}][m3_iter5_ensemble_cal] A={res_cal_f['A']:.4f} B={res_cal_f['B']:.4f} ME={res_cal_f['ME']:.4f}")

    mu_cal_oof, sig_cal_oof = ensemble.quantiles_to_moments(Q_cal_oof, taus)
    pred_cal_oof = _quantile_policy_pred(Q_cal_oof, taus)
    res_cal_oof = metrics.evaluate_predictions(
        pooled_truth,
        pd.DataFrame({"pkg_no": pooled_truth["pkg_no"].to_numpy(), "pred_hours": pred_cal_oof}),
        exp_id="m3_iter5_ensemble_cal_oof",
        notes=f"M3 causal CQR+drift calibrated ensemble pooled OOF ({pooled_split_label})",
        log=log,
        split_name="pooled_oof",
        ledger_path=target_ledger,
    )
    prob_cal_oof = _compute_probabilistic_metrics(Q_cal_oof, y_oof, taus)
    summary["ensemble_cal"] = {
        "score": {k: res_cal_oof[k] for k in ("ME", "pen_ontime", "pen_severe", "B", "A")},
        "probabilistic": prob_cal_oof,
        "blend_weights_full": blend_weights_full.tolist(),
    }
    print(
        f"[pooled_oof][m3_iter5_ensemble_cal_oof] A={res_cal_oof['A']:.4f} B={res_cal_oof['B']:.4f} "
        f"ME={res_cal_oof['ME']:.4f} pen_on={res_cal_oof['pen_ontime']:.4f} pen_sev={res_cal_oof['pen_severe']:.4f} "
        f"pinball={prob_cal_oof['mean_pinball']:.4f} crps={prob_cal_oof['crps_trapz']:.4f}"
    )

    oof_pred_path = target_art / "m3_oof_predictions.csv"
    if log:
        np.savez(
            target_art / "m3_oof_quantiles.npz",
            Q=Q_cal_oof.astype(np.float32),
            Q_raw=Q_raw_oof.astype(np.float32),
            Q_cal=Q_cal_oof.astype(np.float32),
            tau_grid=taus,
            mu_hat=mu_cal_oof.astype(np.float32),
            sigma_hat=sig_cal_oof.astype(np.float32),
            blend_weights=blend_weights_full.astype(np.float64),
            model_names=np.asarray(selected_models, dtype=str),
            fold_idx=fold_idx_oof,
            split_names=np.asarray(split_name_parts, dtype=str),
        )
        pq.write_table(pa.Table.from_pandas(pooled_meta, preserve_index=False), target_art / "m3_oof_meta.parquet")
        oof_csv = pooled_truth.copy()
        oof_csv["pred_hours"] = pred_cal_oof.astype(np.float64)
        oof_csv.to_csv(oof_pred_path, index=False, encoding="utf-8")
        with open(target_art / "m3_metrics_summary.json", "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2)

    return {
        "summary": summary,
        "oof_cal": res_cal_oof,
        "oof_raw": res_raw_oof,
        "oof_pred_path": oof_pred_path,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Milestone M3 multi-family probabilistic modeling, ensembling, and causal calibration pipeline.",
    )
    parser.add_argument(
        "--splits",
        type=str,
        default="all",
        help="Comma-separated split names (e.g. roll_aug25,roll_sep03,hold_sep12) or 'all'.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="all",
        help="Comma-separated model families (hgbr,torch_nn,linear_quantile) or 'all'.",
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=None,
        help="Optional training row cap per fold for smoke tests.",
    )
    parser.add_argument(
        "--hgbr-max-iter",
        type=int,
        default=150,
        help="Maximum boosting iterations per HGBR model (default: 150).",
    )
    parser.add_argument(
        "--nn-epochs",
        type=int,
        default=20,
        help="Maximum training epochs for torch_nn (default: 20).",
    )
    parser.add_argument(
        "--nn-batch-size",
        type=int,
        default=4096,
        help="Mini-batch size for torch_nn (default: 4096).",
    )
    parser.add_argument(
        "--skip-gpu",
        action="store_true",
        help="Force CPU PyTorch fallback instead of GPU_PYTHON CUDA subprocess.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=config.RANDOM_SEED,
        help="Random seed for reproducibility (default: 42).",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Do not append to experiments/ledger.csv or write OOF artifacts.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    splits_arg = None if args.splits.strip().lower() == "all" else [
        s.strip() for s in args.splits.split(",") if s.strip()
    ]
    models_arg = None if args.models.strip().lower() == "all" else [
        m.strip() for m in args.models.split(",") if m.strip()
    ]
    run_train_pipeline(
        splits=splits_arg,
        models=models_arg,
        max_train_rows=args.max_train_rows,
        hgbr_max_iter=args.hgbr_max_iter,
        nn_epochs=args.nn_epochs,
        nn_batch_size=args.nn_batch_size,
        skip_gpu=args.skip_gpu,
        seed=args.seed,
        log=not args.no_log,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
