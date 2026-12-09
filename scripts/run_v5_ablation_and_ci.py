"""V5 Controlled Ablation Study + Carrier-Day Block & Package Bootstrap 95% CI."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from scripts.run_pipeline import V5_CAL_CFG, V5_MODELS, _eval_prob_metrics, _prior_vec, _quantile_policy_pred, _load_prediction_cache, _validate_cached_frames
from src import artifact_io, calibrate, config, cv_split, metrics, tail_classifier
from src.models import ensemble
from src.temporal_validation import label_available_mask
from report.artifact_status import validate_run_manifest, file_sha256, manifest_covers


def _bootstrap_ci_for_df(
    df: pd.DataFrame,
    *,
    n_boot: int = 1000,
    seed: int = 42,
    return_draws: bool = False,
) -> dict[str, Any]:
    """Empirical joint package bootstrap and calendar-day block bootstrap.

    The same sampled residual determines ME, on-time, and severe indicators;
    independent normal/binomial surrogates do not preserve this dependence.
    Official penalties SUM over carriers, with no division by carrier count.
    Day blocks preserve within-day dependence, not multi-day serial dependence.
    These CIs condition on fixed fitted predictions, not training uncertainty.
    """
    required = {"lgs_company_nm", "y_total_hours", "pred_hours", "pay_time"}
    if not required.issubset(df.columns) or len(df) == 0 or int(n_boot) < 1:
        raise ValueError("Non-empty predictions with required columns and n_boot >= 1 required")
    if df["lgs_company_nm"].isna().any():
        raise ValueError("Carrier labels must not be missing")
    y = df["y_total_hours"].to_numpy(dtype=np.float64)
    t = df["pred_hours"].to_numpy(dtype=np.float64)
    if not (np.isfinite(y).all() and np.isfinite(t).all() and (t > 0).all()):
        raise ValueError("Finite labels and finite positive predictions required")
    dates = pd.to_datetime(df["pay_time"], errors="raise").dt.floor("D")
    if dates.isna().any():
        raise ValueError("pay_time must not contain NaT")
    rng = np.random.default_rng(seed)
    c_idx, carriers = pd.factorize(df["lgs_company_nm"].astype(str), sort=True)
    n_c = len(carriers)
    diff = t - y
    group_diff = [diff[c_idx == i] for i in range(n_c)]
    pkg = np.empty((int(n_boot), 4), dtype=np.float64)
    # Bound peak memory even for millions of packages. Sampling is exact
    # empirical sampling within each fixed-size carrier stratum.
    chunk_size = 65536
    for b in range(int(n_boot)):
        total_diff = 0.0
        pen_on = 0.0
        pen_sev = 0.0
        for residuals in group_diff:
            n = len(residuals)
            on_count = 0
            severe_count = 0
            for start in range(0, n, chunk_size):
                draw = residuals[rng.integers(0, n, size=min(chunk_size, n-start))]
                total_diff += float(draw.sum())
                on_count += int(np.count_nonzero(draw >= 0.0))
                severe_count += int(np.count_nonzero(draw < -config.SEVERE_OVER_HOURS))
            pen_on += config.PENALTY_WEIGHT * max(0.0, config.ONTIME_TARGET - on_count/n)
            pen_sev += config.PENALTY_WEIGHT * max(0.0, severe_count/n - config.SEVERE_TARGET)
        me = abs(total_diff / len(df))
        pkg[b] = (me, pen_on, pen_sev, me + pen_on + pen_sev)

    d_idx, days = pd.factorize(dates, sort=True)
    n_days = len(days)
    flat = d_idx * n_c + c_idx
    shape = (n_days, n_c)
    day_N = np.bincount(flat, minlength=n_days*n_c).reshape(shape)
    day_diff = np.bincount(flat, weights=diff, minlength=n_days*n_c).reshape(shape)
    day_on = np.bincount(flat, weights=diff >= 0.0, minlength=n_days*n_c).reshape(shape)
    day_sev = np.bincount(flat, weights=diff < -config.SEVERE_OVER_HOURS, minlength=n_days*n_c).reshape(shape)
    blk = np.empty_like(pkg)
    missing_carrier_replicates = 0
    for b in range(int(n_boot)):
        draw = rng.integers(0, n_days, size=n_days)
        cN = day_N[draw].sum(axis=0)
        valid = cN > 0
        missing_carrier_replicates += int(not valid.all())
        r = day_on[draw].sum(axis=0)[valid] / cN[valid]
        severe = day_sev[draw].sum(axis=0)[valid] / cN[valid]
        me = abs(float(day_diff[draw].sum()) / float(cN.sum()))
        pen_on = config.PENALTY_WEIGHT * float(np.maximum(0.0, config.ONTIME_TARGET-r).sum())
        pen_sev = config.PENALTY_WEIGHT * float(np.maximum(0.0, severe-config.SEVERE_TARGET).sum())
        blk[b] = (me, pen_on, pen_sev, me + pen_on + pen_sev)

    def summarize(a: np.ndarray) -> dict[str, float]:
        return {"mean": float(a.mean()), "std": float(a.std()),
                "ci95_lo": float(np.quantile(a, .025)), "ci95_hi": float(np.quantile(a, .975))}

    keys = ("ME", "pen_ontime", "pen_severe", "A")
    result = {
        "n_rows": len(df), "n_days": n_days, "n_boot": int(n_boot),
        "method": {"package": "joint_carrier_stratified_empirical_resampling",
                   "day": "calendar_day_block_resampling",
                   "penalty_aggregation": "sum_over_present_carriers",
                   "scope": "fixed_predictions_only; no model-training or temporal-shift guarantee",
                   "day_limitations": "Does not preserve dependence across calendar days; few days imply unstable intervals"},
        "day_missing_carrier_replicates": missing_carrier_replicates,
        "package_stratified_ci95": {k: summarize(pkg[:,i]) for i,k in enumerate(keys)},
        "day_block_ci95": {k: summarize(blk[:,i]) for i,k in enumerate(keys)},
    }
    if return_draws:
        result["draws"] = {"package_A": pkg[:,3].tolist(), "day_A": blk[:,3].tolist()}
    return result


def _available_calibration_history(meta: pd.DataFrame, cutoff: Any, **aligned: Any):
    """Filter all prior-fold fitting inputs with one label-availability mask."""
    mask = label_available_mask(meta, cutoff)
    if not mask.any():
        raise ValueError(f"No observable calibration labels before {cutoff}")
    out = {}
    for name, values in aligned.items():
        if values is None:
            out[name] = None
        elif len(values) != len(meta):
            raise ValueError(f"Misaligned calibration input {name}")
        elif isinstance(values, pd.DataFrame):
            out[name] = values.loc[mask].reset_index(drop=True)
        else:
            out[name] = np.asarray(values)[mask]
    return meta.loc[mask].reset_index(drop=True), out


def _join_oof_metadata(pred: pd.DataFrame, meta: pd.DataFrame) -> pd.DataFrame:
    """Join by package identity; cache row order must never supply dates/folds."""
    if pred["pkg_no"].duplicated().any() or meta["pkg_no"].duplicated().any():
        raise ValueError("OOF or metadata contains duplicate package IDs")
    if set(pred["pkg_no"]) != set(meta["pkg_no"]):
        raise ValueError("OOF and metadata package sets differ")
    return pred.merge(meta[["pkg_no", "pay_time", "split_name"]], on="pkg_no",
                      how="left", validate="one_to_one", sort=False)


def _reconstruct_causal_stacks(family_fold_Q, selected_models, splits, fold_metas, taus):
    """Same fixed hyperparameters, only observed previous-fold labels may fit weights."""
    prior = _prior_vec(selected_models)
    idx90 = int(np.argmin(np.abs(taus-.9)))
    idx97 = int(np.argmin(np.abs(taus-.97)))
    stacks, std90, std97 = [], [], []
    for f_idx, sp in enumerate(splits):
        current = [family_fold_Q[m][f_idx] for m in selected_models]
        carriers = fold_metas[f_idx]["lgs_company_nm"].astype(str).to_numpy()
        std90.append(np.std(np.column_stack([q[:,idx90] for q in current]),axis=1).astype(np.float32))
        std97.append(np.std(np.column_stack([q[:,idx97] for q in current]),axis=1).astype(np.float32))
        if f_idx == 0 or len(selected_models) == 1:
            blended = ensemble.blend_quantiles(current, weights=prior, enforce_monotone=True)
        else:
            prev_meta = pd.concat(fold_metas[:f_idx], ignore_index=True)
            available = label_available_mask(prev_meta, sp.t_cut)
            if not available.any():
                raise ValueError(f"No observable stacking labels before {sp.t_cut}")
            prior_q = [np.vstack(family_fold_Q[m][:f_idx])[available] for m in selected_models]
            prior_y = prev_meta["y_total_hours"].to_numpy(dtype=np.float64)[available]
            prior_c = prev_meta["lgs_company_nm"].astype(str).to_numpy()[available]
            recency = np.concatenate([np.full(len(fold_metas[k]), .30 if f_idx>1 and k==0 else 1.)
                                      for k in range(f_idx)])[available]
            weights = ensemble.fit_carrier_quantile_stack_weights(
                prior_q, prior_y, prior_c, tau_grid=taus, sample_weight=recency,
                l2_shrink=.25, eb_m0=12000., prior_weights=prior, seed=config.RANDOM_SEED+f_idx)
            blended = ensemble.blend_quantiles_per_carrier(current, carriers, weights, enforce_monotone=True)
        stacks.append(blended.astype(np.float32))
    return stacks, std90, std97


def _eval_cal_variant(
    name: str,
    splits: list[cv_split.SplitSpec],
    Q_stack_folds: list[np.ndarray],
    fold_truths: list[pd.DataFrame],
    fold_metas: list[pd.DataFrame],
    fold_vols: list[np.ndarray],
    fold_extras: list[pd.DataFrame],
    ens_std90_folds: list[np.ndarray],
    ens_std97_folds: list[np.ndarray],
    inner_aug25: dict[str, Any],
    taus: np.ndarray,
    *,
    cal_cfg: dict[str, Any],
    use_stage2: bool = True,
    use_fold0_inner: bool = True,
    seed: int = config.RANDOM_SEED,
) -> dict[str, Any]:
    T_folds: list[np.ndarray] = []
    per_split: dict[str, Any] = {}
    for f_idx, sp in enumerate(splits):
        Q_f = Q_stack_folds[f_idx].astype(np.float64)
        mu_f, _ = ensemble.quantiles_to_moments(Q_f, taus)
        meta_f = fold_metas[f_idx]
        c_f = meta_f["lgs_company_nm"].astype(str).to_numpy(dtype=object)
        v_f = fold_vols[f_idx]
        ex_f = fold_extras[f_idx]

        if f_idx == 0 and not use_fold0_inner:
            T_f = calibrate.calibrate_and_optimize(
                None, None, None,
                {"Q": Q_f, "tau_grid": taus, "mu_hat": mu_f},
                meta_f, config=cal_cfg,
            )
        else:
            if f_idx == 0:
                Q_prev = inner_aug25["Q"]
                mu_prev, _ = ensemble.quantiles_to_moments(Q_prev, taus)
                meta_prev = inner_aug25["meta"]
                y_prev = meta_prev["y_total_hours"].to_numpy(dtype=np.float64)
                c_prev = meta_prev["lgs_company_nm"].astype(str).to_numpy(dtype=object)
                v_prev = meta_prev["causal_carrier_prev24h_vol"].to_numpy(dtype=np.float64)
                s90_prev = inner_aug25["s90"]
                s97_prev = inner_aug25["s97"]
                f_prev = meta_prev["fold_idx"].to_numpy(dtype=np.int32)
                ex_prev = inner_aug25["extra"]
                sw_prev = inner_aug25["sample_weight"]
            else:
                Q_prev = np.vstack(Q_stack_folds[:f_idx]).astype(np.float64)
                mu_prev, _ = ensemble.quantiles_to_moments(Q_prev, taus)
                meta_prev = pd.concat(fold_metas[:f_idx], ignore_index=True)
                y_prev = meta_prev["y_total_hours"].to_numpy(dtype=np.float64)
                c_prev = meta_prev["lgs_company_nm"].astype(str).to_numpy(dtype=object)
                v_prev = np.concatenate(fold_vols[:f_idx])
                s90_prev = np.concatenate(ens_std90_folds[:f_idx])
                s97_prev = np.concatenate(ens_std97_folds[:f_idx])
                f_prev = meta_prev["fold_idx"].to_numpy(dtype=np.int32)
                ex_prev = pd.concat(fold_extras[:f_idx], ignore_index=True)
                sw_prev = None

            meta_prev, aligned = _available_calibration_history(
                meta_prev, sp.t_cut, Q=Q_prev, y=y_prev, c=c_prev, v=v_prev,
                s90=s90_prev, s97=s97_prev, fold=f_prev, extra=ex_prev, weight=sw_prev)
            Q_prev, y_prev, c_prev, v_prev = (aligned[k] for k in ("Q", "y", "c", "v"))
            s90_prev, s97_prev, f_prev = (aligned[k] for k in ("s90", "s97", "fold"))
            ex_prev, sw_prev = aligned["extra"], aligned["weight"]
            mu_prev, _ = ensemble.quantiles_to_moments(Q_prev, taus)

            tgt_payload: dict[str, Any] = {"Q": Q_f, "tau_grid": taus, "mu_hat": mu_f}
            if use_stage2 and float(cal_cfg.get("tail_clf_blend", 0.0)) > 0.0:
                tc_res = tail_classifier.fit_predict_severe_tail_prob(
                    Q_prev, y_prev, c_prev, Q_f, c_f, taus,
                    vol_fit=v_prev, vol_target=v_f,
                    ens_std_q90_fit=s90_prev, ens_std_q97_fit=s97_prev,
                    ens_std_q90_target=ens_std90_folds[f_idx], ens_std_q97_target=ens_std97_folds[f_idx],
                    extra_fit=ex_prev, extra_target=ex_f,
                    fold_fit=f_prev, sample_weight_fit=sw_prev, seed=seed + f_idx,
                )
                tgt_payload["p_severe"] = tc_res["p_severe_target"]
                tgt_payload["T0_severe"] = tc_res["T0_target"]

            oof_payload: dict[str, Any] = {"Q": Q_prev, "tau_grid": taus, "mu_hat": mu_prev}
            if sw_prev is not None:
                oof_payload["sample_weight"] = sw_prev
            T_f = calibrate.calibrate_and_optimize(
                oof_payload, meta_prev, y_prev, tgt_payload, meta_f, config=cal_cfg
            )

        T_folds.append(T_f)
        rf = metrics.evaluate_predictions(
            fold_truths[f_idx],
            pd.DataFrame({"pkg_no": fold_truths[f_idx]["pkg_no"], "pred_hours": T_f}),
            log=False,
        )
        pc = rf["per_carrier_df"]
        per_split[sp.name] = {
            "ME": float(rf["ME"]),
            "pen_ontime": float(rf["pen_ontime"]),
            "pen_severe": float(rf["pen_severe"]),
            "B": float(rf["B"]),
            "A": float(rf["A"]),
            "on_ok": int((pc["r_g"] >= config.ONTIME_TARGET).sum()),
            "sev_ok": int((pc["s_g"] <= config.SEVERE_TARGET).sum()),
        }

    truth_all = pd.concat(fold_truths, ignore_index=True)
    T_all = np.concatenate(T_folds)
    r_all = metrics.evaluate_predictions(
        truth_all,
        pd.DataFrame({"pkg_no": truth_all["pkg_no"], "pred_hours": T_all}),
        log=False,
    )
    pc_all = r_all["per_carrier_df"]
    per_split["pooled_oof"] = {
        "ME": float(r_all["ME"]),
        "pen_ontime": float(r_all["pen_ontime"]),
        "pen_severe": float(r_all["pen_severe"]),
        "B": float(r_all["B"]),
        "A": float(r_all["A"]),
        "on_ok": int((pc_all["r_g"] >= config.ONTIME_TARGET).sum()),
        "sev_ok": int((pc_all["s_g"] <= config.SEVERE_TARGET).sum()),
    }
    print(
        f"[ABLATION][{name:28s}] hold_sep12 A={per_split['hold_sep12']['A']:6.2f} "
        f"(ME={per_split['hold_sep12']['ME']:5.2f}, on={per_split['hold_sep12']['pen_ontime']:5.2f}, "
        f"sev={per_split['hold_sep12']['pen_severe']:5.2f}) | "
        f"pooled A={per_split['pooled_oof']['A']:6.2f} (aug25={per_split['roll_aug25']['A']:6.2f})",
        flush=True,
    )
    return {"name": name, "splits": per_split}


def main(n_boot: int = 200) -> None:
    art_dir = Path(config.ARTIFACTS_DIR)
    checked = validate_run_manifest(Path(config.ROOT_DIR), art_dir / "oof_run_manifest.json")
    if checked["status"] != "CURRENT":
        raise RuntimeError("STALE OOF: regenerate with repaired pipeline before ablation: " + "; ".join(checked["reasons"]))
    oof_manifest = checked["manifest"]
    for required in ("bounds_audit.json", "final_calibrated_oof.csv"):
        if not manifest_covers(Path(config.ROOT_DIR), oof_manifest, art_dir / required):
            raise RuntimeError(f"OOF manifest does not bind {required}")
    cache_dir = Path(oof_manifest["cache_dir"])
    if not cache_dir.is_absolute():
        cache_dir = Path(config.ROOT_DIR) / cache_dir
    splits = cv_split.get_temporal_splits(include_aug=True)
    taus = np.asarray(config.TAU_GRID, dtype=np.float64)
    selected_models = list(V5_MODELS)
    w_prior = _prior_vec(selected_models)

    # Load cached V5 6-family OOF predictions
    family_fold_Q: dict[str, list[np.ndarray]] = {m: [] for m in selected_models}
    fold_truths: list[pd.DataFrame] = []
    fold_metas: list[pd.DataFrame] = []
    fold_vols: list[np.ndarray] = []
    fold_extras: list[pd.DataFrame] = []

    for sp in splits:
        cached = _load_prediction_cache(
            cache_dir, f"oof_{sp.name}", cache_dir/f"meta_{sp.name}.parquet",
            cache_dir/f"extra_{sp.name}.parquet", selected_models, taus,
            oof_manifest["fingerprint"], True)
        if cached is None:
            raise RuntimeError(f"Missing or invalid current prediction cache: {sp.name}")
        meta_p, ex_p, predictions = cached
        fold_metas.append(meta_p)
        fold_extras.append(ex_p)
        fold_vols.append(meta_p["causal_carrier_prev24h_vol"].to_numpy(dtype=np.float32))
        fold_truths.append(meta_p[["pkg_no", "lgs_company_nm", "y_total_hours"]].copy())
        for m in selected_models:
            family_fold_Q[m].append(predictions[m])

    inner_marker = cache_dir / "inner_aug25.manifest.json"
    if not artifact_io.cache_is_valid(inner_marker, oof_manifest["fingerprint"]):
        raise RuntimeError("Missing or invalid current inner OOT cache")

    inner_aug25 = {
        "Q": np.load(cache_dir / "inner_aug25_Q.npy").astype(np.float64),
        "meta": pq.read_table(cache_dir / "inner_aug25_meta.parquet").to_pandas(),
        "extra": pq.read_table(cache_dir / "inner_aug25_extra.parquet").to_pandas(),
        "sample_weight": np.load(cache_dir / "inner_aug25_w.npy").astype(np.float64),
        "s90": np.load(cache_dir / "inner_aug25_s90.npy").astype(np.float64),
        "s97": np.load(cache_dir / "inner_aug25_s97.npy").astype(np.float64),
    }

    _validate_cached_frames(inner_aug25["meta"], inner_aug25["extra"], inner_marker)
    artifact_io.validate_prediction(inner_aug25["Q"], n_rows=len(inner_aug25["meta"]), n_taus=len(taus))

    # Refit the same fixed stacking mechanism with strictly available labels.
    Q_stack_folds, ens_std90_folds, ens_std97_folds = _reconstruct_causal_stacks(
        family_fold_Q, selected_models, splits, fold_metas, taus)

    # Load actual active cal_cfg from bounds_audit.json so ablation is 100% synced with final V5
    audit = json.loads((art_dir / "bounds_audit.json").read_text(encoding="utf-8"))
    active_cal_cfg = dict(audit.get("v5_cal_cfg", V5_CAL_CFG))

    ablations: list[dict[str, Any]] = []

    # A0: Best single model family (raw quantile policy)
    best_m = min(
        selected_models,
        key=lambda m: _eval_prob_metrics(np.vstack(family_fold_Q[m]), pd.concat(fold_truths)["y_total_hours"].to_numpy(), taus)["crps_trapz"],
    )
    a0_splits: dict[str, Any] = {}
    t_m_folds = []
    for f_idx, sp in enumerate(splits):
        tm = _quantile_policy_pred(family_fold_Q[best_m][f_idx].astype(np.float64), taus)
        t_m_folds.append(tm)
        rf = metrics.evaluate_predictions(fold_truths[f_idx], pd.DataFrame({"pkg_no": fold_truths[f_idx]["pkg_no"], "pred_hours": tm}), log=False)
        pc = rf["per_carrier_df"]
        a0_splits[sp.name] = {
            "ME": float(rf["ME"]), "pen_ontime": float(rf["pen_ontime"]), "pen_severe": float(rf["pen_severe"]),
            "B": float(rf["B"]), "A": float(rf["A"]),
            "on_ok": int((pc["r_g"] >= config.ONTIME_TARGET).sum()), "sev_ok": int((pc["s_g"] <= config.SEVERE_TARGET).sum()),
        }
    truth_all = pd.concat(fold_truths, ignore_index=True)
    r_m_all = metrics.evaluate_predictions(truth_all, pd.DataFrame({"pkg_no": truth_all["pkg_no"], "pred_hours": np.concatenate(t_m_folds)}), log=False)
    pc_m = r_m_all["per_carrier_df"]
    a0_splits["pooled_oof"] = {
        "ME": float(r_m_all["ME"]), "pen_ontime": float(r_m_all["pen_ontime"]), "pen_severe": float(r_m_all["pen_severe"]),
        "B": float(r_m_all["B"]), "A": float(r_m_all["A"]),
        "on_ok": int((pc_m["r_g"] >= config.ONTIME_TARGET).sum()), "sev_ok": int((pc_m["s_g"] <= config.SEVERE_TARGET).sum()),
    }
    ablations.append({"name": f"A0_best_single_{best_m}_raw", "splits": a0_splits})
    print(f"[ABLATION][A0_best_single_{best_m}_raw] hold_sep12 A={a0_splits['hold_sep12']['A']:.2f} | pooled A={a0_splits['pooled_oof']['A']:.2f}", flush=True)

    # A1: 6-family adaptive stack raw (no CQR / no Lagrangian)
    a1_splits: dict[str, Any] = {}
    t_s_folds = []
    for f_idx, sp in enumerate(splits):
        ts = _quantile_policy_pred(Q_stack_folds[f_idx].astype(np.float64), taus)
        t_s_folds.append(ts)
        rf = metrics.evaluate_predictions(fold_truths[f_idx], pd.DataFrame({"pkg_no": fold_truths[f_idx]["pkg_no"], "pred_hours": ts}), log=False)
        pc = rf["per_carrier_df"]
        a1_splits[sp.name] = {
            "ME": float(rf["ME"]), "pen_ontime": float(rf["pen_ontime"]), "pen_severe": float(rf["pen_severe"]),
            "B": float(rf["B"]), "A": float(rf["A"]),
            "on_ok": int((pc["r_g"] >= config.ONTIME_TARGET).sum()), "sev_ok": int((pc["s_g"] <= config.SEVERE_TARGET).sum()),
        }
    r_s_all = metrics.evaluate_predictions(truth_all, pd.DataFrame({"pkg_no": truth_all["pkg_no"], "pred_hours": np.concatenate(t_s_folds)}), log=False)
    pc_s = r_s_all["per_carrier_df"]
    a1_splits["pooled_oof"] = {
        "ME": float(r_s_all["ME"]), "pen_ontime": float(r_s_all["pen_ontime"]), "pen_severe": float(r_s_all["pen_severe"]),
        "B": float(r_s_all["B"]), "A": float(r_s_all["A"]),
        "on_ok": int((pc_s["r_g"] >= config.ONTIME_TARGET).sum()), "sev_ok": int((pc_s["s_g"] <= config.SEVERE_TARGET).sum()),
    }
    ablations.append({"name": "A1_6fam_stack_raw", "splits": a1_splits})
    print(f"[ABLATION][A1_6fam_stack_raw           ] hold_sep12 A={a1_splits['hold_sep12']['A']:.2f} | pooled A={a1_splits['pooled_oof']['A']:.2f}", flush=True)

    # A2: w/o Stage-2 Tail Classifier
    cfg_no_s2 = dict(active_cal_cfg, tail_clf_blend=0.0)
    ablations.append(_eval_cal_variant(
        "A2_wo_stage2_tail_clf", splits, Q_stack_folds, fold_truths, fold_metas, fold_vols,
        fold_extras, ens_std90_folds, ens_std97_folds, inner_aug25, taus, cal_cfg=cfg_no_s2, use_stage2=False,
    ))

    # A3: w/o Inverse-Share + 3d Drift Floor + Closed-Loop Slowdown
    cfg_no_inv = dict(
        active_cal_cfg, severe_buffer_scale=1.0, closed_loop_sev_gain=0.0,
        block_drift_scale=0.0, drift_floor_ratio=0.0, overcomp_relax_gain=0.0, tail3d_slowdown_weight=0.0,
    )
    ablations.append(_eval_cal_variant(
        "A3_wo_invshare_and_drift3d", splits, Q_stack_folds, fold_truths, fold_metas, fold_vols,
        fold_extras, ens_std90_folds, ens_std97_folds, inner_aug25, taus, cal_cfg=cfg_no_inv,
    ))

    # A4: w/o V5 Over-Compliance Relaxation & Neg-Damp Release (LSP_0003 ablation)
    cfg_no_oc = dict(active_cal_cfg, damp_neg=0.08, overcomp_relax_gain=0.0)
    ablations.append(_eval_cal_variant(
        "A4_wo_overcomp_relax", splits, Q_stack_folds, fold_truths, fold_metas, fold_vols,
        fold_extras, ens_std90_folds, ens_std97_folds, inner_aug25, taus, cal_cfg=cfg_no_oc,
    ))

    # A5: w/o Fold-0 Inner Pseudo-OOT Calibration (bare cold-start roll_aug25)
    ablations.append(_eval_cal_variant(
        "A5_wo_fold0_inner_oot", splits, Q_stack_folds, fold_truths, fold_metas, fold_vols,
        fold_extras, ens_std90_folds, ens_std97_folds, inner_aug25, taus, cal_cfg=active_cal_cfg, use_fold0_inner=False,
    ))

    # A6: Full V5 Grandmaster Pipeline
    ablations.append(_eval_cal_variant(
        "A6_full_v5_grandmaster", splits, Q_stack_folds, fold_truths, fold_metas, fold_vols,
        fold_extras, ens_std90_folds, ens_std97_folds, inner_aug25, taus, cal_cfg=active_cal_cfg,
    ))

    # Family-complexity comparison: identical calibration and fold-0 cold-start
    # protocol for every variant. No six-family inner blend is reused for a
    # single-family/LOFO model. Compare mature folds; no hyperparameters tuned.
    comparison_models = [("F0_full_same_calibration", selected_models)]
    comparison_models += [(f"F_single_{m}_same_calibration", [m]) for m in selected_models]
    comparison_models += [(f"F_without_{m}_same_calibration", [x for x in selected_models if x != m])
                          for m in selected_models]
    for name, family_subset in comparison_models:
        qs, s90, s97 = _reconstruct_causal_stacks(family_fold_Q, family_subset, splits, fold_metas, taus)
        entry = _eval_cal_variant(
            name, splits, qs, fold_truths, fold_metas, fold_vols, fold_extras,
            s90, s97, inner_aug25, taus, cal_cfg=active_cal_cfg, use_fold0_inner=False)
        entry["models"] = family_subset
        entry["comparison_scope"] = "same fixed calibration; no inner-fold warm start for ALL family variants; compare mature OOT folds"
        ablations.append(entry)

    # Bootstrap 95% CIs on final_calibrated_oof.csv joined with pay_time / split_name
    final_oof = pd.read_csv(art_dir / "final_calibrated_oof.csv")
    meta_all = pd.concat(fold_metas, ignore_index=True)
    final_oof = _join_oof_metadata(final_oof, meta_all)

    boot_cis: dict[str, Any] = {}
    for sp_name in ("roll_aug25", "roll_sep03", "hold_sep12"):
        sub = final_oof.loc[final_oof["split_name"] == sp_name].reset_index(drop=True)
        boot_cis[sp_name] = _bootstrap_ci_for_df(sub, n_boot=n_boot, seed=42)
    boot_cis["pooled_oof"] = _bootstrap_ci_for_df(final_oof, n_boot=n_boot, seed=42)

    for sp_name in ("roll_aug25", "roll_sep03", "hold_sep12", "pooled_oof"):
        ci_b = boot_cis[sp_name]["day_block_ci95"]["A"]
        ci_p = boot_cis[sp_name]["package_stratified_ci95"]["A"]
        print(
            f"[BOOT-95CI][{sp_name:10s}] Day-Block A=[{ci_b['ci95_lo']:.2f}, {ci_b['ci95_hi']:.2f}] (sd={ci_b['std']:.2f}) | "
            f"Pkg-Strat A=[{ci_p['ci95_lo']:.2f}, {ci_p['ci95_hi']:.2f}] (sd={ci_p['std']:.2f})",
            flush=True,
        )

    out_payload = {
        "oof_fingerprint": oof_manifest["fingerprint"],
        "selection_note": "Raw best-single is a descriptive pooled-CRPS selection, not an unbiased model-selection estimate",
        "best_single_family": best_m,
        "active_v5_cal_cfg": active_cal_cfg,
        "ablations": ablations,
        "bootstrap_95ci": boot_cis,
    }
    out_p = art_dir / "v5_ablation_ci.json"
    temp_p = out_p.with_suffix(".json.tmp")
    temp_p.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    temp_p.replace(out_p)
    root = Path(config.ROOT_DIR)
    sources = dict(oof_manifest["source_hashes"])
    for relative in ("scripts/run_v5_ablation_and_ci.py", "report/artifact_status.py"):
        sources[relative] = file_sha256(root / relative)
    inputs = {**oof_manifest["input_hashes"], **oof_manifest["output_hashes"]}
    fingerprint = hashlib.sha256(json.dumps({"sources": sources, "oof": oof_manifest["fingerprint"],
                                             "n_boot": n_boot}, sort_keys=True).encode()).hexdigest()
    manifest = {"schema_version": 1, "status": "complete", "run_id": fingerprint,
                "fingerprint": fingerprint, "oof_fingerprint": oof_manifest["fingerprint"],
                "source_hashes": sources, "input_hashes": inputs,
                "output_hashes": {str(out_p.relative_to(root)): file_sha256(out_p)},
                "models": selected_models, "taus": taus.tolist(), "seed": config.RANDOM_SEED,
                "cache_dir": str(cache_dir), "bootstrap_replicates": n_boot}
    manifest_p = art_dir / "ablation_run_manifest.json"
    manifest_tmp = manifest_p.with_suffix(".json.tmp")
    manifest_tmp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest_tmp.replace(manifest_p)
    print(f"[ABLATION+CI] Saved {out_p}!", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-bootstrap", dest="n_boot", type=int, default=200,
                        help="Empirical replicates; default 200 for runtime, use >=1000 for final intervals")
    args = parser.parse_args()
    if args.n_boot < 1:
        parser.error("--n-bootstrap must be positive")
    main(n_boot=args.n_boot)
