from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src import calibrate, config, metrics


def compute_empirical_lower_bound(
    y_true: np.ndarray,
    T_min: np.ndarray,
    g: np.ndarray | None = None,
) -> dict[str, Any]:
    """
    Return the mean-excess reference of one fixed model quantile policy.

    This is NOT a lower bound over all group-SLA policies or the competition
    objective. The legacy *_lower_bound keys are retained as numeric aliases
    for old consumers; use the explicit reference fields in new reports.
    """
    y_arr = np.asarray(y_true, dtype=np.float64)
    t_arr = np.asarray(T_min, dtype=np.float64)
    if y_arr.ndim != 1 or t_arr.ndim != 1:
        raise ValueError("y_true and T_min must be 1D arrays")
    if len(y_arr) == 0 or len(t_arr) == 0:
        raise ValueError("y_true and T_min must be non-empty")
    if len(y_arr) != len(t_arr):
        raise ValueError(f"Length mismatch: len(y_true)={len(y_arr)} != len(T_min)={len(t_arr)}")
    if not (np.isfinite(y_arr).all() and np.isfinite(t_arr).all()):
        raise ValueError("y_true and T_min must contain only finite values")

    mean_y = float(np.mean(y_arr))
    mean_t = float(np.mean(t_arr))
    me_min = float(max(0.0, mean_t - mean_y))
    regime = 1 if mean_t > mean_y else 2

    out: dict[str, Any] = {
        "reference_scope": "fixed_model_quantile_policy",
        "is_global_lower_bound": False,
        "mean_excess_reference": me_min,
        "legacy_alias_warning": "*_lower_bound fields are deprecated reference aliases, not certified bounds",
        "me_lower_bound": me_min,
        "a_lower_bound": me_min,
        "empirical_lower_bound": me_min,
        "regime": regime,
        "mean_y": mean_y,
        "mean_T_min": mean_t,
        "n_samples": int(len(y_arr)),
    }

    if g is not None:
        g_raw = np.asarray(g, dtype=object)
        if g_raw.ndim != 1:
            raise ValueError("g must be a 1D array")
        if len(g_raw) != len(y_arr):
            raise ValueError(f"Length mismatch: len(g)={len(g_raw)} != len(y_true)={len(y_arr)}")
        g_arr = np.asarray(["<MISSING>" if pd.isna(v) else str(v) for v in g_raw], dtype=object)
        per_carrier: dict[str, dict[str, float | int]] = {}
        n_total = float(len(y_arr))
        for c_val in np.unique(g_arr):
            m = g_arr == c_val
            n_g = int(np.sum(m))
            my_g = float(np.mean(y_arr[m]))
            mt_g = float(np.mean(t_arr[m]))
            per_carrier[str(c_val)] = {
                "N_g": n_g,
                "share_g": float(n_g) / n_total,
                "mean_y_g": my_g,
                "mean_T_min_g": mt_g,
                "excess_mean_g": mt_g - my_g,
                "me_contribution": (float(n_g) / n_total) * (mt_g - my_g),
                "regime_g": 1 if mt_g > my_g else 2,
            }
        out["per_carrier"] = per_carrier
    return out


def _audit_ledger_stability(ledger_df: pd.DataFrame) -> dict[str, Any]:
    """Audit experiment ledger for algebraic validity, monotone improvement, and final convergence."""
    required = {"ME", "pen_ontime", "pen_severe", "B", "A"}
    if not required.issubset(ledger_df.columns) or len(ledger_df) < 2:
        return {"converged": False, "reason": "missing_columns_or_insufficient_rows"}

    num = ledger_df[["ME", "pen_ontime", "pen_severe", "B", "A"]].apply(pd.to_numeric, errors="coerce")
    if num.isna().any().any() or not np.isfinite(num.to_numpy()).all():
        return {"converged": False, "reason": "non_finite_values"}
    if (num < 0.0).any().any():
        return {"converged": False, "reason": "negative_metric_values"}

    b_err = float((num["B"] - (num["ME"] + num["pen_ontime"])).abs().max())
    a_err = float((num["A"] - (num["B"] + num["pen_severe"])).abs().max())
    if b_err > 1e-3 or a_err > 1e-3:
        return {"converged": False, "reason": f"algebraic_mismatch(b_err={b_err},a_err={a_err})"}

    a = num["A"].to_numpy(dtype=np.float64)
    has_splits = "split_name" in ledger_df.columns and ledger_df["split_name"].nunique(dropna=True) > 1
    used_pooled = False
    if has_splits:
        splits_col = ledger_df["split_name"].astype(str)
        pool_mask = (splits_col == "pooled_oof").to_numpy()
        if int(pool_mask.sum()) >= 2:
            a_series = a[pool_mask]
            used_pooled = True
        else:
            # Pick the last split that has >= 2 rows so we never diff across heterogeneous splits
            chosen_split: str | None = None
            for sp_val in reversed(splits_col.tolist()):
                if int((splits_col == sp_val).sum()) >= 2:
                    chosen_split = sp_val
                    break
            if chosen_split is None:
                return {"converged": False, "reason": "insufficient_rows_per_split"}
            a_series = a[(splits_col == chosen_split).to_numpy()]
    else:
        a_series = a

    if len(a_series) < 2:
        return {"converged": False, "reason": "insufficient_series_rows"}

    total_gain = float(a_series[0] - a_series[-1])
    final_delta = abs(float(a_series[-1] - a_series[-2]))
    min_a = float(np.min(a_series))

    if total_gain <= 0.0:
        return {
            "converged": False,
            "reason": "no_net_improvement",
            "total_gain": total_gain,
            "final_delta": final_delta,
        }
    if len(a_series) >= 3 and final_delta > max(2.0, 0.01 * abs(float(a_series[-2]))):
        return {
            "converged": False,
            "reason": "final_delta_not_stabilized",
            "total_gain": total_gain,
            "final_delta": final_delta,
        }
    if a_series[-1] > min_a + max(2.0, 0.01 * abs(min_a)):
        return {
            "converged": False,
            "reason": "pooled_oof_diverged" if used_pooled else "final_row_diverged_above_min",
            "total_gain": total_gain,
            "final_delta": final_delta,
            "min_A": min_a,
            "final_A": float(a_series[-1]),
        }

    out: dict[str, Any] = {
        "converged": True,
        "total_gain": total_gain,
        "final_delta": final_delta,
        "final_A": float(a_series[-1]),
        "min_A": min_a,
    }
    if used_pooled:
        out["pooled_gain"] = total_gain
        out["pooled_delta"] = final_delta
        out["best_pooled_A"] = min_a
    return out


def audit_convergence(ledger_df: pd.DataFrame) -> dict[str, Any]:
    """Compatibility wrapper: ledger arithmetic/stability, never optimality proof.

    A list of different model experiments is not a solver convergence trace.
    Even small last-step changes cannot certify an optimum or exhausted gains.
    """
    result = _audit_ledger_stability(ledger_df)
    stable = bool(result.get("converged", False))
    result.update({"converged": False, "ledger_stable": stable,
                   "optimality_proven": False,
                   "audit_scope": "ledger_arithmetic_and_last_step_stability_only"})
    result.setdefault("reason", "convergence_not_certified_by_experiment_ledger")
    return result


def _oracle_shifted_bound(
    Q: np.ndarray,
    taus: np.ndarray,
    y: np.ndarray,
    carriers: np.ndarray,
) -> dict[str, Any]:
    """Post-hoc carrier-uniform shift reference; not a global optimal bound."""
    idx_90 = int(np.argmin(np.abs(taus - 0.90)))
    idx_97 = int(np.argmin(np.abs(taus - 0.97)))
    T_min = np.maximum(1.0, np.maximum(Q[:, idx_90], Q[:, idx_97] - 24.0))

    T_oracle = T_min.copy()
    for c_val in np.unique(carriers):
        m = carriers == c_val
        y_g = y[m]
        t_g = T_min[m]
        d_on = float(np.quantile(y_g - t_g, 0.90))
        d_sev = float(np.quantile((y_g - 24.0) - t_g, 0.97))
        T_oracle[m] = np.maximum(1.0, t_g + max(d_on, d_sev))

    score_mod = metrics._load_official_score_module()
    sc = score_mod.score(carriers, y, T_oracle)
    lb = compute_empirical_lower_bound(y, T_min, g=carriers)
    return {
        "reference_scope": "fixed_model_quantiles_with_posthoc_carrier_uniform_shifts",
        "is_global_lower_bound": False,
        "optimality_proven": False,
        "mean_excess_reference": float(lb["mean_excess_reference"]),
        "oracle_uniform_shift_reference_A": float(sc["A"]),
        "me_lower_bound": float(lb["me_lower_bound"]),
        "oracle_shifted_T_min_A": float(sc["A"]),
        "oracle_shifted_T_min_ME": float(sc["ME"]),
        "oracle_shifted_T_min_pen_on": float(sc["pen_ontime"]),
        "oracle_shifted_T_min_pen_sev": float(sc["pen_severe"]),
        "regime": int(lb["regime"]),
        "mean_y": float(lb["mean_y"]),
        "mean_T_min": float(lb["mean_T_min"]),
    }


def run_m4_cv_and_audit(
    *,
    log_iterations: bool = True,
    artifacts_dir: Path | None = None,
    ledger_path: Path | None = None,
    only_hardened: bool = False,
) -> dict[str, Any]:
    """
    Run progressive M4 strictly out-of-time calibration iterations on M3 OOF quantiles,
    log to experiments/ledger.csv, write final_calibrated_oof.csv and bounds_audit.json.
    """
    art_dir = Path(artifacts_dir or config.ARTIFACTS_DIR)
    target_ledger = Path(ledger_path or config.LEDGER_PATH)
    npz_path = art_dir / "m3_oof_quantiles.npz"
    meta_path = art_dir / "m3_oof_meta.parquet"
    if not npz_path.exists() or not meta_path.exists():
        raise FileNotFoundError(f"Missing M3 OOF artifacts: {npz_path}, {meta_path}")

    with np.load(npz_path, allow_pickle=False) as z:
        Q_raw = np.asarray(z["Q_raw"], dtype=np.float64)
        taus = np.asarray(z["tau_grid"], dtype=np.float64)
        fold_idx_npz = np.asarray(z["fold_idx"], dtype=np.int32)
        split_names = [str(s) for s in z["split_names"]]

    meta_df = pq.read_table(meta_path).to_pandas()
    y_all = meta_df["y_total_hours"].to_numpy(dtype=np.float64)
    fold_idx = meta_df["fold_idx"].to_numpy(dtype=np.int32) if "fold_idx" in meta_df.columns else fold_idx_npz

    # Compute raw quantile moments for mu_hat (causal, uses only Q_raw)
    from src.models import ensemble

    mu_raw, _ = ensemble.quantiles_to_moments(Q_raw, taus)

    iterations: list[tuple[str, str, dict[str, Any]]] = [
        (
            "m4_iter1_lagrangian_base",
            "M4 Iter1: Per-carrier Lagrangian dual solver on raw ensemble CDF (no Newsvendor buffer)",
            {
                "use_cqr": False,
                "xi_tail": 0.10,
                "tail_scale_override": 1.0,
                "newsvendor_scale": 0.0,
            },
        ),
        (
            "m4_iter2_newsvendor_buffers",
            "M4 Iter2: Per-carrier Lagrangian + Stochastic Newsvendor finite-sample/drift safety buffers",
            {
                "use_cqr": False,
                "xi_tail": 0.15,
                "tail_scale_override": 1.0,
                "newsvendor_scale": 1.0,
            },
        ),
        (
            "m4_iter3_tail_cdf_refined",
            "M4 Iter3: GPD/Lomax upper-tail CDF + recency-weighted asymmetric EB CQR + Newsvendor",
            {
                "use_cqr": True,
                "damp_pos": 0.40,
                "damp_neg": 0.15,
                "eb_m0": 1200.0,
                "recent_fold_weight": 0.95,
                "xi_tail": 0.38,
                "newsvendor_scale": 1.0,
                "surge_alpha": 0.06,
            },
        ),
        (
            "m4_iter4_final_converged",
            "M4 Iter4 (Final): Converged asymmetric EB CQR + vol_ratio surge + GPD tail + Newsvendor + slope-capped Lagrangian",
            {
                "use_cqr": True,
                "damp_pos": 0.55,
                "damp_neg": 0.15,
                "eb_m0": 1000.0,
                "recent_fold_weight": 0.95,
                "xi_tail": 0.40,
                "newsvendor_scale": 1.0,
                "surge_alpha": 0.08,
                "surge_thresh": 1.35,
            },
        ),
        (
            "m4_iter5_hardened",
            "M4 Iter5 (Hardened): Permutation-invariant canonical OOF/dual calibration + NaN-sanitized CQR + GPD tail + Newsvendor",
            {
                "use_cqr": True,
                "damp_pos": 0.55,
                "damp_neg": 0.15,
                "eb_m0": 1000.0,
                "recent_fold_weight": 0.95,
                "xi_tail": 0.40,
                "newsvendor_scale": 1.0,
                "surge_alpha": 0.08,
                "surge_thresh": 1.35,
            },
        ),
    ]
    if only_hardened:
        iterations = [iterations[-1]]

    unique_folds = sorted(np.unique(fold_idx).tolist())
    iter_results: dict[str, Any] = {}
    final_pred_oof: np.ndarray | None = None
    final_res_oof: dict[str, Any] | None = None

    for exp_id, desc, iter_cfg in iterations:
        pred_oof = np.empty(len(y_all), dtype=np.float64)
        for f_id in unique_folds:
            f_mask = fold_idx == f_id
            prior_mask = fold_idx < f_id
            sp_name = split_names[f_id] if f_id < len(split_names) else str(meta_df.loc[f_mask, "split_name"].iloc[0])

            meta_tgt = meta_df.loc[f_mask, ["pkg_no", "lgs_company_nm", "causal_carrier_prev24h_vol"]].reset_index(drop=True)
            cdf_tgt = {"Q": Q_raw[f_mask], "tau_grid": taus, "mu_hat": mu_raw[f_mask]}

            if int(np.sum(prior_mask)) > 0:
                meta_oof = meta_df.loc[prior_mask, ["pkg_no", "lgs_company_nm", "fold_idx", "causal_carrier_prev24h_vol"]].reset_index(drop=True)
                cdf_oof = {"Q": Q_raw[prior_mask], "tau_grid": taus, "mu_hat": mu_raw[prior_mask]}
                y_prior = y_all[prior_mask]
            else:
                meta_oof = None
                cdf_oof = None
                y_prior = None

            T_f = calibrate.calibrate_and_optimize(
                cdf_oof=cdf_oof,
                meta_oof=meta_oof,
                y_oof=y_prior,
                cdf_target=cdf_tgt,
                meta_target=meta_tgt,
                config=iter_cfg,
            )
            pred_oof[f_mask] = T_f

            truth_f = meta_df.loc[f_mask, ["pkg_no", "lgs_company_nm", "y_total_hours"]].reset_index(drop=True)
            pred_df_f = pd.DataFrame({"pkg_no": truth_f["pkg_no"], "pred_hours": T_f})
            res_f = metrics.evaluate_predictions(
                truth_f,
                pred_df_f,
                exp_id=exp_id,
                notes=f"{desc} ({sp_name})",
                log=log_iterations,
                split_name=sp_name,
                ledger_path=target_ledger,
            )
            print(
                f"[{sp_name}][{exp_id}] A={res_f['A']:.4f} B={res_f['B']:.4f} "
                f"ME={res_f['ME']:.4f} pen_on={res_f['pen_ontime']:.4f} pen_sev={res_f['pen_severe']:.4f}",
                flush=True,
            )

        truth_all = meta_df[["pkg_no", "lgs_company_nm", "y_total_hours"]].reset_index(drop=True)
        pred_df_all = pd.DataFrame({"pkg_no": truth_all["pkg_no"], "pred_hours": pred_oof})
        res_all = metrics.evaluate_predictions(
            truth_all,
            pred_df_all,
            exp_id=f"{exp_id}_oof",
            notes=f"{desc} (pooled_oof)",
            log=log_iterations,
            split_name="pooled_oof",
            ledger_path=target_ledger,
        )
        print(
            f"[pooled_oof][{exp_id}_oof] A={res_all['A']:.4f} B={res_all['B']:.4f} "
            f"ME={res_all['ME']:.4f} pen_on={res_all['pen_ontime']:.4f} pen_sev={res_all['pen_severe']:.4f}",
            flush=True,
        )
        iter_results[exp_id] = {k: res_all[k] for k in ("ME", "pen_ontime", "pen_severe", "B", "A")}
        final_pred_oof = pred_oof
        final_res_oof = res_all

    assert final_pred_oof is not None and final_res_oof is not None

    # Save final calibrated OOF predictions (filename contains 'final' and 'calibrated' -> rank 0 discovery)
    final_oof_path = art_dir / "final_calibrated_oof.csv"
    final_oof_df = pd.DataFrame(
        {
            "pkg_no": meta_df["pkg_no"].astype(str),
            "lgs_company_nm": meta_df["lgs_company_nm"].astype(str),
            "y_total_hours": y_all,
            "pred_hours": final_pred_oof,
        }
    )
    final_oof_df.to_csv(final_oof_path, index=False, encoding="utf-8")

    # Compute lower-bound decomposition across pooled_oof & each fold
    carriers_all = meta_df["lgs_company_nm"].astype(str).to_numpy(dtype=object)
    pooled_bounds = _oracle_shifted_bound(Q_raw, taus, y_all, carriers_all)
    split_bounds: dict[str, Any] = {}
    for f_id in unique_folds:
        f_mask = fold_idx == f_id
        sp_name = split_names[f_id] if f_id < len(split_names) else str(meta_df.loc[f_mask, "split_name"].iloc[0])
        sb = _oracle_shifted_bound(Q_raw[f_mask], taus, y_all[f_mask], carriers_all[f_mask])
        score_mod = metrics._load_official_score_module()
        sc_f = score_mod.score(carriers_all[f_mask], y_all[f_mask], final_pred_oof[f_mask])
        sb["achieved_A"] = float(sc_f["A"])
        sb["achieved_ME"] = float(sc_f["ME"])
        sb["achieved_pen_on"] = float(sc_f["pen_ontime"])
        sb["achieved_pen_sev"] = float(sc_f["pen_severe"])
        sb["gap_to_oracle_shifted_T_min"] = float(sc_f["A"]) - sb["oracle_shifted_T_min_A"]
        split_bounds[sp_name] = sb

    ledger_df = pd.read_csv(target_ledger) if target_ledger.exists() else pd.DataFrame()
    conv_audit = audit_convergence(ledger_df) if len(ledger_df) >= 2 else {"converged": False}

    if only_hardened and len(ledger_df) > 0 and "exp_id" in ledger_df.columns:
        merged_iter_results: dict[str, Any] = {}
        pool_rows = ledger_df.loc[ledger_df["split_name"].astype(str) == "pooled_oof"]
        for _, r in pool_rows.iterrows():
            eid = str(r["exp_id"])
            if eid.startswith("m4_iter") and eid.endswith("_oof"):
                base_id = eid[:-4]
                merged_iter_results[base_id] = {
                    k: float(r[k]) for k in ("ME", "pen_ontime", "pen_severe", "B", "A")
                }
        merged_iter_results.update(iter_results)
        iter_results = merged_iter_results

    per_carrier_final = final_res_oof["per_carrier_df"].to_dict(orient="records")
    audit_payload = {
        "empirical_lower_bound": pooled_bounds["me_lower_bound"],
        "a_lower_bound": pooled_bounds["me_lower_bound"],
        "me_lower_bound": pooled_bounds["me_lower_bound"],
        "pooled_oof_bounds": pooled_bounds,
        "pooled_oof_achieved": {k: final_res_oof[k] for k in ("ME", "pen_ontime", "pen_severe", "B", "A", "mean_y", "mean_T")},
        "gap_decomposition_pooled": {
            "total_A": float(final_res_oof["A"]),
            "regime1_mean_floor_ME_lb": pooled_bounds["me_lower_bound"],
            "oracle_shifted_T_min_A": pooled_bounds["oracle_shifted_T_min_A"],
            "newsvendor_safety_and_causal_drift_gap": float(final_res_oof["A"]) - pooled_bounds["oracle_shifted_T_min_A"],
        },
        "splits": split_bounds,
        "iterations_pooled_oof": iter_results,
        "per_carrier_final_oof": per_carrier_final,
        "convergence_audit": conv_audit,
    }
    audit_path = art_dir / "bounds_audit.json"
    with open(audit_path, "w", encoding="utf-8") as fh:
        json.dump(audit_payload, fh, indent=2)

    print(f"Saved final calibrated OOF to {final_oof_path} and bounds audit to {audit_path}")
    return audit_payload


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="M4 Bounds Analysis and Convergence Audit.")
    parser.add_argument(
        "--run-cv",
        action="store_true",
        help="Run progressive M4 CV iterations on m3_oof_quantiles.npz, log to ledger.csv, and write OOF/audit artifacts.",
    )
    parser.add_argument(
        "--append-hardened",
        action="store_true",
        help="Run only m4_iter5_hardened, append to ledger.csv without re-running m4_iter1..4, and update OOF/audit artifacts.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.run_cv:
        run_m4_cv_and_audit(log_iterations=True)
        return 0
    if args.append_hardened:
        run_m4_cv_and_audit(log_iterations=True, only_hardened=True)
        return 0

    ledger_path = config.LEDGER_PATH
    if ledger_path.exists():
        conv = audit_convergence(pd.read_csv(ledger_path))
        print("Ledger convergence audit:", json.dumps(conv, indent=2))
    audit_path = config.ARTIFACTS_DIR / "bounds_audit.json"
    if audit_path.exists():
        print("Existing bounds_audit.json:", audit_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
