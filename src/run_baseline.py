from __future__ import annotations

import argparse
import gc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.ensemble import HistGradientBoostingRegressor

from src import config, cv_split, features, metrics, stage_stats

_CANDIDATE_CAT_COLS: tuple[str, ...] = (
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


def _select_hgbr_cat_cols(X_tr: pd.DataFrame, X_val: pd.DataFrame) -> list[str]:
    cat_cols: list[str] = []
    for col in _CANDIDATE_CAT_COLS:
        if col not in X_tr.columns:
            continue
        tr_min = int(X_tr[col].min())
        tr_max = int(X_tr[col].max())
        val_min = int(X_val[col].min())
        val_max = int(X_val[col].max())
        if min(tr_min, val_min) >= 0 and max(tr_max, val_max) < 250 and int(X_tr[col].nunique()) <= 245:
            cat_cols.append(col)
    return cat_cols


def run_baseline(
    splits: list[str] | None = None,
    max_iter: int = 150,
    max_train_rows: int | None = None,
    log: bool = True,
    cfg: Any = None,
    ledger_path: Path | None = None,
    artifacts_dir: Path | None = None,
) -> dict[str, Any]:
    """Run HistGradientBoostingRegressor mean & quantile baseline across M1 temporal splits."""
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

    core_path = Path(getattr(cfg, "TRAIN_CORE_PARQUET", config.TRAIN_CORE_PARQUET))
    stages_path = Path(getattr(cfg, "TRAIN_STAGES_PARQUET", config.TRAIN_STAGES_PARQUET))
    if not core_path.exists():
        raise FileNotFoundError(f"Missing train_core parquet: {core_path}")

    core_df = pq.read_table(core_path).to_pandas()
    stages_df = stage_stats.read_signal_stages(stages_path) if stages_path.exists() else None

    target_ledger = Path(ledger_path or getattr(cfg, "LEDGER_PATH", config.LEDGER_PATH))
    target_art = Path(artifacts_dir or getattr(cfg, "ARTIFACTS_DIR", config.ARTIFACTS_DIR))
    target_art.mkdir(parents=True, exist_ok=True)

    fold_mean_records: list[dict[str, Any]] = []
    fold_quant_records: list[dict[str, Any]] = []
    oof_truth_parts: list[pd.DataFrame] = []
    oof_mean_parts: list[pd.DataFrame] = []
    oof_quant_parts: list[pd.DataFrame] = []

    for sp in selected_splits:
        (X_tr, y_tr, w_tr, meta_tr), (X_val, y_val, meta_val) = features.build_fold_datasets(
            sp,
            cfg=cfg,
            train_core_df=core_df,
            train_stages_df=stages_df,
        )
        del meta_tr

        if max_train_rows is not None and len(X_tr) > max_train_rows:
            rng = np.random.default_rng(config.RANDOM_SEED)
            keep_idx = np.sort(rng.choice(len(X_tr), size=max_train_rows, replace=False))
            X_tr = X_tr.iloc[keep_idx].reset_index(drop=True)
            y_tr = y_tr[keep_idx]
            w_tr = w_tr[keep_idx]

        cat_cols = _select_hgbr_cat_cols(X_tr, X_val)
        min_leaf = min(100, max(5, len(X_tr) // 20))
        common_kwargs: dict[str, Any] = {
            "max_iter": max_iter,
            "max_leaf_nodes": 63,
            "min_samples_leaf": min_leaf,
            "learning_rate": 0.08,
            "l2_regularization": 1.0,
            "categorical_features": cat_cols if cat_cols else None,
            "random_state": config.RANDOM_SEED,
        }

        m_mean = HistGradientBoostingRegressor(loss="squared_error", **common_kwargs)
        m_mean.fit(X_tr, y_tr, sample_weight=w_tr)
        pred_mean = np.maximum(1.0, m_mean.predict(X_val))

        m_q90 = HistGradientBoostingRegressor(loss="quantile", quantile=0.90, **common_kwargs)
        m_q90.fit(X_tr, y_tr, sample_weight=w_tr)
        pred_q90 = m_q90.predict(X_val)

        m_q97 = HistGradientBoostingRegressor(loss="quantile", quantile=0.97, **common_kwargs)
        m_q97.fit(X_tr, y_tr, sample_weight=w_tr)
        pred_q97 = m_q97.predict(X_val)

        pred_qbase = np.maximum.reduce([pred_q90, pred_q97 - config.SEVERE_OVER_HOURS, np.ones_like(pred_q90)])

        truth_df = pd.DataFrame(
            {
                "pkg_no": meta_val["pkg_no"].astype(str).to_numpy(),
                "lgs_company_nm": meta_val["lgs_company_nm"].astype(str).to_numpy(),
                "y_total_hours": y_val.astype(np.float64),
            }
        )
        mean_pred_df = pd.DataFrame(
            {"pkg_no": truth_df["pkg_no"].to_numpy(), "pred_hours": pred_mean.astype(np.float64)}
        )
        q_pred_df = pd.DataFrame(
            {"pkg_no": truth_df["pkg_no"].to_numpy(), "pred_hours": pred_qbase.astype(np.float64)}
        )

        res_mean = metrics.evaluate_predictions(
            truth_df,
            mean_pred_df,
            exp_id="baseline_m2_mean",
            notes=f"HGBR squared_error IPCW baseline ({sp.name}, max_iter={max_iter})",
            log=log,
            split_name=sp.name,
            ledger_path=target_ledger,
        )
        res_quant = metrics.evaluate_predictions(
            truth_df,
            q_pred_df,
            exp_id="baseline_m2_quantile",
            notes=f"HGBR max(q90, q97-24) IPCW baseline ({sp.name}, max_iter={max_iter})",
            log=log,
            split_name=sp.name,
            ledger_path=target_ledger,
        )

        fold_mean_records.append(res_mean)
        fold_quant_records.append(res_quant)
        oof_truth_parts.append(truth_df)
        oof_mean_parts.append(mean_pred_df)
        oof_quant_parts.append(q_pred_df)

        print(
            f"[{sp.name}] mean: A={res_mean['A']:.4f} B={res_mean['B']:.4f} ME={res_mean['ME']:.4f} | "
            f"quant: A={res_quant['A']:.4f} B={res_quant['B']:.4f} ME={res_quant['ME']:.4f} "
            f"pen_ontime={res_quant['pen_ontime']:.4f} pen_severe={res_quant['pen_severe']:.4f}"
        )

        del X_tr, X_val, y_tr, w_tr, meta_val, m_mean, m_q90, m_q97
        gc.collect()

    del core_df, stages_df
    gc.collect()

    pooled_truth = pd.concat(oof_truth_parts, ignore_index=True)
    pooled_mean = pd.concat(oof_mean_parts, ignore_index=True)
    pooled_quant = pd.concat(oof_quant_parts, ignore_index=True)
    pooled_name = "+".join(sp.name for sp in selected_splits)

    # Log mean OOF BEFORE quantile OOF so ledger.iloc[-1] is baseline_m2_quantile_oof and A[-1] < A[0]
    oof_mean_res = metrics.evaluate_predictions(
        pooled_truth,
        pooled_mean,
        exp_id="baseline_m2_mean_oof",
        notes=f"Pooled OOF HGBR mean baseline ({pooled_name}, max_iter={max_iter})",
        log=log,
        split_name="pooled_oof",
        ledger_path=target_ledger,
    )
    oof_quant_res = metrics.evaluate_predictions(
        pooled_truth,
        pooled_quant,
        exp_id="baseline_m2_quantile_oof",
        notes=f"Pooled OOF HGBR max(q90, q97-24) baseline ({pooled_name}, max_iter={max_iter})",
        log=log,
        split_name="pooled_oof",
        ledger_path=target_ledger,
    )

    oof_artifact_path = target_art / "baseline_m2_oof.csv"
    if log:
        combined_oof = pooled_truth.copy()
        combined_oof["pred_hours"] = pooled_quant["pred_hours"].to_numpy(dtype=np.float64)
        combined_oof.to_csv(oof_artifact_path, index=False, encoding="utf-8")

    print(
        f"[pooled_oof] baseline_m2_mean_oof: A={oof_mean_res['A']:.4f} B={oof_mean_res['B']:.4f} "
        f"ME={oof_mean_res['ME']:.4f} pen_ontime={oof_mean_res['pen_ontime']:.4f} "
        f"pen_severe={oof_mean_res['pen_severe']:.4f}"
    )
    print(
        f"[pooled_oof] baseline_m2_quantile_oof: A={oof_quant_res['A']:.4f} B={oof_quant_res['B']:.4f} "
        f"ME={oof_quant_res['ME']:.4f} pen_ontime={oof_quant_res['pen_ontime']:.4f} "
        f"pen_severe={oof_quant_res['pen_severe']:.4f}"
    )

    return {
        "fold_mean": fold_mean_records,
        "fold_quantile": fold_quant_records,
        "oof_mean": oof_mean_res,
        "oof_quantile": oof_quant_res,
        "oof_artifact_path": oof_artifact_path,
    }


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Milestone M2 HistGradientBoostingRegressor baseline across temporal CV splits.",
    )
    parser.add_argument(
        "--splits",
        type=str,
        default="all",
        help="Comma-separated split names (e.g. roll_aug25,roll_sep03,hold_sep12) or 'all'.",
    )
    parser.add_argument(
        "--max-iter",
        type=int,
        default=150,
        help="Maximum boosting iterations per HGBR model (default: 150).",
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=None,
        help="Optional cap on training rows per fold for smoke tests.",
    )
    parser.add_argument(
        "--no-log",
        action="store_true",
        help="Do not append to experiments/ledger.csv or write OOF artifact CSV.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    splits_arg = None if args.splits.strip().lower() == "all" else [
        s.strip() for s in args.splits.split(",") if s.strip()
    ]
    run_baseline(
        splits=splits_arg,
        max_iter=args.max_iter,
        max_train_rows=args.max_train_rows,
        log=not args.no_log,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
