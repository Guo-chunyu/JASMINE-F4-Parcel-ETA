from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src import calibrate, config, features, metrics
from src.models import ensemble, hgbr, linear_quantile, torch_nn


def _load_blend_weights(
    artifacts_dir: Path,
    selected_models: list[str],
    n_taus: int,
) -> np.ndarray | None:
    npz_path = artifacts_dir / "m3_oof_quantiles.npz"
    if not npz_path.exists():
        return None
    with np.load(npz_path, allow_pickle=False) as z:
        if "blend_weights" not in z or "model_names" not in z:
            return None
        saved_models = [str(m) for m in z["model_names"]]
        if saved_models != selected_models:
            return None
        w = np.asarray(z["blend_weights"], dtype=np.float64)
        if w.shape == (len(selected_models), n_taus):
            return w
    return None


def _compute_test_diagnostics(
    test_meta_full: pd.DataFrame,
    pred_df: pd.DataFrame,
    t_cut: str,
    cal_info: dict[str, Any],
) -> dict[str, Any]:
    merged = test_meta_full.merge(pred_df, on="pkg_no", how="inner")
    vals = merged["pred_hours"].to_numpy(dtype=np.float64)

    per_carrier: list[dict[str, Any]] = []
    for g, grp in merged.groupby("lgs_company_nm", sort=True):
        gv = grp["pred_hours"].to_numpy(dtype=np.float64)
        per_carrier.append(
            {
                "lgs_company_nm": str(g),
                "N_g": int(len(gv)),
                "share_g": float(len(gv)) / float(len(merged)),
                "mean": float(np.mean(gv)),
                "std": float(np.std(gv)),
                "min": float(np.min(gv)),
                "q10": float(np.quantile(gv, 0.10)),
                "q50": float(np.quantile(gv, 0.50)),
                "q90": float(np.quantile(gv, 0.90)),
                "max": float(np.max(gv)),
            }
        )

    unseen_channels: dict[str, Any] = {}
    if "shpp_chnl" in merged.columns:
        for ch in ("CH_0051", "CH_0032"):
            sub_ch = merged.loc[merged["shpp_chnl"].astype(str) == ch]
            if len(sub_ch) > 0:
                cv = sub_ch["pred_hours"].to_numpy(dtype=np.float64)
                unseen_channels[ch] = {
                    "count": int(len(cv)),
                    "carrier": str(sub_ch["lgs_company_nm"].iloc[0]),
                    "mean": float(np.mean(cv)),
                    "std": float(np.std(cv)),
                    "min": float(np.min(cv)),
                    "max": float(np.max(cv)),
                }

    return {
        "t_cut": str(t_cut),
        "n_rows": int(len(merged)),
        "global": {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "min": float(np.min(vals)),
            "q10": float(np.quantile(vals, 0.10)),
            "q50": float(np.quantile(vals, 0.50)),
            "q90": float(np.quantile(vals, 0.90)),
            "max": float(np.max(vals)),
        },
        "per_carrier": per_carrier,
        "unseen_channels": unseen_channels,
        "calibration_info": cal_info,
    }


def run_predict_test(
    *,
    output_path: Path | None = None,
    t_cut: str = "2026-09-21 00:00:00",
    models: list[str] | None = None,
    max_train_rows: int | None = None,
    hgbr_max_iter: int = 150,
    nn_epochs: int = 20,
    nn_batch_size: int = 4096,
    skip_gpu: bool = False,
    seed: int = config.RANDOM_SEED,
    write_diagnostics: bool = True,
    cfg: Any = None,
) -> dict[str, Any]:
    """Train full M3 model stack sequentially, run M4 calibration, validate, and write submission CSV."""
    cfg = cfg or config
    if hasattr(cfg, "ensure_project_dirs"):
        cfg.ensure_project_dirs()
    else:
        config.ensure_project_dirs()

    out_path = Path(output_path or getattr(cfg, "SUBMISSION_PATH", config.SUBMISSION_PATH))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    art_dir = Path(getattr(cfg, "ARTIFACTS_DIR", config.ARTIFACTS_DIR))

    selected_models = [m.strip() for m in models] if models else ["hgbr", "torch_nn", "linear_quantile"]
    valid_models = {"hgbr", "torch_nn", "linear_quantile"}
    for m in selected_models:
        if m not in valid_models:
            raise ValueError(f"Unknown model family '{m}'; expected subset of {sorted(valid_models)}")

    print(f"[M4][predict_test] Building full-train + test features with t_cut={t_cut}...", flush=True)
    (X_tr, y_tr, w_tr, meta_tr), (X_test, meta_test) = features.build_test_features(
        cfg=cfg,
        t_cut=t_cut,
    )
    del meta_tr
    gc.collect()

    if max_train_rows is not None and len(X_tr) > max_train_rows:
        from src import train_pipeline

        X_tr, y_tr, w_tr = train_pipeline._cap_train_rows_stratified(
            X_tr, y_tr, w_tr, max_train_rows=max_train_rows, seed=seed
        )

    if "causal_carrier_prev24h_vol" in X_test.columns:
        meta_test = meta_test.copy()
        meta_test["causal_carrier_prev24h_vol"] = X_test["causal_carrier_prev24h_vol"].to_numpy(dtype=np.float32)

    taus = np.asarray(getattr(cfg, "TAU_GRID", config.TAU_GRID), dtype=np.float64)
    Q_list: list[np.ndarray] = []

    for m_name in selected_models:
        print(f"[M4][predict_test] Fitting {m_name} on n_train={len(X_tr):,}, n_test={len(X_test):,}...", flush=True)
        if m_name == "hgbr":
            res = hgbr.fit_predict_quantiles(
                X_tr,
                y_tr,
                w_tr,
                X_test,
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
                X_test,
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
                X_test,
                tau_grid=taus,
                seed=seed,
                return_aux=True,
            )
        Q_list.append(np.asarray(res["Q"], dtype=np.float32))
        del res
        gc.collect()

    del X_tr, y_tr, w_tr, X_test
    gc.collect()

    blend_w = _load_blend_weights(art_dir, selected_models, len(taus))
    print(f"[M4][predict_test] Blending {len(Q_list)} families (weights={'m3_oof_full' if blend_w is not None else 'uniform'})...", flush=True)
    Q_blend = ensemble.blend_quantiles(Q_list, weights=blend_w, enforce_monotone=True)
    del Q_list
    gc.collect()

    mu_test, _ = ensemble.quantiles_to_moments(Q_blend, taus)

    print("[M4][predict_test] Running M4 OOF-calibrated Lagrangian + Newsvendor optimizer...", flush=True)
    T_pred, cal_info = calibrate.calibrate_from_oof_artifacts(
        Q_target=Q_blend,
        tau_grid=taus,
        mu_target=mu_test,
        meta_target=meta_test,
        artifacts_dir=art_dir,
    )
    del Q_blend, mu_test
    gc.collect()

    sub_df = pd.DataFrame(
        {
            "pkg_no": meta_test["pkg_no"].astype(str),
            "pred_hours": T_pred.astype(np.float64),
        }
    )
    sub_df = metrics.validate_submission_df(sub_df, expected_pkg_nos=meta_test["pkg_no"].astype(str))

    tmp_out = out_path.parent / f".{out_path.name}.{os.getpid()}.tmp"
    sub_df.to_csv(tmp_out, index=False, encoding="utf-8")
    os.replace(tmp_out, out_path)
    print(f"[M4][predict_test] Wrote validated submission ({len(sub_df):,} rows) to {out_path}")

    # Load test metadata columns for rich per-carrier & unseen-channel diagnostics
    test_path = Path(getattr(cfg, "TEST_PARQUET", config.TEST_PARQUET))
    if test_path.exists():
        test_raw = pq.read_table(test_path, columns=["pkg_no", "lgs_company_nm", "shpp_chnl"]).to_pandas()
        test_raw["pkg_no"] = test_raw["pkg_no"].astype(str)
        # Resolve int32 categorical codes to string names via category_maps.json if encoded
        cat_path = Path(getattr(cfg, "CATEGORY_MAPS_PATH", config.CATEGORY_MAPS_PATH))
        if cat_path.exists() and pd.api.types.is_integer_dtype(test_raw["shpp_chnl"]):
            with open(cat_path, encoding="utf-8") as fh:
                cmap = json.load(fh)
            col_maps = cmap.get("columns", cmap)
            for col in ("lgs_company_nm", "shpp_chnl"):
                if col in col_maps and isinstance(col_maps[col], dict):
                    inv_map = {int(v): str(k) for k, v in col_maps[col].items()}
                    test_raw[col] = test_raw[col].map(inv_map).fillna("<UNK>")
        # Preserve unseen test channels (e.g. CH_0051, CH_0032) mapped to <UNK> in test.parquet
        if (test_raw["shpp_chnl"].astype(str) == "<UNK>").any():
            raw_ch_df: pd.DataFrame | None = None
            raw_csv = Path(getattr(cfg, "RAW_PACKAGE_DIR", config.RAW_PACKAGE_DIR)) / "data" / "test_202609.csv"
            zip_path = Path(getattr(cfg, "ZIP_PATH", config.ZIP_PATH))
            try:
                if raw_csv.exists():
                    raw_ch_df = pd.read_csv(raw_csv, usecols=["pkg_no", "shpp_chnl"], dtype=str)
                elif zip_path.exists():
                    with zipfile.ZipFile(zip_path, "r") as zf:
                        member = "F4_包裹何时到_资料包/data/test_202609.csv"
                        if member in zf.namelist():
                            with zf.open(member, "r") as zfh:
                                raw_ch_df = pd.read_csv(zfh, usecols=["pkg_no", "shpp_chnl"], dtype=str)
            except Exception:
                raw_ch_df = None
            if raw_ch_df is not None and len(raw_ch_df) == len(test_raw):
                ch_map = dict(zip(raw_ch_df["pkg_no"].astype(str), raw_ch_df["shpp_chnl"].astype(str)))
                mapped_ch = test_raw["pkg_no"].map(ch_map)
                test_raw["shpp_chnl"] = mapped_ch.fillna(test_raw["shpp_chnl"])
        diag_meta = test_raw
    else:
        diag_meta = meta_test[["pkg_no", "lgs_company_nm"]].copy()

    diag = _compute_test_diagnostics(diag_meta, sub_df, t_cut=t_cut, cal_info=cal_info)
    print("[M4][predict_test] Global test diagnostics:", json.dumps(diag["global"], indent=2))
    print("[M4][predict_test] Per-carrier test diagnostics:")
    for row in diag["per_carrier"]:
        print(
            f"  {row['lgs_company_nm']}: N={row['N_g']:,} ({100*row['share_g']:.2f}%) "
            f"mean={row['mean']:.2f} std={row['std']:.2f} q50={row['q50']:.2f} q90={row['q90']:.2f} "
            f"range=[{row['min']:.2f}, {row['max']:.2f}]"
        )
    if diag["unseen_channels"]:
        print("[M4][predict_test] Unseen channels:", json.dumps(diag["unseen_channels"], indent=2))

    default_sub = Path(getattr(cfg, "SUBMISSION_PATH", config.SUBMISSION_PATH)).resolve()
    if write_diagnostics and out_path.resolve() == default_sub:
        art_dir.mkdir(parents=True, exist_ok=True)
        diag_path = art_dir / "test_prediction_diagnostics.json"
        with open(diag_path, "w", encoding="utf-8") as fh:
            json.dump(diag, fh, indent=2)
        print(f"[M4][predict_test] Saved diagnostics to {diag_path}")

    return {"output_path": str(out_path), "n_rows": len(sub_df), "diagnostics": diag}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Generate competition test submission CSV. Delegates by default to the canonical V5 6-family "
            "full-data entry point (scripts/run_pipeline.py --stage test); pass --legacy-v1 for the "
            "legacy 3-family M3/M4 fallback."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=str(config.SUBMISSION_PATH),
        help="Destination CSV path for pkg_no,pred_hours predictions (default: outputs/submission.csv).",
    )
    parser.add_argument(
        "--t-cut",
        type=str,
        default="2026-09-21 00:00:00",
        help="Cutoff / recency anchor timestamp for test inference (default: 2026-09-21 00:00:00 = min(test.pay_time)).",
    )
    parser.add_argument(
        "--legacy-v1",
        action="store_true",
        help="Run legacy 3-family M3/M4 path instead of delegating to scripts/run_pipeline.py --stage test.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="hgbr,torch_nn,linear_quantile",
        help="Comma-separated model families for --legacy-v1 mode.",
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=None,
        help="Optional cap on training rows for fast smoke testing (implies --legacy-v1).",
    )
    parser.add_argument(
        "--hgbr-max-iter",
        type=int,
        default=150,
        help="Maximum boosting iterations for HGBR in --legacy-v1 mode (default: 150).",
    )
    parser.add_argument(
        "--nn-epochs",
        type=int,
        default=20,
        help="Training epochs for torch_nn in --legacy-v1 mode (default: 20).",
    )
    parser.add_argument(
        "--nn-batch-size",
        type=int,
        default=4096,
        help="Batch size for torch_nn in --legacy-v1 mode (default: 4096).",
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
        help="Random seed (default: 42).",
    )
    parser.add_argument(
        "--no-diagnostics",
        action="store_true",
        help="Do not write test_prediction_diagnostics.json artifact (legacy mode).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    v5_script = Path(config.ROOT_DIR) / "scripts" / "run_pipeline.py"
    use_v5 = (not args.legacy_v1) and (args.max_train_rows is None) and v5_script.exists()
    if use_v5:
        cmd = [
            sys.executable,
            str(v5_script),
            "--stage",
            "test",
            "--t-cut",
            args.t_cut,
            "--output",
            str(args.output),
            "--seed",
            str(args.seed),
        ]
        if args.skip_gpu:
            cmd.append("--skip-gpu")
        print(
            "[predict_test] Delegating to canonical V5 6-family full-data pipeline: "
            + " ".join(cmd),
            flush=True,
        )
        subprocess.run(cmd, env=config.get_w_subprocess_env(), check=True)
        return 0

    print(
        "[predict_test] Running legacy 3-family fallback. For full V5 6-family production inference, "
        "use: python scripts/run_pipeline.py --stage test",
        flush=True,
    )
    models_list = [m.strip() for m in args.models.split(",") if m.strip()]
    run_predict_test(
        output_path=Path(args.output),
        t_cut=args.t_cut,
        models=models_list,
        max_train_rows=args.max_train_rows,
        hgbr_max_iter=args.hgbr_max_iter,
        nn_epochs=args.nn_epochs,
        nn_batch_size=args.nn_batch_size,
        skip_gpu=args.skip_gpu,
        seed=args.seed,
        write_diagnostics=not args.no_diagnostics,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
