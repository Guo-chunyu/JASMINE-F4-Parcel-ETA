from __future__ import annotations

import argparse
import gc
import json
from importlib import metadata as importlib_metadata
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src import (
    artifact_io,
    bounds_analysis,
    calibrate,
    censoring,
    config,
    cv_split,
    features,
    metrics,
    stage_stats,
    tail_classifier,
)
from src.temporal_validation import label_available_mask
from src.models import catboost_q, ensemble, hgbr, lgbm, linear_quantile, torch_nn, xgb_q

V5_MODELS: tuple[str, ...] = ("lgbm", "xgb_q", "catboost_q", "hgbr", "torch_nn", "linear_quantile")
V4_MODELS: tuple[str, ...] = V5_MODELS
V3_MODELS: tuple[str, ...] = V5_MODELS
V2_MODELS: tuple[str, ...] = V5_MODELS

_V5_EXP_PREFIX: dict[str, str] = {
    "lgbm": "v5_iter0a_lgbm",
    "xgb_q": "v5_iter0b_xgb_q",
    "catboost_q": "v5_iter0c_catboost_q",
    "hgbr": "v5_iter0d_hgbr",
    "torch_nn": "v5_iter0e_torch_nn",
    "linear_quantile": "v5_iter0f_linear_q",
}

# Prior weights for 6-family super stacking (moderate l2_shrink=0.25 lets SLSQP adapt per quantile & carrier)
_V5_STACK_PRIOR: dict[str, float] = {
    "lgbm": 0.19,
    "xgb_q": 0.22,
    "catboost_q": 0.21,
    "hgbr": 0.15,
    "torch_nn": 0.08,
    "linear_quantile": 0.15,
}

# Canonical V5 closed-loop inverse-share Lagrangian + 3d slowdown + over-compliance relaxation config
V5_CAL_CFG: dict[str, Any] = {
    "use_cqr": True,
    "damp_pos": 0.34,
    "damp_neg": 0.24,
    "eb_m0": 1200.0,
    "recent_fold_weight": 0.90,
    "xi_tail": 0.41,
    "newsvendor_scale": 1.0,
    "severe_buffer_scale": 1.55,
    "closed_loop_sev_gain": 0.20,
    "overcomp_relax_gain": 0.45,
    "tail3d_slowdown_weight": 0.55,
    "tail_clf_blend": 0.48,
    "surge_alpha": 0.14,
    "surge_thresh": 1.15,
    "carrier_mean_guardrail_cap": 1.22,
    "block_drift_scale": 0.78,
    "drift_floor_ratio": 0.65,
    "surge_tail_floor_w": 1.0,
}
# Backwards-compatible alias
V3_CAL_CFG: dict[str, Any] = V5_CAL_CFG

# Unified V5 hyperparameters shared identically across 3-fold OOF and full 5.27M Test (zero OOF-Test param drift!)
V5_MODEL_PARAMS: dict[str, dict[str, Any]] = {
    "lgbm": {
        "n_estimators": 220,
        "learning_rate": 0.065,
        "num_leaves": 75,
        "min_child_samples": 260,
        "subsample": 0.75,
        "colsample_bytree": 0.70,
        "reg_lambda": 10.0,
        "max_bin": 127,
    },
    "xgb_q": {
        "n_estimators": 220,
        "learning_rate": 0.070,
        "max_depth": 7,
        "min_child_weight": 180.0,
        "subsample": 0.80,
        "colsample_bytree": 0.70,
        "reg_lambda": 10.0,
    },
    "catboost_q": {
        "iterations": 220,
        "learning_rate": 0.088,
        "depth": 6,
        "l2_leaf_reg": 8.0,
        "max_train_rows": 2_500_000,
    },
    "hgbr": {
        "max_iter": 180,
    },
    "torch_nn": {
        "epochs": 18,
        "batch_size": 8192,
        "max_train_rows": 2_500_000,
        "timeout_sec": 1800,
    },
    "linear_quantile": {},
}
V4_MODEL_PARAMS: dict[str, dict[str, Any]] = V5_MODEL_PARAMS


def _calibration_config(stage: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    result = dict(V5_CAL_CFG)
    if stage == "test":
        result.update(recent_fold_weight=0.85, ipcw_align_alpha=1.0, ipcw_align_cap=6.0)
    if overrides:
        result.update(overrides)
    return result


def _worker_runtime_snapshot(python_path: Path, dependencies: dict[str, Any]) -> dict[str, Any]:
    """Inspect the explicitly selected worker interpreter, without importing/training models."""
    if Path(python_path).resolve() == Path(sys.executable).resolve():
        return {"python": sys.version, "executable": sys.executable, "dependencies": dependencies}
    code = (
        "import json,sys; from importlib import metadata; "
        f"names={list(dependencies)!r}; "
        "installed={d.metadata['Name'].lower().replace('_','-'):d.version for d in metadata.distributions() if d.metadata.get('Name')}; "
        "print(json.dumps({'python':sys.version,'executable':sys.executable,"
        "'dependencies':{n:installed.get(n.lower().replace('_','-')) for n in names}}))"
    )
    result = subprocess.run([str(python_path), "-B", "-c", code], capture_output=True, text=True,
                             check=True, timeout=60, env=config.get_w_subprocess_env())
    return json.loads(result.stdout)


def _run_identity(cfg: Any, models: list[str], taus: np.ndarray, *, seed: int,
                  skip_gpu: bool, t_cut: str, stage: str,
                  cal_cfg_override: dict[str, Any] | None = None) -> dict[str, Any]:
    """Bind cached predictions to the complete executable/data/configuration identity."""
    code_root = Path(__file__).resolve().parent.parent
    sources = [*code_root.glob("src/**/*.py"), *code_root.glob("scripts/**/*.py")]
    source_hashes = artifact_io.hash_files(sources, code_root)
    dependencies = {}
    for name in ("numpy", "pandas", "pyarrow", "scipy", "scikit-learn", "lightgbm", "xgboost", "catboost", "torch"):
        try:
            dependencies[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            dependencies[name] = None
    gpu_python = Path(getattr(cfg, "GPU_PYTHON", sys.executable))
    gpu_runtime = _worker_runtime_snapshot(gpu_python, dependencies) if not skip_gpu else None
    input_paths = [Path(getattr(cfg, key)) for key in
                   ("TRAIN_CORE_PARQUET", "TRAIN_STAGES_PARQUET", "TEST_PARQUET", "ZIP_PATH")]
    for key in ("CATEGORY_MAPS_PATH", "SHPP_POST_NO_MAP_PATH", "SCORE_SCRIPT_PATH"):
        p = Path(getattr(cfg, key, "__missing__"))
        if p.is_file():
            input_paths.append(p)
    identity = {
        "pipeline_version": "5.0-repair1", "stage": stage,
        "source_hashes": source_hashes, "source_root": str(code_root),
        "source_fingerprint": artifact_io.fingerprint(source_hashes),
        "input_hashes": artifact_io.hash_files(input_paths, Path(cfg.ROOT_DIR)),
        "models": list(models), "taus": taus.tolist(), "seed": int(seed),
        "skip_gpu": bool(skip_gpu), "t_cut": str(pd.Timestamp(t_cut)),
        "runtime": {"python": sys.version, "executable": sys.executable, "dependencies": dependencies,
                    "primary_python": str(getattr(cfg, "PRIMARY_PYTHON", sys.executable)),
                    "gpu_python": str(gpu_python), "gpu_runtime": gpu_runtime},
        "model_params": {m: V5_MODEL_PARAMS[m] for m in models},
        "stack_prior": _prior_vec(models).tolist(),
        "cal_cfg": _calibration_config(stage, cal_cfg_override),
        "splits": [{"name": s.name, "t_cut": str(s.t_cut), "val_start": str(s.val_start),
                    "val_end": str(s.val_end)} for s in cv_split.get_temporal_splits(include_aug=True)],
        "calibration_policy": "local_oot_label_available; final_test_competition_full_train",
    }
    identity["fingerprint"] = artifact_io.fingerprint(identity)
    return identity


def _validate_cached_frames(meta: pd.DataFrame, extra: pd.DataFrame, marker: Path) -> None:
    row_hash = artifact_io.validate_row_ids(meta["pkg_no"])
    info = json.loads(marker.read_text(encoding="utf-8"))
    if row_hash != info["row_identity"] or len(extra) != len(meta):
        raise ValueError("Cached row identity/order mismatch")
    if not np.isfinite(extra.select_dtypes(include=[np.number]).to_numpy()).all():
        raise ValueError("Cached extra features contain non-finite values")


def _load_prediction_cache(cache_dir: Path, prefix: str, meta_path: Path, extra_path: Path,
                           models: list[str], taus: np.ndarray, identity: str,
                           use_cache: bool) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]] | None:
    marker = cache_dir / f"{prefix}.manifest.json"
    if not use_cache or not artifact_io.cache_is_valid(marker, identity):
        return None
    try:
        meta = pq.read_table(meta_path).to_pandas()
        extra = pq.read_table(extra_path).to_pandas()
        _validate_cached_frames(meta, extra, marker)
        predictions = {m: artifact_io.validate_prediction(
            np.load(cache_dir / f"{prefix}_{m}.npy", allow_pickle=False),
            n_rows=len(meta), n_taus=len(taus)) for m in models}
        return meta, extra, predictions
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _publish_prediction_cache(cache_dir: Path, prefix: str, meta_path: Path, extra_path: Path,
                              models: list[str], taus: np.ndarray, identity: str,
                              meta: pd.DataFrame) -> None:
    for m in models:
        artifact_io.validate_prediction(np.load(cache_dir / f"{prefix}_{m}.npy", allow_pickle=False),
                                        n_rows=len(meta), n_taus=len(taus))
    files = [meta_path, extra_path, *(cache_dir / f"{prefix}_{m}.npy" for m in models)]
    artifact_io.publish_cache(cache_dir / f"{prefix}.manifest.json", identity, files, meta["pkg_no"])


def _prior_vec(selected_models: list[str]) -> np.ndarray:
    v = np.array([_V5_STACK_PRIOR.get(m, 1.0 / len(selected_models)) for m in selected_models], dtype=np.float64)
    return v / max(float(np.sum(v)), 1e-12)


def _quantile_policy_pred(Q: np.ndarray, taus: np.ndarray) -> np.ndarray:
    idx_90 = int(np.argmin(np.abs(taus - config.ONTIME_TARGET)))
    idx_97 = int(np.argmin(np.abs(taus - (1.0 - config.SEVERE_TARGET))))
    return np.maximum.reduce(
        [Q[:, idx_90], Q[:, idx_97] - config.SEVERE_OVER_HOURS, np.ones(len(Q), dtype=np.float64)]
    )


def _extract_tail_extra(X_df: pd.DataFrame) -> pd.DataFrame:
    cols = [c for c in tail_classifier.TAIL_BUSINESS_FEATS if c in X_df.columns]
    return X_df[cols].reset_index(drop=True)


def _fit_predict_one_family(
    m_name: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    X_ev: pd.DataFrame,
    taus: np.ndarray,
    *,
    seed: int,
    skip_gpu: bool = False,
    importance_out: dict[str, dict[str, float]] | None = None,
) -> np.ndarray:
    t0 = time.time()
    p = V5_MODEL_PARAMS.get(m_name, {})
    if m_name == "lgbm":
        Q = lgbm.fit_predict_quantiles(
            X_tr, y_tr, w_tr, X_ev, tau_grid=taus, seed=seed, importance_out=importance_out, **p
        )
    elif m_name == "xgb_q":
        Q = xgb_q.fit_predict_quantiles(X_tr, y_tr, w_tr, X_ev, tau_grid=taus, use_gpu=not skip_gpu, seed=seed, **p)
    elif m_name == "catboost_q":
        Q = catboost_q.fit_predict_quantiles(X_tr, y_tr, w_tr, X_ev, tau_grid=taus, seed=seed, **p)
    elif m_name == "hgbr":
        Q = hgbr.fit_predict_quantiles(X_tr, y_tr, w_tr, X_ev, tau_grid=taus, seed=seed, **p)
    elif m_name == "torch_nn":
        Q = torch_nn.fit_predict_quantiles(X_tr, y_tr, w_tr, X_ev, tau_grid=taus, use_gpu=not skip_gpu, seed=seed, **p)
    elif m_name == "linear_quantile":
        Q = linear_quantile.fit_predict_quantiles(X_tr, y_tr, w_tr, X_ev, tau_grid=taus, seed=seed, **p)
    else:
        raise ValueError(f"Unknown V5 model family: {m_name}")
    dt = time.time() - t0
    print(f"    [V5] {m_name} finished in {dt:.1f}s -> Q shape={Q.shape}", flush=True)
    return np.asarray(Q, dtype=np.float32)


def _run_model_worker(
    m_name: str,
    cache_dir: Path,
    out_file: Path,
    *,
    seed: int,
    skip_gpu: bool = False,
    imp_file: Path | None = None,
) -> None:
    """Isolated single-model subprocess worker guaranteeing 100% OS RAM reclamation between models."""
    taus = np.asarray(config.TAU_GRID, dtype=np.float64)
    print(f"    [V5][WORKER:{m_name}] Loading scratch matrices from {cache_dir}...", flush=True)
    X_tr = pq.read_table(cache_dir / "train_X.parquet").to_pandas()
    y_tr = np.load(cache_dir / "train_y.npy")
    w_tr = np.load(cache_dir / "train_w.npy")
    X_ev = pq.read_table(cache_dir / "eval_X.parquet").to_pandas()
    imp_buf: dict[str, dict[str, float]] | None = {} if (imp_file is not None and m_name == "lgbm") else None
    Q_m = _fit_predict_one_family(
        m_name, X_tr, y_tr, w_tr, X_ev, taus, seed=seed, skip_gpu=skip_gpu, importance_out=imp_buf
    )
    artifact_io.validate_prediction(Q_m, n_rows=len(X_ev), n_taus=len(taus))
    artifact_io.atomic_save_npy(out_file, Q_m)
    if imp_buf is not None and imp_file is not None and len(imp_buf) > 0:
        artifact_io.atomic_write_json(imp_file, imp_buf)
    del X_tr, y_tr, w_tr, X_ev, Q_m
    gc.collect()


def _launch_worker(
    m_name: str,
    cache_dir: Path,
    out_file: Path,
    *,
    seed: int,
    skip_gpu: bool = False,
    imp_file: Path | None = None,
) -> None:
    sub_env = config.get_w_subprocess_env({"PYTHONPATH": str(config.ROOT_DIR)})
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-model",
        m_name,
        "--cache-dir",
        str(cache_dir),
        "--out-file",
        str(out_file),
        "--seed",
        str(seed),
    ]
    if imp_file is not None:
        cmd.extend(["--imp-file", str(imp_file)])
    if skip_gpu:
        cmd.append("--skip-gpu")
    subprocess.run(cmd, cwd=str(config.ROOT_DIR), env=sub_env, check=True)


def _cleanup_scratch(cache_dir: Path) -> None:
    for name in ("train_X.parquet", "eval_X.parquet", "train_y.npy", "train_w.npy"):
        p = cache_dir / name
        if p.exists():
            p.unlink()


def _load_or_build_inner_aug25(
    cache_dir: Path,
    cfg: Any,
    *,
    seed: int,
    skip_gpu: bool,
    use_cache: bool,
    cache_identity: str = "",
) -> dict[str, Any]:
    """
    Build strictly causal pre-2026-08-25 inner pseudo-OOT fold to calibrate fold 0 (roll_aug25).

    Anti-leakage guarantee:
    - Every train and inner-val row AND every stage timestamp satisfies sign_time < 2026-08-25 00:00:00.
    - Inner train uses sign_time < 2026-08-11 00:00:00; inner val uses pay_time in [08-11, 08-16) with sign_time < 08-25.
    - Empirical IPCW weights at t_cut=2026-08-25 de-bias the ~10% right truncation in inner val.
    - Never mixed into pooled_oof evaluation, roll_sep03/hold_sep12, or Test calibration.
    """
    q_p = cache_dir / "inner_aug25_Q.npy"
    meta_p = cache_dir / "inner_aug25_meta.parquet"
    extra_p = cache_dir / "inner_aug25_extra.parquet"
    w_p = cache_dir / "inner_aug25_w.npy"
    s90_p = cache_dir / "inner_aug25_s90.npy"
    s97_p = cache_dir / "inner_aug25_s97.npy"

    marker = cache_dir / "inner_aug25.manifest.json"
    if use_cache and artifact_io.cache_is_valid(marker, cache_identity):
        try:
            cached = {"Q": np.load(q_p, allow_pickle=False).astype(np.float64),
                      "meta": pq.read_table(meta_p).to_pandas(),
                      "extra": pq.read_table(extra_p).to_pandas(),
                      "sample_weight": np.load(w_p, allow_pickle=False).astype(np.float64),
                      "s90": np.load(s90_p, allow_pickle=False).astype(np.float64),
                      "s97": np.load(s97_p, allow_pickle=False).astype(np.float64)}
            _validate_cached_frames(cached["meta"], cached["extra"], marker)
            artifact_io.validate_prediction(cached["Q"], n_rows=len(cached["meta"]), n_taus=len(config.TAU_GRID))
            if any(cached[k].shape != (len(cached["meta"]),) or not np.isfinite(cached[k]).all()
                   for k in ("sample_weight", "s90", "s97")):
                raise ValueError("Invalid inner cache arrays")
            return cached
        except (OSError, ValueError, KeyError, TypeError):
            pass  # Incomplete/corrupt cache is rebuilt from source data, never silently used.

    print("[V5][OOF] Building strictly pre-08-25 inner pseudo-OOT fold (08-01..08-10 -> 08-11..08-15) for roll_aug25...", flush=True)
    taus = np.asarray(config.TAU_GRID, dtype=np.float64)
    t_cut_aug25 = pd.Timestamp("2026-08-25 00:00:00")
    core_all = pq.read_table(cfg.TRAIN_CORE_PARQUET).to_pandas()
    arrival_pay_times = pd.to_datetime(core_all["pay_time"]).copy()
    core_pre25 = core_all.loc[pd.to_datetime(core_all["sign_time"]) < t_cut_aug25].reset_index(drop=True)
    del core_all
    gc.collect()

    stages_pre25 = stage_stats.read_signal_stages(cfg.TRAIN_STAGES_PARQUET, t_cut=t_cut_aug25)
    inner_sp = cv_split.SplitSpec(
        name="inner_aug11",
        t_cut=pd.Timestamp("2026-08-11 00:00:00"),
        val_start=pd.Timestamp("2026-08-11 00:00:00"),
        val_end=pd.Timestamp("2026-08-16 00:00:00"),
    )
    # Build inner train/val strictly from core_pre25 & stages_pre25 (zero rows >= 2026-08-25 ever touch this!)
    (X_itr, y_itr, w_itr, _), (X_ival, y_ival, meta_ival) = features.build_fold_datasets(
        inner_sp, cfg=cfg, train_core_df=core_pre25, train_stages_df=stages_pre25,
        arrival_pay_times=arrival_pay_times,
    )
    # Compute empirical IPCW weights at t_cut=2026-08-25 on inner_val rows (strictly sign_time < 08-25)
    ival_slice = cv_split.get_val_slice(core_pre25, inner_sp.val_start, inner_sp.val_end).reset_index(drop=True)
    assert bool((pd.to_datetime(ival_slice["sign_time"]) < t_cut_aug25).all())
    w_ival = censoring.compute_ipcw_weights(
        ival_slice, t_cut_aug25, y_hours=y_ival, recency_boost=0.0,
        arrival_pay_times=arrival_pay_times.loc[
            (arrival_pay_times >= inner_sp.val_start) & (arrival_pay_times < inner_sp.val_end)],
    ).astype(np.float64)
    del core_pre25, stages_pre25, ival_slice
    gc.collect()

    ival_vol = (
        X_ival["causal_carrier_prev24h_vol"].to_numpy(dtype=np.float32)
        if "causal_carrier_prev24h_vol" in X_ival.columns
        else np.ones(len(X_ival), dtype=np.float32)
    )
    meta_out = pd.DataFrame(
        {
            "pkg_no": meta_ival["pkg_no"].astype(str).to_numpy(),
            "lgs_company_nm": meta_ival["lgs_company_nm"].astype(str).to_numpy(),
            "pay_time": pd.to_datetime(meta_ival["pay_time"]).to_numpy(),
            "issue_time": pd.to_datetime(meta_ival["issue_time"]).to_numpy(),
            "y_total_hours": y_ival.astype(np.float64),
            "causal_carrier_prev24h_vol": ival_vol,
            "fold_idx": np.zeros(len(y_ival), dtype=np.int32),
            "split_name": np.full(len(y_ival), "inner_aug11", dtype=object),
        }
    )
    extra_out = _extract_tail_extra(X_ival)

    # Persist inner scratch matrices and train 3 fast diverse families in isolated workers
    inner_scratch = cache_dir / "_inner_scratch"
    inner_scratch.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(X_itr, preserve_index=False), inner_scratch / "train_X.parquet", compression="snappy")
    np.save(inner_scratch / "train_y.npy", np.asarray(y_itr, dtype=np.float64))
    np.save(inner_scratch / "train_w.npy", np.asarray(w_itr, dtype=np.float64))
    pq.write_table(pa.Table.from_pandas(X_ival, preserve_index=False), inner_scratch / "eval_X.parquet", compression="snappy")
    print(f"    [V5][INNER_AUG25] n_tr={len(X_itr):,}, n_val={len(X_ival):,}, training 3-family inner calibration ensemble...", flush=True)
    del X_itr, y_itr, w_itr, X_ival, meta_ival
    gc.collect()

    inner_fams = ("lgbm", "xgb_q", "linear_quantile")
    inner_w = np.array([0.40, 0.40, 0.20], dtype=np.float64)
    Q_parts: list[np.ndarray] = []
    for k_i, m in enumerate(inner_fams):
        out_f = inner_scratch / f"inner_{m}.npy"
        _launch_worker(m, inner_scratch, out_f, seed=seed + 700 + k_i, skip_gpu=skip_gpu)
        Q_parts.append(np.load(out_f).astype(np.float64))
        out_f.unlink()
    _cleanup_scratch(inner_scratch)
    try:
        inner_scratch.rmdir()
    except OSError:
        pass

    Q_blend = ensemble.blend_quantiles(Q_parts, weights=inner_w, enforce_monotone=True)
    idx_90 = int(np.argmin(np.abs(taus - 0.90)))
    idx_97 = int(np.argmin(np.abs(taus - 0.97)))
    s90 = np.std(np.column_stack([q[:, idx_90] for q in Q_parts]), axis=1).astype(np.float32)
    s97 = np.std(np.column_stack([q[:, idx_97] for q in Q_parts]), axis=1).astype(np.float32)

    artifact_io.atomic_save_npy(q_p, Q_blend.astype(np.float32))
    artifact_io.atomic_write_parquet(meta_p, meta_out)
    artifact_io.atomic_write_parquet(extra_p, extra_out)
    artifact_io.atomic_save_npy(w_p, w_ival.astype(np.float32))
    artifact_io.atomic_save_npy(s90_p, s90)
    artifact_io.atomic_save_npy(s97_p, s97)
    artifact_io.publish_cache(marker, cache_identity, (q_p, meta_p, extra_p, w_p, s90_p, s97_p), meta_out["pkg_no"])
    return {
        "Q": Q_blend,
        "meta": meta_out,
        "extra": extra_out,
        "sample_weight": w_ival,
        "s90": s90.astype(np.float64),
        "s97": s97.astype(np.float64),
    }


def _eval_prob_metrics(Q_mat: np.ndarray, y_vec: np.ndarray, taus: np.ndarray) -> dict[str, Any]:
    pin_d: dict[str, float] = {}
    p_arr = np.empty(len(taus), dtype=np.float64)
    for j, tv in enumerate(taus):
        err = y_vec - Q_mat[:, j].astype(np.float64)
        lv = float(np.mean(np.maximum(tv * err, (tv - 1.0) * err)))
        p_arr[j] = lv
        pin_d[f"{tv:.3f}"] = lv
    i90 = int(np.argmin(np.abs(taus - 0.90)))
    i97 = int(np.argmin(np.abs(taus - 0.97)))
    return {
        "crps_trapz": float(2.0 * np.trapezoid(p_arr, taus)),
        "mean_pinball": float(np.mean(p_arr)),
        "q90_coverage": float(np.mean(y_vec <= Q_mat[:, i90])),
        "q97_coverage": float(np.mean(y_vec <= Q_mat[:, i97])),
        "pinball_per_tau": pin_d,
    }


def _top_gain_list(raw_map: dict[str, float], top_k: int = 20) -> list[dict[str, Any]]:
    tot = sum(max(0.0, float(v)) for v in raw_map.values())
    items = sorted(raw_map.items(), key=lambda kv: float(kv[1]), reverse=True)[:top_k]
    return [
        {
            "feature": str(k),
            "gain": float(v),
            "share_pct": float(100.0 * max(0.0, float(v)) / max(tot, 1e-12)),
        }
        for k, v in items
    ]


def run_v5_oof(
    *,
    models: list[str] | None = None,
    cal_cfg_override: dict[str, Any] | None = None,
    seed: int = config.RANDOM_SEED,
    skip_gpu: bool = False,
    use_cache: bool = True,
    log: bool = True,
    cfg: Any = None,
    t_cut: str = "2026-09-21 00:00:00",
) -> dict[str, Any]:
    """Run versioned V5 OOF with label-availability-safe outer meta-learning."""
    cfg = cfg or config
    cfg.ensure_project_dirs()
    getattr(cfg, "assert_disk_safety", config.assert_disk_safety)()

    selected_models = list(models) if models else list(V5_MODELS)
    splits = cv_split.get_temporal_splits(include_aug=True)
    taus = np.asarray(config.TAU_GRID, dtype=np.float64)

    art_dir = Path(cfg.ARTIFACTS_DIR)
    identity = _run_identity(cfg, selected_models, taus, seed=seed, skip_gpu=skip_gpu,
                             t_cut=t_cut, stage="oof", cal_cfg_override=cal_cfg_override)
    cache_dir = art_dir / "v5_oof_cache" / identity["fingerprint"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    run_manifest_path = art_dir / "oof_run_manifest.json"
    run_info = artifact_io.begin_run(run_manifest_path, identity, cache_dir)
    ledger_path = Path(cfg.LEDGER_PATH)

    family_fold_Q: dict[str, list[np.ndarray]] = {m: [] for m in selected_models}
    fold_truths: list[pd.DataFrame] = []
    fold_metas: list[pd.DataFrame] = []
    fold_vols: list[np.ndarray] = []
    fold_extras: list[pd.DataFrame] = []
    fold_ids_list: list[np.ndarray] = []

    for f_idx, sp in enumerate(splits):
        meta_cache = cache_dir / f"meta_{sp.name}.parquet"
        extra_cache = cache_dir / f"extra_{sp.name}.parquet"
        prefix = f"oof_{sp.name}"
        cached = _load_prediction_cache(cache_dir, prefix, meta_cache, extra_cache,
                                         selected_models, taus, identity["fingerprint"], use_cache)
        missing_m = list(enumerate(selected_models)) if cached is None else []
        if cached is not None:
            print(f"[V5][OOF] Loading cached 6-family V5 fold {sp.name}...", flush=True)
            meta_part, ex_df, cached_Q = cached
            val_vol = meta_part["causal_carrier_prev24h_vol"].to_numpy(dtype=np.float32)
            truth_df = meta_part[["pkg_no", "lgs_company_nm", "y_total_hours"]].copy()
            for m in selected_models:
                family_fold_Q[m].append(cached_Q[m])
        else:
            print(f"[V5][OOF] Building V5 causal 115-feat datasets for {sp.name} (t_cut={sp.t_cut})...", flush=True)
            (X_tr, y_tr, w_tr, meta_tr), (X_val, y_val, meta_val) = features.build_fold_datasets(sp, cfg=cfg)
            del meta_tr
            gc.collect()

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
                    "causal_carrier_prev24h_vol": val_vol,
                    "fold_idx": np.full(len(y_val), f_idx, dtype=np.int32),
                    "split_name": np.full(len(y_val), sp.name, dtype=object),
                }
            )
            ex_df = _extract_tail_extra(X_val)
            artifact_io.validate_row_ids(meta_part["pkg_no"], meta_val["pkg_no"])
            artifact_io.atomic_write_parquet(meta_cache, meta_part)
            artifact_io.atomic_write_parquet(extra_cache, ex_df)

            # Persist fold scratch matrices & release parent RAM before spawning isolated workers
            pq.write_table(pa.Table.from_pandas(X_tr, preserve_index=False), cache_dir / "train_X.parquet", compression="snappy")
            np.save(cache_dir / "train_y.npy", np.asarray(y_tr, dtype=np.float64))
            np.save(cache_dir / "train_w.npy", np.asarray(w_tr, dtype=np.float64))
            pq.write_table(pa.Table.from_pandas(X_val, preserve_index=False), cache_dir / "eval_X.parquet", compression="snappy")
            print(f"    [V5][{sp.name}] n_tr={len(X_tr):,}, n_val={len(X_val):,}, launching isolated workers for {[m for _, m in missing_m]}...", flush=True)
            del X_tr, y_tr, w_tr, X_val, meta_val
            gc.collect()

            for m_idx, m in missing_m:
                out_f = cache_dir / f"oof_{sp.name}_{m}.npy"
                imp_f = (cache_dir / f"lgbm_imp_{sp.name}.json") if (m == "lgbm" and sp.name == "hold_sep12") else None
                _launch_worker(
                    m,
                    cache_dir,
                    out_f,
                    seed=seed + 100 * f_idx + m_idx,
                    skip_gpu=skip_gpu,
                    imp_file=imp_f,
                )
            _cleanup_scratch(cache_dir)
            _publish_prediction_cache(cache_dir, prefix, meta_cache, extra_cache, selected_models,
                                       taus, identity["fingerprint"], meta_part)

            for m in selected_models:
                family_fold_Q[m].append(np.load(cache_dir / f"oof_{sp.name}_{m}.npy"))

        fold_truths.append(truth_df)
        fold_metas.append(meta_part)
        fold_vols.append(val_vol)
        fold_extras.append(ex_df)
        fold_ids_list.append(np.full(len(truth_df), f_idx, dtype=np.int32))

    # Build/load strictly causal pre-08-25 inner pseudo-OOT calibration fold for fold 0 (roll_aug25)
    inner_aug25 = _load_or_build_inner_aug25(
        cache_dir, cfg, seed=seed, skip_gpu=skip_gpu, use_cache=use_cache,
        cache_identity=identity["fingerprint"],
    )

    truth_all = pd.concat(fold_truths, ignore_index=True)
    meta_all = pd.concat(fold_metas, ignore_index=True)
    y_all = truth_all["y_total_hours"].to_numpy(dtype=np.float64)
    carriers_all = truth_all["lgs_company_nm"].astype(str).to_numpy(dtype=object)
    fold_all = np.concatenate(fold_ids_list)

    family_Q_all: dict[str, np.ndarray] = {m: np.vstack(family_fold_Q[m]) for m in selected_models}

    def _should_log(exp_id_str: str, split_str: str) -> bool:
        # Existing experiments are immutable; each invocation appends its own run.
        return bool(log)

    def _evaluate(*args: Any, **kwargs: Any) -> dict[str, Any]:
        kwargs["notes"] = (str(kwargs.get("notes", "")) +
                           f" | run_id={run_info['run_id']} fingerprint={identity['fingerprint']}")
        kwargs["score_path"] = getattr(cfg, "SCORE_SCRIPT_PATH", config.SCORE_SCRIPT_PATH)
        return metrics.evaluate_predictions(*args, **kwargs)

    prob_summary: dict[str, Any] = {"models": list(selected_models), "taus": taus.tolist(), "families": {}}
    for m in selected_models:
        Qm = family_Q_all[m]
        pm = _eval_prob_metrics(Qm, y_all, taus)
        prob_summary["families"][m] = pm
        exp_m = f"{_V5_EXP_PREFIX.get(m, f'v5_{m}')}_oof"
        res_m = _evaluate(
            truth_all,
            pd.DataFrame({"pkg_no": truth_all["pkg_no"], "pred_hours": _quantile_policy_pred(Qm.astype(np.float64), taus)}),
            exp_id=exp_m,
            split_name="pooled_oof",
            notes=f"V5 fresh time-blocked TE + native CatBoost + empirical IPCW single family {m} pooled OOF",
            log=_should_log(exp_m, "pooled_oof"),
            ledger_path=ledger_path,
        )
        print(
            f"    [V5][POOLED][{m:15s}] CRPS={pm['crps_trapz']:.4f} mean_pin={pm['mean_pinball']:.4f} "
            f"q90={pm['q90_coverage']:.4f} q97={pm['q97_coverage']:.4f} A={res_m['A']:.2f}",
            flush=True,
        )

    # Step 1: Strictly Causal 6-Family Per-Carrier, Per-Quantile Adaptive Super Stacking
    print(f"[V5] Running 6-family strictly causal adaptive per-carrier per-quantile Super Stacking ({selected_models})...", flush=True)
    idx_90 = int(np.argmin(np.abs(taus - 0.90)))
    idx_97 = int(np.argmin(np.abs(taus - 0.97)))
    w_prior = _prior_vec(selected_models)

    Q_stack_folds: list[np.ndarray] = []
    ens_std90_folds: list[np.ndarray] = []
    ens_std97_folds: list[np.ndarray] = []

    for f_idx, sp in enumerate(splits):
        Q_list_f = [family_fold_Q[m][f_idx] for m in selected_models]
        c_f = fold_truths[f_idx]["lgs_company_nm"].astype(str).to_numpy(dtype=object)
        q90_mat = np.column_stack([q[:, idx_90].astype(np.float64) for q in Q_list_f])
        q97_mat = np.column_stack([q[:, idx_97].astype(np.float64) for q in Q_list_f])
        ens_std90_folds.append(np.std(q90_mat, axis=1).astype(np.float32))
        ens_std97_folds.append(np.std(q97_mat, axis=1).astype(np.float32))

        if f_idx == 0:
            Q_st = ensemble.blend_quantiles(Q_list_f, weights=w_prior, enforce_monotone=True)
        else:
            Q_prev_list = [np.vstack(family_fold_Q[m][:f_idx]) for m in selected_models]
            y_prev = np.concatenate([ft["y_total_hours"].to_numpy(dtype=np.float64) for ft in fold_truths[:f_idx]])
            c_prev = np.concatenate([ft["lgs_company_nm"].astype(str).to_numpy(dtype=object) for ft in fold_truths[:f_idx]])
            w_rec_parts = [
                np.full(len(fold_truths[k_i]), 0.30 if (f_idx > 1 and k_i == 0) else 1.0, dtype=np.float64)
                for k_i in range(f_idx)
            ]
            w_rec = np.concatenate(w_rec_parts)
            meta_prev = pd.concat(fold_metas[:f_idx], ignore_index=True)
            available = label_available_mask(meta_prev, sp.t_cut)
            if not available.any():
                raise ValueError(f"No label-available stacking history before {sp.t_cut}; extend the history window")
            sw_f = ensemble.fit_carrier_quantile_stack_weights(
                [q[available] for q in Q_prev_list], y_prev[available], c_prev[available],
                tau_grid=taus, sample_weight=w_rec[available],
                l2_shrink=0.25, eb_m0=12000.0, prior_weights=w_prior, seed=seed + f_idx,
            )
            Q_st = ensemble.blend_quantiles_per_carrier(Q_list_f, c_f, sw_f, enforce_monotone=True)

        Q_stack_folds.append(Q_st.astype(np.float32))
        pred_st = _quantile_policy_pred(Q_st, taus)
        res_st = _evaluate(
            fold_truths[f_idx],
            pd.DataFrame({"pkg_no": fold_truths[f_idx]["pkg_no"], "pred_hours": pred_st}),
            exp_id="v5_iter1_6fam_carrier_stack",
            split_name=sp.name,
            notes=f"V5 fresh 6-family adaptive per-carrier per-quantile super stacking ({sp.name})",
            log=_should_log("v5_iter1_6fam_carrier_stack", sp.name),
            ledger_path=ledger_path,
        )
        print(
            f"    [V5][{sp.name}][6fam_stack] ME={res_st['ME']:.2f} pen_on={res_st['pen_ontime']:.2f} "
            f"pen_sev={res_st['pen_severe']:.2f} B={res_st['B']:.2f} A={res_st['A']:.2f}",
            flush=True,
        )

    Q_stack_all = np.vstack(Q_stack_folds)
    ens_std90_all = np.concatenate(ens_std90_folds)
    ens_std97_all = np.concatenate(ens_std97_folds)
    mu_stack_all, sig_stack_all = ensemble.quantiles_to_moments(Q_stack_all.astype(np.float64), taus)

    stack_prob = _eval_prob_metrics(Q_stack_all, y_all, taus)
    prob_summary["v5_6fam_stack"] = stack_prob
    prob_summary["v4_6fam_stack"] = stack_prob  # backwards-compatible key
    prob_summary["run_id"] = run_info["run_id"]
    prob_summary["fingerprint"] = identity["fingerprint"]
    artifact_io.atomic_write_json(art_dir / "v5_prob_summary.json", prob_summary)
    print(
        f"[V5][POOLED][PROB] 6-fam stack CRPS={stack_prob['crps_trapz']:.4f} "
        f"mean_pin={stack_prob['mean_pinball']:.4f} q90={stack_prob['q90_coverage']:.4f} q97={stack_prob['q97_coverage']:.4f}",
        flush=True,
    )

    res_st_all = _evaluate(
        truth_all,
        pd.DataFrame({"pkg_no": truth_all["pkg_no"], "pred_hours": _quantile_policy_pred(Q_stack_all.astype(np.float64), taus)}),
        exp_id="v5_iter1_6fam_carrier_stack_oof",
        split_name="pooled_oof",
        notes="V5 fresh 6-family adaptive per-carrier per-quantile super stacking pooled OOF",
        log=_should_log("v5_iter1_6fam_carrier_stack_oof", "pooled_oof"),
        ledger_path=ledger_path,
    )
    print(
        f"[V5][POOLED][6fam_stack] ME={res_st_all['ME']:.2f} pen_on={res_st_all['pen_ontime']:.2f} "
        f"pen_sev={res_st_all['pen_severe']:.2f} B={res_st_all['B']:.2f} A={res_st_all['A']:.2f}",
        flush=True,
    )

    # Fit test-inference 6-family stacking weights strictly on recent Sep folds (fold_idx >= 1, emphasizing hold_sep12)
    sep_mask = fold_all >= 1
    w_sep_rec = np.where(fold_all[sep_mask] == 1, 0.65, 1.0).astype(np.float64)
    full_stack_weights = ensemble.fit_carrier_quantile_stack_weights(
        [family_Q_all[m][sep_mask] for m in selected_models],
        y_all[sep_mask],
        carriers_all[sep_mask],
        tau_grid=taus,
        sample_weight=w_sep_rec,
        l2_shrink=0.25,
        eb_m0=12000.0,
        prior_weights=w_prior,
        seed=seed,
    )
    model_names_u = np.asarray(selected_models, dtype=str)
    for w_name in ("v5_stack_weights.npz",):
        artifact_io.atomic_save_npz(
            art_dir / w_name,
            model_names=model_names_u,
            taus=taus,
            W_global=full_stack_weights["global"],
            **{f"W_carrier_{k}": v for k, v in full_stack_weights["per_carrier"].items()},
        )

    artifact_io.atomic_save_npz(
        art_dir / "m3_oof_quantiles.npz",
        Q_blend=Q_stack_all.astype(np.float32),
        Q_raw=Q_stack_all.astype(np.float32),
        mu_blend=mu_stack_all.astype(np.float32),
        mu_raw=mu_stack_all.astype(np.float32),
        sigma_blend=sig_stack_all.astype(np.float32),
        taus=taus,
        tau_grid=taus,
        blend_weights=full_stack_weights["global"],
        model_names=model_names_u,
        ens_std_q90=ens_std90_all.astype(np.float32),
        ens_std_q97=ens_std97_all.astype(np.float32),
    )
    artifact_io.atomic_write_parquet(art_dir / "m3_oof_meta.parquet", meta_all)
    extra_all = pd.concat(fold_extras, ignore_index=True)
    artifact_io.atomic_write_parquet(cache_dir / "extra_oof_all.parquet", extra_all)

    # Step 2: V5 Stage-2 Business-Feature Tail Classifier + Closed-Loop Inverse-Share Lagrangian
    # (Including strictly pre-08-25 inner pseudo-OOT calibration for roll_aug25!)
    print("[V5] Running Stage-2 Business-Feature Tail Classifier + Closed-Loop Inverse-Share Lagrangian...", flush=True)
    cal_cfg = _calibration_config("oof", cal_cfg_override)

    T_cal_folds: list[np.ndarray] = []
    split_res_map: dict[str, dict[str, Any]] = {}
    p_severe_imp_hold: dict[str, float] = {}

    for f_idx, sp in enumerate(splits):
        Q_f = Q_stack_folds[f_idx].astype(np.float64)
        mu_f, _ = ensemble.quantiles_to_moments(Q_f, taus)
        meta_f = fold_metas[f_idx]
        c_f = meta_f["lgs_company_nm"].astype(str).to_numpy(dtype=object)
        v_f = fold_vols[f_idx]
        ex_f = fold_extras[f_idx]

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

        available = label_available_mask(meta_prev, sp.t_cut)
        if not available.any():
            raise ValueError(f"No label-available calibration history before {sp.t_cut}; extend the inner/history window")
        Q_prev, mu_prev, y_prev = Q_prev[available], mu_prev[available], y_prev[available]
        c_prev, v_prev = c_prev[available], v_prev[available]
        s90_prev, s97_prev, f_prev = s90_prev[available], s97_prev[available], f_prev[available]
        meta_prev = meta_prev.loc[available].reset_index(drop=True)
        ex_prev = ex_prev.loc[available].reset_index(drop=True)
        if sw_prev is not None:
            sw_prev = sw_prev[available]

        tc_res = tail_classifier.fit_predict_severe_tail_prob(
            Q_prev, y_prev, c_prev, Q_f, c_f, taus,
            vol_fit=v_prev, vol_target=v_f,
            ens_std_q90_fit=s90_prev, ens_std_q97_fit=s97_prev,
            ens_std_q90_target=ens_std90_folds[f_idx], ens_std_q97_target=ens_std97_folds[f_idx],
            extra_fit=ex_prev, extra_target=ex_f,
            fold_fit=f_prev, sample_weight_fit=sw_prev, seed=seed + f_idx,
        )
        if sp.name == "hold_sep12" and "feature_importance_gain" in tc_res:
            p_severe_imp_hold = tc_res["feature_importance_gain"]

        oof_payload: dict[str, Any] = {"Q": Q_prev, "tau_grid": taus, "mu_hat": mu_prev}
        if sw_prev is not None:
            oof_payload["sample_weight"] = sw_prev
        T_f = calibrate.calibrate_and_optimize(
            oof_payload,
            meta_prev, y_prev,
            {
                "Q": Q_f, "tau_grid": taus, "mu_hat": mu_f,
                "p_severe": tc_res["p_severe_target"],
                "T0_severe": tc_res["T0_target"],
            },
            meta_f, config=cal_cfg,
        )

        T_cal_folds.append(T_f)
        res_f = _evaluate(
            fold_truths[f_idx],
            pd.DataFrame({"pkg_no": fold_truths[f_idx]["pkg_no"], "pred_hours": T_f}),
            exp_id="v5_iter3_v5_grandmaster_lagrangian",
            split_name=sp.name,
            notes=f"V5 Final: inner-OOT fold-0 + exact inverse-share + 3d slowdown + overcomp relaxation ({sp.name})",
            log=_should_log("v5_iter3_v5_grandmaster_lagrangian", sp.name),
            ledger_path=ledger_path,
        )
        split_res_map[sp.name] = res_f
        pc_f = res_f["per_carrier_df"]
        n_on_f = int((pc_f["r_g"] >= config.ONTIME_TARGET).sum())
        n_sev_f = int((pc_f["s_g"] <= config.SEVERE_TARGET).sum())
        print(
            f"    [V5][{sp.name}][FINAL_V5] ME={res_f['ME']:.2f} pen_on={res_f['pen_ontime']:.2f} "
            f"pen_sev={res_f['pen_severe']:.2f} B={res_f['B']:.2f} A={res_f['A']:.2f} "
            f"(on_ok={n_on_f}/8, sev_ok={n_sev_f}/8)",
            flush=True,
        )

    # Save feature importance artifact (q50 vs q90 vs q97 vs p_severe)
    imp_payload: dict[str, Any] = {}
    lgbm_imp_p = cache_dir / "lgbm_imp_hold_sep12.json"
    if lgbm_imp_p.exists():
        raw_lgb_imp = json.loads(lgbm_imp_p.read_text(encoding="utf-8"))
        for qk, gmap in raw_lgb_imp.items():
            imp_payload[f"lgbm_{qk}_top20"] = _top_gain_list(gmap, top_k=20)
    if p_severe_imp_hold:
        imp_payload["tail_clf_p_severe_top20"] = _top_gain_list(p_severe_imp_hold, top_k=20)
    if imp_payload:
        artifact_io.atomic_write_json(art_dir / "v5_feature_importance.json", imp_payload)

    T_cal_all = np.concatenate(T_cal_folds)
    oof_pred_df = pd.DataFrame({"pkg_no": truth_all["pkg_no"], "pred_hours": T_cal_all})
    res_final = _evaluate(
        truth_all,
        oof_pred_df,
        exp_id="v5_iter3_v5_grandmaster_lagrangian_oof",
        split_name="pooled_oof",
        notes="V5 Final: inner-OOT fold-0 + exact inverse-share + 3d slowdown + overcomp relaxation (pooled_oof)",
        log=_should_log("v5_iter3_v5_grandmaster_lagrangian_oof", "pooled_oof"),
        ledger_path=ledger_path,
    )
    pc_all = res_final["per_carrier_df"]
    n_on_all = int((pc_all["r_g"] >= config.ONTIME_TARGET).sum())
    n_sev_all = int((pc_all["s_g"] <= config.SEVERE_TARGET).sum())
    print(
        f"[V5][POOLED][FINAL_V5] ME={res_final['ME']:.2f} pen_on={res_final['pen_ontime']:.2f} "
        f"pen_sev={res_final['pen_severe']:.2f} B={res_final['B']:.2f} A={res_final['A']:.2f} "
        f"(on_ok={n_on_all}/8, sev_ok={n_sev_all}/8)",
        flush=True,
    )

    final_oof_df = pd.DataFrame(
        {
            "pkg_no": truth_all["pkg_no"].astype(str),
            "lgs_company_nm": truth_all["lgs_company_nm"].astype(str),
            "y_total_hours": y_all,
            "pred_hours": T_cal_all,
        }
    )
    artifact_io.atomic_write_csv(art_dir / "final_calibrated_oof.csv", final_oof_df)

    pooled_bounds = bounds_analysis._oracle_shifted_bound(
        Q_stack_all.astype(np.float64), taus, y_all, carriers_all
    )
    splits_audit: dict[str, Any] = {}
    for f_idx, sp in enumerate(splits):
        y_f = fold_truths[f_idx]["y_total_hours"].to_numpy(dtype=np.float64)
        c_f = fold_truths[f_idx]["lgs_company_nm"].astype(str).to_numpy(dtype=object)
        b_f = bounds_analysis._oracle_shifted_bound(
            Q_stack_folds[f_idx].astype(np.float64), taus, y_f, c_f
        )
        rf = split_res_map[sp.name]
        splits_audit[sp.name] = {
            **b_f,
            "achieved_A": float(rf["A"]),
            "achieved_ME": float(rf["ME"]),
            "achieved_pen_on": float(rf["pen_ontime"]),
            "achieved_pen_sev": float(rf["pen_severe"]),
            "gap_to_oracle_shifted_T_min": float(rf["A"] - b_f["oracle_shifted_T_min_A"]),
            "per_carrier": rf["per_carrier_df"].to_dict(orient="records"),
        }

    per_carrier_diag = res_final["per_carrier_df"]
    ledger_df_now = pd.read_csv(ledger_path) if ledger_path.exists() else pd.DataFrame()
    conv_audit = bounds_analysis.audit_convergence(ledger_df_now)

    iter_pooled: dict[str, Any] = {}
    if len(ledger_df_now) > 0:
        pool_rows = ledger_df_now.loc[ledger_df_now["split_name"].astype(str) == "pooled_oof"]
        for _, r in pool_rows.iterrows():
            eid = str(r["exp_id"])
            base_id = eid[:-4] if eid.endswith("_oof") else eid
            iter_pooled[base_id] = {k: float(r[k]) for k in ("ME", "pen_ontime", "pen_severe", "B", "A")}

    audit_payload = {
        "reference_scope": "posthoc_uniform_shift_reference_not_global_optimum",
        "is_global_lower_bound": False,
        "optimality_proven": False,
        "empirical_lower_bound": float(pooled_bounds["me_lower_bound"]),
        "a_lower_bound": float(pooled_bounds["me_lower_bound"]),
        "me_lower_bound": float(pooled_bounds["me_lower_bound"]),
        "pooled_oof_bounds": pooled_bounds,
        "pooled_oof_achieved": {
            "ME": float(res_final["ME"]),
            "pen_ontime": float(res_final["pen_ontime"]),
            "pen_severe": float(res_final["pen_severe"]),
            "B": float(res_final["B"]),
            "A": float(res_final["A"]),
            "mean_y": float(res_final["mean_y"]),
            "mean_T": float(res_final["mean_T"]),
        },
        "gap_decomposition_pooled": {
            "total_A": float(res_final["A"]),
            "regime1_mean_floor_ME_lb": float(pooled_bounds["me_lower_bound"]),
            "oracle_shifted_T_min_A": float(pooled_bounds["oracle_shifted_T_min_A"]),
            "newsvendor_safety_and_causal_drift_gap": float(res_final["A"] - pooled_bounds["oracle_shifted_T_min_A"]),
        },
        "splits": splits_audit,
        "iterations_pooled_oof": iter_pooled,
        "per_carrier_final_oof": per_carrier_diag.to_dict(orient="records"),
        "convergence_audit": conv_audit,
        "v5_cal_cfg": cal_cfg,
    }
    audit_payload["run_id"] = run_info["run_id"]
    audit_payload["fingerprint"] = identity["fingerprint"]
    audit_payload["calibration_protocol"] = "outer_folds_label_available; final_test_competition_full_train"
    artifact_io.atomic_write_json(art_dir / "bounds_audit.json", audit_payload)
    published = [art_dir / n for n in ("v5_stack_weights.npz", "m3_oof_quantiles.npz", "m3_oof_meta.parquet",
                                      "v5_prob_summary.json", "final_calibrated_oof.csv", "bounds_audit.json")]
    published.append(cache_dir / "extra_oof_all.parquet")
    if imp_payload:
        published.append(art_dir / "v5_feature_importance.json")
    artifact_io.complete_run(run_manifest_path, run_info, published, Path(cfg.ROOT_DIR))
    print("[V5][OOF] Saved final_calibrated_oof.csv, v5_feature_importance.json, and bounds_audit.json!", flush=True)
    return audit_payload


def run_v5_test_predict(
    *,
    t_cut: str = "2026-09-21 00:00:00",
    output_path: Path | None = None,
    models: list[str] | None = None,
    cal_cfg_override: dict[str, Any] | None = None,
    seed: int = config.RANDOM_SEED,
    skip_gpu: bool = False,
    use_cache: bool = True,
    cfg: Any = None,
) -> dict[str, Any]:
    """
    Train V5 6-family full-train stack (5.27M uncensored, stage_stats & recency strictly anchored at 2026-09-21 00:00:00),
    apply 6-family per-carrier stacking, fit Stage-2 tail classifier & closed-loop Lagrangian strictly on fold_idx >= 1,
    validate, and write outputs/submission.csv.
    """
    cfg = cfg or config
    cfg.ensure_project_dirs()
    selected_models = list(models) if models else list(V5_MODELS)
    taus = np.asarray(config.TAU_GRID, dtype=np.float64)
    art_dir = Path(cfg.ARTIFACTS_DIR)
    getattr(cfg, "assert_disk_safety", config.assert_disk_safety)()
    identity = _run_identity(cfg, selected_models, taus, seed=seed, skip_gpu=skip_gpu,
                             t_cut=t_cut, stage="test", cal_cfg_override=cal_cfg_override)
    oof_manifest = artifact_io.verify_run_manifest(
        art_dir / "oof_run_manifest.json", Path(cfg.ROOT_DIR),
        source_hashes=identity["source_hashes"], input_hashes=identity["input_hashes"],
        models=selected_models, taus=taus, seed=seed,
    )
    if oof_manifest.get("skip_gpu") != bool(skip_gpu):
        raise ValueError("OOF provenance backend mismatch; rerun OOF with matching --skip-gpu")
    if oof_manifest.get("runtime") != identity["runtime"]:
        raise ValueError("OOF provenance runtime/dependency mismatch; rerun OOF in this environment")
    identity["oof_fingerprint"] = oof_manifest["fingerprint"]
    identity["calibration_protocol"] = "competition_full_train"
    identity["fingerprint"] = artifact_io.fingerprint({k: v for k, v in identity.items() if k != "fingerprint"})
    oof_cache_dir = Path(oof_manifest["cache_dir"])
    test_cache_dir = art_dir / "v5_test_cache" / identity["fingerprint"]
    test_cache_dir.mkdir(parents=True, exist_ok=True)
    run_manifest_path = art_dir / "test_run_manifest.json"
    run_info = artifact_io.begin_run(run_manifest_path, identity, test_cache_dir)
    out_path = Path(output_path or cfg.SUBMISSION_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    meta_test_p = test_cache_dir / "meta_test.parquet"
    extra_test_p = test_cache_dir / "extra_test.parquet"
    tr_x_p = test_cache_dir / "train_X.parquet"
    tr_y_p = test_cache_dir / "train_y.npy"
    tr_w_p = test_cache_dir / "train_w.npy"
    ev_x_p = test_cache_dir / "eval_X.parquet"

    cached = _load_prediction_cache(test_cache_dir, "test", meta_test_p, extra_test_p,
                                     selected_models, taus, identity["fingerprint"], use_cache)
    missing_models = list(enumerate(selected_models)) if cached is None else []
    if cached is None:
        print(
            f"[V5][TEST] Building FULL-DATA (5.27M uncensored) + test 115-feat causal features "
            f"(recency_ref & stage_t_cut locked at {t_cut})...",
            flush=True,
        )
        (X_tr, y_tr, w_tr, meta_tr), (X_test, meta_test) = features.build_test_features(
            cfg=cfg, use_full_train=True, recency_ref_time=t_cut
        )
        del meta_tr
        gc.collect()
        print(f"    [V5][TEST] n_train={len(X_tr):,}, n_test={len(X_test):,}, n_feats={X_tr.shape[1]}", flush=True)

        test_vol = (
            X_test["causal_carrier_prev24h_vol"].to_numpy(dtype=np.float32)
            if "causal_carrier_prev24h_vol" in X_test.columns
            else np.ones(len(X_test), dtype=np.float32)
        )
        meta_test = meta_test.copy()
        meta_test["causal_carrier_prev24h_vol"] = test_vol
        extra_test = _extract_tail_extra(X_test)
        expected_test_ids = pq.read_table(cfg.TEST_PARQUET, columns=["pkg_no"])["pkg_no"].to_pylist()
        artifact_io.validate_row_ids(meta_test["pkg_no"], expected_test_ids)
        artifact_io.atomic_write_parquet(meta_test_p, meta_test)
        artifact_io.atomic_write_parquet(extra_test_p, extra_test)
        print(f"    [V5][TEST] Persisting scratch matrices to {test_cache_dir} for isolated workers...", flush=True)
        artifact_io.atomic_write_parquet(tr_x_p, X_tr, compression="snappy")
        artifact_io.atomic_save_npy(tr_y_p, np.asarray(y_tr, dtype=np.float64))
        artifact_io.atomic_save_npy(tr_w_p, np.asarray(w_tr, dtype=np.float64))
        artifact_io.atomic_write_parquet(ev_x_p, X_test, compression="snappy")
        del X_tr, y_tr, w_tr, X_test, meta_test, extra_test
        gc.collect()

    if missing_models:
        for m_idx, m in missing_models:
            print(f"    [V5][TEST] Launching isolated zero-OOM worker for {m}...", flush=True)
            imp_f = (test_cache_dir / "lgbm_imp_test.json") if m == "lgbm" else None
            _launch_worker(
                m,
                test_cache_dir,
                test_cache_dir / f"test_{m}.npy",
                seed=seed + 500 + m_idx,
                skip_gpu=skip_gpu,
                imp_file=imp_f,
            )

    _cleanup_scratch(test_cache_dir)

    # The warm-cache preflight already checked the six arrays. Drop its references
    # before loading the test matrices below (important on 16 GiB hosts).
    if cached is not None:
        del cached
        gc.collect()
    meta_test = pq.read_table(meta_test_p).to_pandas()
    extra_test = pq.read_table(extra_test_p).to_pandas()
    expected_test_ids = pq.read_table(cfg.TEST_PARQUET, columns=["pkg_no"])["pkg_no"].to_pylist()
    artifact_io.validate_row_ids(meta_test["pkg_no"], expected_test_ids)
    if missing_models:
        _publish_prediction_cache(test_cache_dir, "test", meta_test_p, extra_test_p, selected_models,
                                   taus, identity["fingerprint"], meta_test)
    test_vol = meta_test["causal_carrier_prev24h_vol"].to_numpy(dtype=np.float32)

    Q_test_list: list[np.ndarray] = []
    for m in selected_models:
        m_path = test_cache_dir / f"test_{m}.npy"
        print(f"    [V5][TEST] Loading v5_test/{m}...", flush=True)
        Q_test_list.append(artifact_io.validate_prediction(
            np.load(m_path, allow_pickle=False), n_rows=len(meta_test), n_taus=len(taus)))

    # V5 Model Health Gate: verify no family collapsed on test vs hold_sep12 OOF
    for m, Q_m in zip(selected_models, Q_test_list):
        oof_h12_path = oof_cache_dir / f"oof_hold_sep12_{m}.npy"
        if oof_h12_path.exists():
            Q_h12 = np.load(oof_h12_path)
            idx90 = int(np.argmin(np.abs(taus - 0.90)))
            dq90 = float(np.mean(Q_m[:, idx90]) - np.mean(Q_h12[:, idx90]))
            print(
                f"    [V5][HEALTH] {m:16s}: OOF_h12 q90={np.mean(Q_h12[:, idx90]):6.2f}h | "
                f"TEST q90={np.mean(Q_m[:, idx90]):6.2f}h | delta={dq90:+6.2f}h",
                flush=True,
            )
            if abs(dq90) > 25.0:
                raise RuntimeError(f"V5 Model Health Gate failed: {m} test q90 drifted {dq90:+.2f}h vs hold_sep12 OOF!")

    gc.collect()

    idx_90 = int(np.argmin(np.abs(taus - 0.90)))
    idx_97 = int(np.argmin(np.abs(taus - 0.97)))
    test_std90 = np.std(np.column_stack([q[:, idx_90].astype(np.float64) for q in Q_test_list]), axis=1)
    test_std97 = np.std(np.column_stack([q[:, idx_97].astype(np.float64) for q in Q_test_list]), axis=1)

    sw_path = art_dir / "v5_stack_weights.npz"
    c_test = meta_test["lgs_company_nm"].astype(str).to_numpy(dtype=object)
    stack_weights = artifact_io.load_stack_weights(sw_path, selected_models, taus)
    Q_test_stack = ensemble.blend_quantiles_per_carrier(
        Q_test_list, c_test, stack_weights, enforce_monotone=True
    )

    mu_test, _ = ensemble.quantiles_to_moments(Q_test_stack, taus)
    del Q_test_list
    gc.collect()

    # Load OOF stacked CDF & meta and STRICTLY EXCLUDE cold-start fold_idx == 0 (roll_aug25)
    oof_meta_all = pq.read_table(art_dir / "m3_oof_meta.parquet").to_pandas()
    with np.load(art_dir / "m3_oof_quantiles.npz", allow_pickle=False) as z:
        if z["model_names"].astype(str).tolist() != selected_models or not np.array_equal(z["taus"], taus):
            raise ValueError("OOF model/quantile metadata mismatch")
        Q_oof_all = np.asarray(z["Q_blend"], dtype=np.float64)
        mu_oof_all = np.asarray(z["mu_blend"], dtype=np.float64)
        s90_oof_all = np.asarray(z["ens_std_q90"], dtype=np.float64) if "ens_std_q90" in z else None
        s97_oof_all = np.asarray(z["ens_std_q97"], dtype=np.float64) if "ens_std_q97" in z else None
    artifact_io.validate_row_ids(oof_meta_all["pkg_no"])
    artifact_io.validate_prediction(Q_oof_all, n_rows=len(oof_meta_all), n_taus=len(taus))

    f_all = pd.to_numeric(oof_meta_all["fold_idx"], errors="coerce").fillna(-1).to_numpy(dtype=np.int32)
    sep_mask = f_all >= 1
    assert int(np.sum(sep_mask)) > 0, "Expected non-empty fold_idx >= 1 OOF calibration slice"

    oof_meta = oof_meta_all.loc[sep_mask].reset_index(drop=True)
    Q_oof = Q_oof_all[sep_mask]
    mu_oof = mu_oof_all[sep_mask]
    s90_oof = s90_oof_all[sep_mask] if s90_oof_all is not None else None
    s97_oof = s97_oof_all[sep_mask] if s97_oof_all is not None else None
    y_oof = oof_meta["y_total_hours"].to_numpy(dtype=np.float64)
    c_oof = oof_meta["lgs_company_nm"].astype(str).to_numpy(dtype=object)
    v_oof = oof_meta["causal_carrier_prev24h_vol"].to_numpy(dtype=np.float64) if "causal_carrier_prev24h_vol" in oof_meta.columns else None
    f_oof = oof_meta["fold_idx"].to_numpy(dtype=np.int32)

    ex_oof_path = oof_cache_dir / "extra_oof_all.parquet"
    extra_oof = pq.read_table(ex_oof_path).to_pandas().loc[sep_mask].reset_index(drop=True) if ex_oof_path.exists() else None

    print(
        f"[V5][TEST] Fitting Stage-2 Tail Classifier P(Y > T0 + 24 | X) strictly on fold_idx >= 1 "
        f"(roll_sep03 + hold_sep12, n={len(y_oof):,}, fold 0 excluded)...",
        flush=True,
    )
    tc_test = tail_classifier.fit_predict_severe_tail_prob(
        Q_oof, y_oof, c_oof, Q_test_stack, c_test, taus,
        vol_fit=v_oof, vol_target=test_vol.astype(np.float64),
        ens_std_q90_fit=s90_oof, ens_std_q97_fit=s97_oof,
        ens_std_q90_target=test_std90, ens_std_q97_target=test_std97,
        extra_fit=extra_oof, extra_target=extra_test,
        fold_fit=f_oof, seed=seed + 999,
    )

    cal_cfg = _calibration_config("test", cal_cfg_override)

    print("[V5][TEST] Running Closed-Loop Equal-Weight Carrier Lagrangian + Guardrail on 911,415 test packages...", flush=True)
    T_test = calibrate.calibrate_and_optimize(
        {"Q": Q_oof, "tau_grid": taus, "mu_hat": mu_oof},
        oof_meta, y_oof,
        {
            "Q": Q_test_stack, "tau_grid": taus, "mu_hat": mu_test,
            "p_severe": tc_test["p_severe_target"],
            "T0_severe": tc_test["T0_target"],
        },
        meta_test, config=cal_cfg,
    )

    sub_df = pd.DataFrame(
        {
            "pkg_no": meta_test["pkg_no"].astype(str).to_numpy(),
            "pred_hours": T_test.astype(np.float64),
        }
    )
    metrics.validate_submission_df(sub_df, expected_pkg_nos=meta_test["pkg_no"].astype(str).to_numpy())
    artifact_io.atomic_write_csv(out_path, sub_df)
    print(f"[V5][TEST] Wrote validated submission to {out_path} ({len(sub_df):,} rows)!", flush=True)

    # Diagnostics with true unseen channel names (CH_0051, CH_0032) & LSP_0001 warehouse switch audit
    from src import predict_test as pt_mod
    with zipfile.ZipFile(cfg.ZIP_PATH, "r") as zf:
        test_member = [n for n in zf.namelist() if n.endswith("test_202609.csv")][0]
        with zf.open(test_member) as fh:
            test_raw = pd.read_csv(
                fh, usecols=["pkg_no", "lgs_company_nm", "shpp_chnl", "stk_cate_tp_nm", "mode_category"], dtype=str
            )

    lsp1_raw = test_raw.merge(sub_df, on="pkg_no", how="inner")
    lsp1_sub = lsp1_raw.loc[lsp1_raw["lgs_company_nm"] == "LSP_0001"]
    lsp1_wh_audit: dict[str, dict[str, float]] = {}
    for (wh, mc), g in lsp1_sub.groupby(["stk_cate_tp_nm", "mode_category"]):
        if len(g) >= 100:
            arr = g["pred_hours"].to_numpy(dtype=np.float64)
            lsp1_wh_audit[f"{wh}+{mc}"] = {
                "n": int(len(arr)),
                "mean": float(np.mean(arr)),
                "q50": float(np.quantile(arr, 0.50)),
                "q90": float(np.quantile(arr, 0.90)),
            }

    diag = pt_mod._compute_test_diagnostics(
        test_raw[["pkg_no", "lgs_company_nm", "shpp_chnl"]],
        sub_df,
        t_cut=t_cut,
        cal_info={
            "v5_models": selected_models,
            "v5_cal_cfg": cal_cfg,
            "full_train_uncensored": True,
            "recency_ref_time": t_cut,
            "stage_t_cut": t_cut,
            "oof_calibration_folds": "fold_idx>=1 (roll_sep03+hold_sep12)",
            "mean_p_severe": float(tc_test.get("mean_p_severe", np.mean(tc_test["p_severe_target"]))),
            "lsp0001_wh_mode_audit": lsp1_wh_audit,
        },
    )
    diag["run_id"] = run_info["run_id"]
    diag["fingerprint"] = identity["fingerprint"]
    diag["oof_fingerprint"] = oof_manifest["fingerprint"]
    diag["calibration_protocol"] = "competition_full_train"
    artifact_io.atomic_write_json(art_dir / "test_prediction_diagnostics.json", diag)
    artifact_io.complete_run(run_manifest_path, run_info,
                             [out_path, art_dir / "test_prediction_diagnostics.json"], Path(cfg.ROOT_DIR))
    print(
        f"[V5][TEST] Diagnostics: mean={diag['global']['mean']:.2f}h, q50={diag['global']['q50']:.2f}h, "
        f"q90={diag['global']['q90']:.2f}h, min={diag['global']['min']:.2f}h, max={diag['global']['max']:.2f}h",
        flush=True,
    )
    for r in diag["per_carrier"]:
        print(
            f"    {r['lgs_company_nm']}: N={r['N_g']:7d} mean={r['mean']:6.2f} q50={r['q50']:6.2f} "
            f"q90={r['q90']:6.2f} max={r['max']:7.2f}",
            flush=True,
        )
    if lsp1_wh_audit:
        print(f"    [V5][LSP_0001 WH+MC AUDIT] {json.dumps(lsp1_wh_audit)}", flush=True)
    return diag


# Backwards-compatible aliases
run_v2_oof = run_v5_oof
run_v2_test_predict = run_v5_test_predict


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="V5 reproducible pipeline: 6-family stack + label-available OOT calibration + full-data competition inference"
    )
    parser.add_argument("--stage", choices=["oof", "test", "all"], default="all")
    parser.add_argument("--t-cut", type=str, default="2026-09-21 00:00:00")
    parser.add_argument("--output", type=str, default=None, help="Optional custom output CSV path for test predictions")
    parser.add_argument("--skip-gpu", action="store_true")
    parser.add_argument("--no-cache", action="store_true")
    parser.add_argument("--seed", type=int, default=config.RANDOM_SEED)
    parser.add_argument("--worker-model", "--worker-test-model", dest="worker_model", type=str, default=None)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--out-file", type=str, default=None)
    parser.add_argument("--imp-file", type=str, default=None)
    args = parser.parse_args(argv)

    if args.worker_model is not None:
        if not args.cache_dir:
            raise ValueError("--cache-dir is required when --worker-model is specified")
        out_f = Path(args.out_file) if args.out_file else (Path(args.cache_dir) / f"test_{args.worker_model}.npy")
        _run_model_worker(
            args.worker_model,
            Path(args.cache_dir),
            out_f,
            seed=args.seed,
            skip_gpu=args.skip_gpu,
            imp_file=Path(args.imp_file) if args.imp_file else None,
        )
        return

    if args.stage in ("oof", "all"):
        run_v5_oof(seed=args.seed, skip_gpu=args.skip_gpu, use_cache=not args.no_cache, log=True, t_cut=args.t_cut)
    if args.stage in ("test", "all"):
        run_v5_test_predict(
            output_path=Path(args.output) if args.output else None,
            t_cut=args.t_cut,
            seed=args.seed,
            skip_gpu=args.skip_gpu,
            use_cache=not args.no_cache,
        )


if __name__ == "__main__":
    main()
