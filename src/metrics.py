from __future__ import annotations

import importlib.util
import os
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd

from src import config

_SCORE_MODULE_CACHE: dict[Path, ModuleType] = {}

LEDGER_COLUMNS: tuple[str, ...] = (
    "timestamp_utc",
    "exp_id",
    "split_name",
    "n_val",
    "ME",
    "pen_ontime",
    "pen_severe",
    "B",
    "A",
    "mean_y",
    "mean_T",
    "n_carriers_ontime_ok",
    "n_carriers_severe_ok",
    "worst_r_g",
    "worst_s_g",
    "notes",
)


def _load_official_score_module(score_path: Path | None = None) -> ModuleType:
    """Import official tools/score.py safely even with Unicode parent directories on Windows."""
    path = Path(score_path or config.SCORE_SCRIPT_PATH).resolve()
    if path in _SCORE_MODULE_CACHE:
        return _SCORE_MODULE_CACHE[path]
    if not path.exists():
        raise FileNotFoundError(f"Official score.py not found at {path}")

    spec = importlib.util.spec_from_file_location("official_f4_score", str(path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "score"):
        raise AttributeError(f"Module {path} does not define score()")
    _SCORE_MODULE_CACHE[path] = module
    return module


def validate_submission_df(
    pred_df: pd.DataFrame,
    expected_pkg_nos: Iterable[str],
) -> pd.DataFrame:
    """Validate submission format matching tools/score.py rules."""
    required = {"pkg_no", "pred_hours"}
    missing_cols = required - set(pred_df.columns)
    if missing_cols:
        raise ValueError(f"pred_df missing required columns: {sorted(missing_cols)}")

    if pred_df["pkg_no"].isna().any():
        raise ValueError("pred_df['pkg_no'] contains null values")
    pkg_str = pred_df["pkg_no"].astype(str)
    if pkg_str.duplicated().any():
        n_dup = int(pkg_str.duplicated().sum())
        raise ValueError(f"pred_df['pkg_no'] contains {n_dup} duplicate values")

    pred_pkgs = set(pkg_str)
    exp_pkgs = set(pd.Series(list(expected_pkg_nos), dtype=str))
    if pred_pkgs != exp_pkgs:
        missing = len(exp_pkgs - pred_pkgs)
        extra = len(pred_pkgs - exp_pkgs)
        raise ValueError(f"pkg_no set mismatch (missing={missing}, extra={extra})")

    v = pd.to_numeric(pred_df["pred_hours"], errors="coerce")
    vals = v.to_numpy(dtype=np.float64)
    if not bool((np.isfinite(vals) & (vals > 0.0)).all()):
        raise ValueError("pred_hours must be strictly finite and > 0 for all rows")

    out = pred_df[["pkg_no", "pred_hours"]].copy()
    out["pkg_no"] = out["pkg_no"].astype(str)
    out["pred_hours"] = vals
    return out


def compute_per_carrier_diagnostics(
    g: Any,
    y: Any,
    T: Any,
) -> pd.DataFrame:
    """Compute per-carrier ontime rate r_g, severe rate s_g, penalties, and mean diagnostics."""
    d = pd.DataFrame(
        {
            "lgs_company_nm": np.asarray(g),
            "y": np.asarray(y, dtype=np.float64),
            "T": np.asarray(T, dtype=np.float64),
        }
    )
    total_n = len(d)
    d["is_ontime"] = (d["y"] <= d["T"]).astype(np.float64)
    d["is_severe"] = ((d["y"] - d["T"]) > config.SEVERE_OVER_HOURS).astype(np.float64)

    grouped = (
        d.groupby("lgs_company_nm", sort=True, as_index=False)
        .agg(
            N_g=("y", "size"),
            r_g=("is_ontime", "mean"),
            s_g=("is_severe", "mean"),
            mean_y_g=("y", "mean"),
            mean_T_g=("T", "mean"),
        )
    )
    grouped["share_g"] = grouped["N_g"] / float(total_n) if total_n > 0 else 0.0
    grouped["ontime_gap_pp"] = np.maximum(0.0, (config.ONTIME_TARGET - grouped["r_g"]) * 100.0)
    grouped["severe_gap_pp"] = np.maximum(0.0, (grouped["s_g"] - config.SEVERE_TARGET) * 100.0)
    grouped["pen_ontime_g"] = 5.0 * grouped["ontime_gap_pp"]
    grouped["pen_severe_g"] = 5.0 * grouped["severe_gap_pp"]
    grouped["me_g"] = grouped["mean_T_g"] - grouped["mean_y_g"]

    cols = [
        "lgs_company_nm",
        "N_g",
        "share_g",
        "r_g",
        "s_g",
        "ontime_gap_pp",
        "severe_gap_pp",
        "pen_ontime_g",
        "pen_severe_g",
        "mean_y_g",
        "mean_T_g",
        "me_g",
    ]
    return grouped[cols]


def evaluate_predictions(
    truth_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    exp_id: str = "exp",
    notes: str = "",
    log: bool = False,
    split_name: str = "",
    ledger_path: Path | None = None,
    score_path: Path | None = None,
) -> dict[str, Any]:
    """Validate pred_df, delegate exact scoring to tools/score.py, and compute carrier diagnostics."""
    req_truth = {"pkg_no", "lgs_company_nm", "y_total_hours"}
    missing_truth = req_truth - set(truth_df.columns)
    if missing_truth:
        raise ValueError(f"truth_df missing required columns: {sorted(missing_truth)}")
    if truth_df["pkg_no"].astype(str).duplicated().any():
        raise ValueError("truth_df contains duplicate pkg_no")

    clean_pred = validate_submission_df(pred_df, truth_df["pkg_no"])
    truth_sub = truth_df[["pkg_no", "lgs_company_nm", "y_total_hours"]].copy()
    truth_sub["pkg_no"] = truth_sub["pkg_no"].astype(str)

    merged = truth_sub.merge(clean_pred, on="pkg_no", how="inner")
    if len(merged) != len(truth_df):
        raise ValueError(f"Merged length {len(merged)} != truth_df length {len(truth_df)}")

    score_mod = _load_official_score_module(score_path=score_path)
    raw_scores = score_mod.score(
        merged["lgs_company_nm"],
        merged["y_total_hours"],
        merged["pred_hours"],
    )
    per_carrier_df = compute_per_carrier_diagnostics(
        merged["lgs_company_nm"],
        merged["y_total_hours"],
        merged["pred_hours"],
    )

    result: dict[str, Any] = {
        "ME": float(raw_scores["ME"]),
        "pen_ontime": float(raw_scores["pen_ontime"]),
        "pen_severe": float(raw_scores["pen_severe"]),
        "B": float(raw_scores["B"]),
        "A": float(raw_scores["A"]),
        "per_carrier_df": per_carrier_df,
        "exp_id": exp_id,
        "split_name": split_name,
        "n_val": int(len(merged)),
        "mean_y": float(np.mean(merged["y_total_hours"].to_numpy(dtype=np.float64))),
        "mean_T": float(np.mean(merged["pred_hours"].to_numpy(dtype=np.float64))),
        "notes": notes,
    }
    if log:
        log_experiment(result, ledger_path=ledger_path)
    return result


def log_experiment(
    eval_result: dict[str, Any],
    ledger_path: Path | None = None,
) -> Path:
    """Atomically append an evaluation result row to experiments/ledger.csv."""
    target = Path(ledger_path or config.LEDGER_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)

    per_carrier: pd.DataFrame = eval_result["per_carrier_df"]
    n_ontime_ok = int((per_carrier["r_g"] >= config.ONTIME_TARGET).sum())
    n_severe_ok = int((per_carrier["s_g"] <= config.SEVERE_TARGET).sum())
    worst_r_g = float(per_carrier["r_g"].min()) if len(per_carrier) > 0 else float("nan")
    worst_s_g = float(per_carrier["s_g"].max()) if len(per_carrier) > 0 else float("nan")

    row = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "exp_id": str(eval_result.get("exp_id", "exp")),
        "split_name": str(eval_result.get("split_name", "")),
        "n_val": int(eval_result["n_val"]),
        "ME": float(eval_result["ME"]),
        "pen_ontime": float(eval_result["pen_ontime"]),
        "pen_severe": float(eval_result["pen_severe"]),
        "B": float(eval_result["B"]),
        "A": float(eval_result["A"]),
        "mean_y": float(eval_result["mean_y"]),
        "mean_T": float(eval_result["mean_T"]),
        "n_carriers_ontime_ok": n_ontime_ok,
        "n_carriers_severe_ok": n_severe_ok,
        "worst_r_g": worst_r_g,
        "worst_s_g": worst_s_g,
        "notes": str(eval_result.get("notes", "")),
    }
    row_df = pd.DataFrame([row], columns=list(LEDGER_COLUMNS))

    if target.exists() and target.stat().st_size > 0:
        existing = pd.read_csv(target, encoding="utf-8")
        combined = pd.concat([existing, row_df], ignore_index=True)
    else:
        combined = row_df

    tmp_path = target.parent / f".{target.name}.{os.getpid()}.tmp"
    combined.to_csv(tmp_path, index=False, encoding="utf-8")
    os.replace(tmp_path, target)
    return target
