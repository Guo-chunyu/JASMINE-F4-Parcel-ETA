"""Backwards-compatible alias delegating to canonical V5 entry point ``scripts/run_pipeline.py``."""
from __future__ import annotations

from scripts.run_pipeline import (
    V2_MODELS,
    V3_CAL_CFG,
    V3_MODELS,
    V4_MODEL_PARAMS,
    V4_MODELS,
    V5_CAL_CFG,
    V5_MODEL_PARAMS,
    V5_MODELS,
    main,
    run_v2_oof,
    run_v2_test_predict,
    run_v5_oof,
    run_v5_test_predict,
)

__all__ = [
    "V2_MODELS",
    "V3_MODELS",
    "V4_MODELS",
    "V5_MODELS",
    "V3_CAL_CFG",
    "V5_CAL_CFG",
    "V4_MODEL_PARAMS",
    "V5_MODEL_PARAMS",
    "run_v2_oof",
    "run_v2_test_predict",
    "run_v5_oof",
    "run_v5_test_predict",
    "main",
]

if __name__ == "__main__":
    main()
