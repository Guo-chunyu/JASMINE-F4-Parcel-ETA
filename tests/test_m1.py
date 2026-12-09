from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config
from src.cv_split import (
    FORBIDDEN_FEATURE_COLS,
    STAGE_TIME_COLS,
    LeakageError,
    SplitSpec,
    assert_no_leakage,
    assert_no_stage_features,
    filter_train_by_cutoff,
    get_primary_split,
    get_temporal_splits,
    get_val_slice,
)
from src.metrics import (
    LEDGER_COLUMNS,
    compute_per_carrier_diagnostics,
    evaluate_predictions,
    log_experiment,
    validate_submission_df,
)


def test_config_w_paths() -> None:
    env_map = config.configure_w_env(create_dirs=True, override=True)
    expected_root = str(config.ROOT_DIR).lower()
    assert config.ROOT_DIR.is_absolute(), expected_root
    for key in (
        "TMP",
        "TEMP",
        "TMPDIR",
        "UV_CACHE_DIR",
        "PIP_CACHE_DIR",
        "MPLCONFIGDIR",
        "TORCH_HOME",
        "TORCHINDUCTOR_CACHE_DIR",
        "HF_HOME",
        "JOBLIB_TEMP_FOLDER",
        "POLARS_TEMP_DIR",
        "CUDA_CACHE_PATH",
        "XDG_CACHE_HOME",
    ):
        val = os.environ[key].lower()
        assert val.startswith(expected_root), f"{key}={val} does not start with {expected_root}"
        assert env_map[key].lower() == val
    assert tempfile.gettempdir().lower().startswith(expected_root)


def test_assert_disk_safety() -> None:
    c_gb, w_gb = config.assert_disk_safety()
    assert c_gb >= config.C_DRIVE_MIN_FREE_GB
    assert w_gb >= 20.0
    with pytest.raises(RuntimeError, match="free space dropped below"):
        config.assert_disk_safety(min_c_free_gb=999_999.0)


def test_cv_split_specs() -> None:
    with pytest.raises(ValueError):
        SplitSpec(
            name="bad_order",
            t_cut=pd.Timestamp("2026-09-10 00:00:00"),
            val_start=pd.Timestamp("2026-09-09 00:00:00"),
            val_end=pd.Timestamp("2026-09-15 00:00:00"),
        )
    with pytest.raises(ValueError):
        SplitSpec(
            name="empty_window",
            t_cut=pd.Timestamp("2026-09-10 00:00:00"),
            val_start=pd.Timestamp("2026-09-10 00:00:00"),
            val_end=pd.Timestamp("2026-09-10 00:00:00"),
        )

    all_splits = get_temporal_splits(include_aug=True)
    assert [s.name for s in all_splits] == ["roll_aug25", "roll_sep03", "hold_sep12"]
    for i in range(len(all_splits) - 1):
        assert all_splits[i].val_end == all_splits[i + 1].val_start
    for s in all_splits:
        assert (s.val_end - s.val_start) == pd.Timedelta(days=9)

    two_splits = get_temporal_splits(include_aug=False)
    assert [s.name for s in two_splits] == ["roll_sep03", "hold_sep12"]

    primary = get_primary_split()
    assert primary.name == "hold_sep12"
    assert primary.is_primary is True
    assert primary.t_cut == pd.Timestamp("2026-09-12 00:00:00")
    assert primary.val_start == pd.Timestamp("2026-09-12 00:00:00")
    assert primary.val_end == pd.Timestamp("2026-09-21 00:00:00")


def test_filter_train_and_val_slice_edge_cases() -> None:
    t_cut = pd.Timestamp("2026-09-12 00:00:00")
    val_start = pd.Timestamp("2026-09-12 00:00:00")
    val_end = pd.Timestamp("2026-09-21 00:00:00")

    df = pd.DataFrame(
        {
            "pkg_no": ["P1", "P2", "P3", "P4", "P5", "P6"],
            "pay_time": pd.to_datetime(
                [
                    "2026-09-05 10:00:00",  # valid train
                    "2026-09-08 10:00:00",  # censored train (sign == t_cut)
                    "2026-09-12 00:00:00",  # val boundary start
                    "2026-09-11 23:00:00",  # issue >= t_cut
                    "2026-09-20 23:30:00",  # val with issue >= val_end
                    "2026-09-21 00:00:00",  # outside val_end
                ]
            ),
            "issue_time": pd.to_datetime(
                [
                    "2026-09-05 12:00:00",
                    "2026-09-08 12:00:00",
                    "2026-09-12 01:00:00",
                    "2026-09-12 00:00:00",  # issue == t_cut
                    "2026-09-21 01:00:00",  # issue >= val_end (must be kept in val!)
                    "2026-09-21 01:00:00",
                ]
            ),
            "sign_time": pd.to_datetime(
                [
                    "2026-09-11 23:59:59",
                    "2026-09-12 00:00:00",
                    "2026-09-18 10:00:00",
                    "2026-09-14 10:00:00",
                    "2026-09-28 10:00:00",
                    "2026-09-29 10:00:00",
                ]
            ),
        }
    )

    tr = filter_train_by_cutoff(df, t_cut)
    assert tr["pkg_no"].tolist() == ["P1"]

    va = get_val_slice(df, val_start, val_end)
    assert va["pkg_no"].tolist() == ["P3", "P5"]

    with pytest.raises(ValueError):
        filter_train_by_cutoff(df.drop(columns=["sign_time"]), t_cut)

    df_null = df.copy()
    df_null.loc[0, "sign_time"] = pd.NaT
    with pytest.raises(ValueError):
        filter_train_by_cutoff(df_null, t_cut)


def test_assert_no_leakage_catches_all_violations() -> None:
    t_cut = pd.Timestamp("2026-09-12 00:00:00")
    valid_train = pd.DataFrame(
        {
            "pkg_no": ["T1", "T2"],
            "lgs_company_nm": ["LSP_0001", "LSP_0002"],
            "pay_time": pd.to_datetime(["2026-09-01 00:00:00", "2026-09-02 00:00:00"]),
            "issue_time": pd.to_datetime(["2026-09-01 01:00:00", "2026-09-02 01:00:00"]),
            "sign_time": pd.to_datetime(["2026-09-05 00:00:00", "2026-09-11 23:59:59"]),
        }
    )
    valid_val = pd.DataFrame(
        {
            "pkg_no": ["V1", "V2"],
            "lgs_company_nm": ["LSP_0001", "LSP_0002"],
            "pay_time": pd.to_datetime(["2026-09-12 00:00:00", "2026-09-20 23:00:00"]),
            "issue_time": pd.to_datetime(["2026-09-12 01:00:00", "2026-09-21 01:00:00"]),
            "sign_time": pd.to_datetime(["2026-09-18 00:00:00", "2026-09-27 00:00:00"]),
        }
    )
    assert_no_leakage(
        valid_train,
        valid_val,
        t_cut=t_cut,
        val_start="2026-09-12 00:00:00",
        val_end="2026-09-21 00:00:00",
        expected_carriers=2,
    )

    bad_sign = valid_train.copy()
    bad_sign.loc[1, "sign_time"] = t_cut
    with pytest.raises(LeakageError):
        assert_no_leakage(bad_sign, valid_val, t_cut=t_cut)

    bad_pay = valid_train.copy()
    bad_pay.loc[1, "pay_time"] = t_cut
    with pytest.raises(LeakageError):
        assert_no_leakage(bad_pay, valid_val, t_cut=t_cut)

    bad_issue = valid_train.copy()
    bad_issue.loc[1, "issue_time"] = t_cut
    with pytest.raises(LeakageError):
        assert_no_leakage(bad_issue, valid_val, t_cut=t_cut)

    overlap_val = valid_val.copy()
    overlap_val.loc[0, "pkg_no"] = "T1"
    with pytest.raises(LeakageError):
        assert_no_leakage(valid_train, overlap_val, t_cut=t_cut)

    censored_val = valid_val.copy()
    censored_val.loc[0, "sign_time"] = pd.Timestamp("2026-09-11 12:00:00")
    with pytest.raises(LeakageError):
        assert_no_leakage(valid_train, censored_val, t_cut=t_cut)

    assert len(STAGE_TIME_COLS) == 43
    assert "sign_time" in FORBIDDEN_FEATURE_COLS
    assert "y_total_hours" in FORBIDDEN_FEATURE_COLS
    assert_no_stage_features(["pkg_goods_cnt", "weight", "lgs_company_nm"])
    for bad_col in ("occupy_time", "sign_time", "y_total_hours", "pkg_no"):
        with pytest.raises(LeakageError):
            assert_no_stage_features(["weight", bad_col])


def test_metrics_exact_cli_parity_with_score_py(tmp_path: Path) -> None:
    if not config.SCORE_SCRIPT_PATH.exists():
        pytest.skip(f"Official score.py not extracted at {config.SCORE_SCRIPT_PATH}")

    # Test exact boundary cases: y == T, y - T == 24.0 (NOT severe), y - T == 24.0001 (severe)
    truth_df = pd.DataFrame(
        {
            "pkg_no": [f"PKG_{i:012X}" for i in range(10)],
            "lgs_company_nm": ["LSP_A"] * 5 + ["LSP_B"] * 5,
            "y_total_hours": [100.0, 120.0, 144.0, 144.0001, 100.0, 80.0, 90.0, 100.0, 110.0, 120.0],
        }
    )
    pred_df = pd.DataFrame(
        {
            "pkg_no": [f"PKG_{i:012X}" for i in range(10)],
            "pred_hours": [100.0, 110.0, 120.0, 120.0, 110.0, 85.0, 95.0, 105.0, 115.0, 125.0],
        }
    )

    truth_csv = tmp_path / "truth.csv"
    pred_csv = tmp_path / "pred.csv"
    truth_df.to_csv(truth_csv, index=False)
    pred_df.to_csv(pred_csv, index=False)

    proc = subprocess.run(
        [sys.executable, str(config.SCORE_SCRIPT_PATH), "--truth", str(truth_csv), "--pred", str(pred_csv)],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_vals: dict[str, float] = {}
    for line in proc.stdout.strip().splitlines():
        k, v = line.strip().split()
        cli_vals[k] = float(v.replace(",", ""))

    res = evaluate_predictions(truth_df, pred_df, exp_id="parity", log=False)
    for k in ("ME", "pen_ontime", "pen_severe", "B", "A"):
        assert abs(res[k] - cli_vals[k]) < 1e-4, f"{k}: {res[k]} vs CLI {cli_vals[k]}"

    pc = res["per_carrier_df"]
    assert abs(float(pc["pen_ontime_g"].sum()) - res["pen_ontime"]) < 1e-12
    assert abs(float(pc["pen_severe_g"].sum()) - res["pen_severe"]) < 1e-12

    # Verify LSP_A: y<=T for idx 0 (100<=100) and idx 4 (100<=110) -> r=0.4; severe strictly >24 only idx 3 -> s=0.2
    lsp_a = pc.loc[pc["lgs_company_nm"] == "LSP_A"].iloc[0]
    assert abs(lsp_a["r_g"] - 0.4) < 1e-12
    assert abs(lsp_a["s_g"] - 0.2) < 1e-12


def test_validate_submission_df_edge_cases() -> None:
    expected = ["P1", "P2", "P3"]
    good = pd.DataFrame({"pkg_no": ["P3", "P1", "P2"], "pred_hours": [10.5, 20.0, 30.0]})
    out = validate_submission_df(good, expected)
    assert out["pred_hours"].dtype == np.float64

    bad_cases = [
        pd.DataFrame({"pkg_no": ["P1", "P1", "P2"], "pred_hours": [1.0, 2.0, 3.0]}),  # dup
        pd.DataFrame({"pkg_no": ["P1", "P2"], "pred_hours": [1.0, 2.0]}),  # missing
        pd.DataFrame({"pkg_no": ["P1", "P2", "P3", "P4"], "pred_hours": [1.0, 2.0, 3.0, 4.0]}),  # extra
        pd.DataFrame({"pkg_no": ["P1", "P2", "P3"], "pred_hours": [0.0, 2.0, 3.0]}),  # zero
        pd.DataFrame({"pkg_no": ["P1", "P2", "P3"], "pred_hours": [-1.0, 2.0, 3.0]}),  # negative
        pd.DataFrame({"pkg_no": ["P1", "P2", "P3"], "pred_hours": [np.nan, 2.0, 3.0]}),  # nan
        pd.DataFrame({"pkg_no": ["P1", "P2", "P3"], "pred_hours": [np.inf, 2.0, 3.0]}),  # inf
        pd.DataFrame({"pkg_no": ["P1", "P2", "P3"], "pred_hours": [-np.inf, 2.0, 3.0]}),  # -inf
        pd.DataFrame({"pkg_no": ["P1", "P2", "P3"], "pred_hours": ["abc", 2.0, 3.0]}),  # non-numeric
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            validate_submission_df(bad, expected)


def test_log_experiment_atomic_append(tmp_path: Path) -> None:
    ledger = tmp_path / "ledger.csv"
    pc = compute_per_carrier_diagnostics(
        ["LSP_0001", "LSP_0002"],
        [100.0, 120.0],
        [105.0, 115.0],
    )
    eval_res = {
        "ME": 0.0,
        "pen_ontime": 200.0,
        "pen_severe": 0.0,
        "B": 200.0,
        "A": 200.0,
        "per_carrier_df": pc,
        "exp_id": "exp_1",
        "split_name": "hold_sep12",
        "n_val": 2,
        "mean_y": 110.0,
        "mean_T": 110.0,
        "notes": "中文基线测试",
    }
    log_experiment(eval_res, ledger_path=ledger)
    eval_res2 = dict(eval_res, exp_id="exp_2", notes="round 2")
    log_experiment(eval_res2, ledger_path=ledger)

    df = pd.read_csv(ledger, encoding="utf-8")
    assert list(df.columns) == list(LEDGER_COLUMNS)
    assert len(df) == 2
    assert df["exp_id"].tolist() == ["exp_1", "exp_2"]
    assert df.loc[0, "notes"] == "中文基线测试"


def test_data_prep_helpers() -> None:
    pytest.importorskip("pyarrow")
    from src.data_prep import (
        MISSING_ID,
        UNK_ID,
        _encode_post_array,
        decode_column,
        encode_categorical_chunk,
    )

    cat_maps = {
        "columns": {
            "lgs_company_nm": {"<UNK>": 0, "<MISSING>": 1, "LSP_0001": 2, "LSP_0002": 3},
            "shpp_chnl": {"<UNK>": 0, "<MISSING>": 1, "CH_0001": 2},
        },
        "reverse_columns": {
            "lgs_company_nm": {"0": "<UNK>", "1": "<MISSING>", "2": "LSP_0001", "3": "LSP_0002"},
            "shpp_chnl": {"0": "<UNK>", "1": "<MISSING>", "2": "CH_0001"},
        },
    }
    # Verify leading-zero codes PC_012 vs PC_12 are strictly distinct
    post_bytes = np.array(["PC_012", "PC_12", "PC_999"], dtype="S6")
    df = pd.DataFrame(
        {
            "lgs_company_nm": ["LSP_0001", "", "LSP_NEW", None],
            "shpp_chnl": ["CH_0001", "CH_0051", "", "CH_0001"],
            "shpp_post_no": ["PC_012", "PC_12", "", "PC_123456789"],
        }
    )
    enc = encode_categorical_chunk(df, cat_maps, post_bytes=post_bytes)
    assert enc["lgs_company_nm"].tolist() == [2, MISSING_ID, UNK_ID, MISSING_ID]
    assert enc["shpp_chnl"].tolist() == [2, UNK_ID, MISSING_ID, 2]
    assert enc["shpp_post_no"].tolist() == [2, 3, MISSING_ID, UNK_ID]

    decoded = decode_column(enc["lgs_company_nm"], "lgs_company_nm", cat_maps)
    assert decoded == ["LSP_0001", "<MISSING>", "<UNK>", "<MISSING>"]

    post_ids = _encode_post_array(pd.Series(["PC_012", "PC_0012", ""]), post_bytes)
    assert post_ids.tolist() == [2, UNK_ID, MISSING_ID]


def test_data_prep_timestamp_and_parquet_schema_roundtrip(tmp_path: Path) -> None:
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from src.data_prep import (
        CAT_COLS_17,
        STAGE_TIME_COLS,
        TEST_SCHEMA,
        TRAIN_CORE_SCHEMA,
        TRAIN_STAGES_SCHEMA,
        _assert_schema_exact,
        _parse_timestamp_arrow,
    )

    assert len(_parse_timestamp_arrow(pd.Series([], dtype=str), nullable=False)) == 0
    all_null = _parse_timestamp_arrow(pd.Series(["", ""], name="t"), nullable=True)
    assert all_null.null_count == 2
    assert all_null.type == pa.timestamp("ms")

    with pytest.raises(ValueError, match="all empty"):
        _parse_timestamp_arrow(pd.Series(["", ""], name="pay_time"), nullable=False)
    with pytest.raises(ValueError, match="contains empty strings"):
        _parse_timestamp_arrow(pd.Series(["2026-09-01 00:00:00", ""], name="pay_time"), nullable=False)

    mixed = _parse_timestamp_arrow(pd.Series(["2026-09-01 12:34:56", ""], name="pack_time"), nullable=True)
    assert mixed.null_count == 1
    assert mixed.type == pa.timestamp("ms")

    # Verify Parquet roundtrip schema exactness for TRAIN_CORE_SCHEMA, TEST_SCHEMA, TRAIN_STAGES_SCHEMA
    pkg = pa.array(["P1", "P2"], type=pa.string())
    goods = pa.array([1, 2], type=pa.int32())
    weight = pa.array([10.5, 20.0], type=pa.float32())
    cats = [pa.array([2, 3], type=pa.int32()) for _ in CAT_COLS_17]
    post = pa.array([2, 0], type=pa.int32())
    pay = _parse_timestamp_arrow(pd.Series(["2026-09-01 00:00:00", "2026-09-02 00:00:00"]), nullable=False)
    issue = _parse_timestamp_arrow(pd.Series(["2026-09-01 01:00:00", "2026-09-02 01:00:00"]), nullable=False)
    sign = _parse_timestamp_arrow(pd.Series(["2026-09-05 00:00:00", "2026-09-06 00:00:00"]), nullable=False)
    y_hrs = pa.array([96.0, 96.0], type=pa.float64())

    core_tbl = pa.Table.from_arrays([pkg, goods, weight, *cats, post, pay, issue, sign, y_hrs], schema=TRAIN_CORE_SCHEMA)
    test_tbl = pa.Table.from_arrays([pkg, goods, weight, *cats, post, pay, issue], schema=TEST_SCHEMA)
    stage_arrays = [pkg, pay] + [sign if c == "sign_time" else mixed for c in STAGE_TIME_COLS]
    stages_tbl = pa.Table.from_arrays(stage_arrays, schema=TRAIN_STAGES_SCHEMA)

    for name, tbl, schema in (
        ("train_core", core_tbl, TRAIN_CORE_SCHEMA),
        ("test", test_tbl, TEST_SCHEMA),
        ("train_stages", stages_tbl, TRAIN_STAGES_SCHEMA),
    ):
        out_path = tmp_path / f"{name}.parquet"
        with pq.ParquetWriter(out_path, schema, compression="zstd", compression_level=3) as w:
            w.write_table(tbl)
        pf = pq.ParquetFile(out_path)
        _assert_schema_exact(pf.schema_arrow, schema, name)


def test_offline_runtimes_available() -> None:
    expected_root = str(config.ROOT_DIR).lower()
    assert config.PYTHON_RUNTIMES == {
        "primary": config.PRIMARY_PYTHON,
        "gpu": config.GPU_PYTHON,
        "pdf": config.PDF_PYTHON,
    }
    for name, py_path in config.PYTHON_RUNTIMES.items():
        assert py_path.exists(), f"Missing {name} runtime at {py_path}"

    sub_env = config.get_w_subprocess_env(extra={"F4_TEST_EXTRA": "1"})
    assert sub_env["F4_TEST_EXTRA"] == "1"
    assert sub_env["PYTHONPATH"] == str(config.ROOT_DIR)
    for key in ("TMP", "TEMP", "TMPDIR", "TORCH_HOME", "CUDA_CACHE_PATH", "MPLCONFIGDIR"):
        val = sub_env[key].lower()
        assert val.startswith(expected_root), f"{key}={val} does not start with {expected_root}"

    pdf_script = "\n".join(
        [
            "import os, tempfile, pypdf",
            f"root = {expected_root!r}",
            "assert tempfile.gettempdir().lower().startswith(root), tempfile.gettempdir()",
            "assert os.environ['TMP'].lower().startswith(root)",
            "assert hasattr(pypdf, 'PdfReader')",
            "print(pypdf.__version__)",
        ]
    )
    proc = subprocess.run(
        [str(config.PDF_PYTHON), "-c", pdf_script],
        env=config.get_w_subprocess_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.stdout.strip(), "PDF_PYTHON did not output pypdf version"


def test_gpu_smoke() -> None:
    from sklearn.ensemble import HistGradientBoostingRegressor

    rng = np.random.default_rng(config.RANDOM_SEED)
    X = rng.normal(size=(256, 4)).astype(np.float32)
    y = (rng.random(size=256) * 100.0 + 10.0).astype(np.float32)

    hgbr = HistGradientBoostingRegressor(
        loss="quantile",
        quantile=0.90,
        max_iter=10,
        random_state=config.RANDOM_SEED,
    )
    hgbr.fit(X, y)
    preds = hgbr.predict(X[:8])
    assert preds.shape == (8,)
    assert np.all(np.isfinite(preds))

    expected_root = str(config.ROOT_DIR).lower()
    cuda_script = "\n".join(
        [
            "import os, tempfile, torch",
            "import torch.nn as nn",
            f"root = {expected_root!r}",
            "assert tempfile.gettempdir().lower().startswith(root), tempfile.gettempdir()",
            "assert os.environ['TORCH_HOME'].lower().startswith(root)",
            "assert os.environ['CUDA_CACHE_PATH'].lower().startswith(root)",
            "device = 'cuda' if torch.cuda.is_available() else 'cpu'",
            "dev_name = torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU fallback'",
            "torch.manual_seed(42)",
            "x = torch.randn(32, 8, device=device)",
            "y = torch.randn(32, 1, device=device)",
            "layer = nn.Linear(8, 1).to(device)",
            "opt = torch.optim.SGD(layer.parameters(), lr=0.05)",
            "opt.zero_grad()",
            "loss = nn.functional.mse_loss(layer(x), y)",
            "assert torch.isfinite(loss).item(), f'Non-finite loss: {loss}'",
            "loss.backward()",
            "assert layer.weight.grad is not None and torch.isfinite(layer.weight.grad).all().item()",
            "opt.step()",
            "print(f'{torch.__version__}|{dev_name}|{loss.item():.6f}')",
        ]
    )
    proc = subprocess.run(
        [str(config.GPU_PYTHON), "-c", cuda_script],
        env=config.get_w_subprocess_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    assert len(proc.stdout.strip().split("|")) == 3, f"Unexpected runtime smoke output: {proc.stdout}"


@pytest.mark.skipif(
    not config.TRAIN_CORE_PARQUET.exists(),
    reason="Processed Parquet files not built yet",
)
def test_parquet_and_real_splits_integration() -> None:
    import pyarrow.parquet as pq
    from src.data_prep import STAGE_TIME_COLS as DP_STAGE_COLS

    pf_core = pq.ParquetFile(config.TRAIN_CORE_PARQUET)
    pf_stages = pq.ParquetFile(config.TRAIN_STAGES_PARQUET)
    pf_test = pq.ParquetFile(config.TEST_PARQUET)

    assert pf_core.metadata.num_rows == 5_267_074
    assert pf_core.metadata.num_columns == 25
    assert pf_stages.metadata.num_rows == 5_267_074
    assert pf_stages.metadata.num_columns == 45
    assert pf_test.metadata.num_rows == 911_415
    assert pf_test.metadata.num_columns == 23

    # Verify no non-sign stage cols exist in train_core
    core_cols = set(pf_core.schema_arrow.names)
    non_sign_stages = set(DP_STAGE_COLS) - {"sign_time"}
    assert core_cols.isdisjoint(non_sign_stages)

    core_min = pq.read_table(
        config.TRAIN_CORE_PARQUET,
        columns=["pkg_no", "lgs_company_nm", "pay_time", "issue_time", "sign_time"],
    ).to_pandas()

    primary = get_primary_split()
    tr = filter_train_by_cutoff(core_min, primary.t_cut)
    va = get_val_slice(core_min, primary.val_start, primary.val_end)
    assert len(tr) == 3_650_935
    assert len(va) == 904_093
    assert_no_leakage(
        tr,
        va,
        t_cut=primary.t_cut,
        val_start=primary.val_start,
        val_end=primary.val_end,
        expected_carriers=8,
    )
