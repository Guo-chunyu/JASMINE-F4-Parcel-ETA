from __future__ import annotations

import subprocess
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src import censoring, config, cv_split, features, run_baseline, stage_stats
from src.data_prep import CAT_COLS_17, EMPTY_STAGE_COLS, STAGE_TIME_COLS, TEST_COLS


def _make_synthetic_data(
    n_train: int = 360,
    n_test: int = 40,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    carriers = [f"LSP_{i:04d}" for i in range(1, 9)]
    whs = ["WH_0001", "WH_0002", "WH_0003"]
    chnls = ["CH_0001", "CH_0002", "CH_0003", "CH_0004"]
    prvns = ["PV_01", "PV_02", "PV_03"]
    cities = ["CT_001", "CT_002", "CT_003", "CT_004"]
    modes = ["AIR", "SEA"]

    pay_base = pd.Timestamp("2026-08-05 00:00:00")
    pay_offsets_h = np.linspace(0.0, 42.0 * 24.0, n_train)
    pay_times = pd.to_datetime([pay_base + pd.Timedelta(hours=float(h)) for h in pay_offsets_h])
    issue_times = pay_times + pd.to_timedelta(rng.integers(5, 90, size=n_train), unit="m")

    c_arr = rng.choice(carriers, size=n_train)
    wh_arr = rng.choice(whs, size=n_train)
    y_hours = np.clip(
        110.0
        + np.where(c_arr == "LSP_0004", 75.0, 0.0)
        + np.where(wh_arr == "WH_0003", 25.0, 0.0)
        + rng.normal(0.0, 32.0, size=n_train),
        20.0,
        450.0,
    )
    sign_times = pay_times + pd.to_timedelta(y_hours, unit="h")

    core = pd.DataFrame(
        {
            "pkg_no": [f"PKG_{i:012X}" for i in range(n_train)],
            "pkg_goods_cnt": rng.integers(1, 10, size=n_train).astype(np.int32),
            "weight": rng.uniform(100.0, 5000.0, size=n_train).astype(np.float32),
            "shpp_country_nm": ["CO_0001"] * n_train,
            "shpp_prvn_nm": rng.choice(prvns, size=n_train),
            "shpp_city_nm": rng.choice(cities, size=n_train),
            "stk_cate_tp_nm": wh_arr,
            "shpp_chnl": rng.choice(chnls, size=n_train),
            "lgs_company_nm": c_arr,
            "combine_flag": rng.choice(["0", "1"], size=n_train),
            "combine_type": rng.choice(["", "CT_A"], size=n_train),
            "start_airport_cd": rng.choice(["", "HKG", "CAN"], size=n_train),
            "end_airport_cd": rng.choice(["", "LAX", "JFK"], size=n_train),
            "mode_category": rng.choice(modes, size=n_train),
            "pay_mthd": ["PM_0001"] * n_train,
            "business_tp": rng.choice(["B1", "B2"], size=n_train),
            "operation_type": rng.choice(["OP1", "OP2"], size=n_train),
            "route_cat": rng.choice(["", "R1"], size=n_train),
            "sale_area": rng.choice(["SA1", "SA2"], size=n_train),
            "send_country_nm": rng.choice(["", "CN"], size=n_train),
            "shpp_post_no": rng.choice(["PC_001", "PC_002", "PC_003", "PC_004"], size=n_train),
            "pay_time": pay_times,
            "issue_time": issue_times,
            "sign_time": sign_times,
            "y_total_hours": y_hours.astype(np.float64),
        }
    )

    stages_dict: dict[str, object] = {
        "pkg_no": core["pkg_no"].copy(),
        "pay_time": core["pay_time"].copy(),
    }
    for scol in STAGE_TIME_COLS:
        if scol == "sign_time":
            stages_dict[scol] = core["sign_time"].copy()
        elif scol in EMPTY_STAGE_COLS:
            stages_dict[scol] = pd.Series([pd.NaT] * n_train, dtype="datetime64[ns]")
        elif scol == "pack_time":
            stages_dict[scol] = core["issue_time"] + pd.Timedelta(hours=18)
        elif scol == "goods_send_time":
            stages_dict[scol] = core["issue_time"] + pd.Timedelta(hours=24)
        elif scol == "accept_time":
            stages_dict[scol] = core["issue_time"] + pd.Timedelta(hours=60)
        elif scol == "outsend_time":
            stages_dict[scol] = core["issue_time"] + pd.Timedelta(hours=80)
        elif scol == "collectsign_time":
            stages_dict[scol] = core["sign_time"] - pd.Timedelta(hours=2)
        else:
            stages_dict[scol] = core["issue_time"] + pd.Timedelta(hours=40)
    stages = pd.DataFrame(stages_dict)

    test_df = core.iloc[:n_test][list(TEST_COLS)].copy().reset_index(drop=True)
    test_df["pkg_no"] = [f"TEST_{i:010X}" for i in range(n_test)]
    test_df["pay_time"] = pd.to_datetime(
        [pd.Timestamp("2026-09-21 00:00:00") + pd.Timedelta(hours=float(i * 4)) for i in range(n_test)]
    )
    test_df["issue_time"] = test_df["pay_time"] + pd.Timedelta(minutes=20)
    return core, stages, test_df


def test_config_primary_python_uses_project_or_current_environment() -> None:
    candidate = config.VENV_DIR / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    expected = Path(os.environ["F4_PRIMARY_PYTHON"]) if os.environ.get("F4_PRIMARY_PYTHON") else (
        candidate if candidate.exists() else Path(sys.executable)
    )
    assert config.PRIMARY_PYTHON == expected
    assert config.PRIMARY_PYTHON.exists()
    assert config.GPU_PYTHON.exists()
    assert config.PDF_PYTHON.exists()


def test_stage_stats_strict_sign_and_stage_cutoff() -> None:
    core, stages, _ = _make_synthetic_data(n_train=300, seed=101)
    t_cut = pd.Timestamp("2026-09-05 00:00:00")
    post_mask = core["sign_time"] >= t_cut
    assert post_mask.any()

    stages_a = stages.copy()
    stages_a.loc[post_mask, "pack_time"] = pd.Timestamp("2026-09-04 23:00:00")
    stages_b = stages.copy()
    stages_b.loc[post_mask, "pack_time"] = pd.Timestamp("2026-08-01 00:00:00")

    res_a = stage_stats.compute_causal_stage_stats(core, stages_a, t_cut)
    res_b = stage_stats.compute_causal_stage_stats(core, stages_b, t_cut)
    pd.testing.assert_frame_equal(res_a["carrier_stats"], res_b["carrier_stats"])
    assert np.isfinite(res_a["global_mean"])


def test_stage_stats_recording_inversions_and_all_null_cols() -> None:
    core, stages, _ = _make_synthetic_data(n_train=300, seed=102)
    t_cut = pd.Timestamp("2026-09-05 00:00:00")

    # Recording inversion: pack_time 2 days before issue_time
    stages_inv = stages.copy()
    stages_inv.loc[:80, "pack_time"] = stages_inv.loc[:80, "issue_time"] if "issue_time" in stages_inv else core.loc[:80, "issue_time"] - pd.Timedelta(days=2)
    res_inv = stage_stats.compute_causal_stage_stats(core, stages_inv, t_cut)
    cs = res_inv["carrier_stats"]
    num = cs.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    assert np.isfinite(num).all()
    assert (num >= 0.0).all()
    assert (cs["hist_stage_inv_rate"] > 0.0).any()

    # All-null pack_time for LSP_0001 must NOT become 0.0
    stages_null1 = stages.copy()
    stages_null1.loc[core["lgs_company_nm"] == "LSP_0001", "pack_time"] = pd.NaT
    res_null1 = stage_stats.compute_causal_stage_stats(core, stages_null1, t_cut)
    row1 = res_null1["carrier_stats"].loc[res_null1["carrier_stats"]["lgs_company_nm"] == "LSP_0001"]
    assert float(row1["hist_stage_pack_mean"].iloc[0]) > 0.0

    # All-null pack_time everywhere must fall back to positive finite global_mean
    stages_all_null = stages.copy()
    stages_all_null["pack_time"] = pd.NaT
    res_all_null = stage_stats.compute_causal_stage_stats(core, stages_all_null, t_cut)
    assert np.isfinite(res_all_null["global_mean"]) and res_all_null["global_mean"] > 0.0


def test_stage_stats_missing_group_fallback_and_stripped_stages() -> None:
    core, stages, _ = _make_synthetic_data(n_train=300, seed=103)
    t_cut = pd.Timestamp("2026-09-05 00:00:00")
    mask8 = core["lgs_company_nm"] == "LSP_0008"
    core.loc[mask8, "sign_time"] = t_cut + pd.Timedelta(days=5)
    stages.loc[mask8, "sign_time"] = t_cut + pd.Timedelta(days=5)

    # Strip post-cutoff rows and shuffle order in stages
    stages_stripped = stages.loc[stages["sign_time"] < t_cut].sample(frac=1.0, random_state=7).reset_index(drop=True)
    res = stage_stats.compute_causal_stage_stats(core, stages_stripped, t_cut)
    cs = res["carrier_stats"]
    assert "LSP_0008" not in set(cs["lgs_company_nm"])
    assert np.isfinite(res["global_mean"])


def test_censoring_weights_positive_finite_bounded() -> None:
    core, _, _ = _make_synthetic_data(n_train=300, seed=104)
    t_cut = pd.Timestamp("2026-09-05 00:00:00")
    tr = cv_split.filter_train_by_cutoff(core, t_cut)
    w_no_y = censoring.compute_ipcw_weights(tr, t_cut)
    w_with_y = censoring.compute_ipcw_weights(tr, t_cut, y_hours=tr["y_total_hours"].to_numpy())
    for w in (w_no_y, w_with_y):
        assert len(w) == len(tr)
        assert np.isfinite(w).all()
        assert (w > 0.0).all()
        assert float(w.max() / max(float(w.min()), 1e-12)) <= 100.0

    empty_w = censoring.compute_ipcw_weights(tr.iloc[:0], t_cut)
    assert len(empty_w) == 0


def test_censoring_late_cohort_and_early_uncensored_invariants() -> None:
    t_cut = pd.Timestamp("2026-09-15 00:00:00")
    df = pd.DataFrame(
        {
            "pkg_no": ["P1", "P2"],
            "lgs_company_nm": ["LSP_0006", "LSP_0006"],
            "pay_time": [pd.Timestamp("2026-08-05 00:00:00"), pd.Timestamp("2026-09-13 00:00:00")],
            "issue_time": [pd.Timestamp("2026-08-05 00:10:00"), pd.Timestamp("2026-09-13 00:10:00")],
            "sign_time": [pd.Timestamp("2026-08-12 00:00:00"), pd.Timestamp("2026-09-14 12:00:00")],
        }
    )
    w = censoring.compute_ipcw_weights(df, t_cut)
    assert w[1] >= w[0]

    w_single = censoring.compute_ipcw_weights(df.iloc[[0]], t_cut)
    assert abs(float(w_single[0]) - 1.0) <= 0.15


def test_censoring_recovers_pre_cutoff_mean_and_p90() -> None:
    rng = np.random.default_rng(2026)
    n = 12000
    t_cut = pd.Timestamp("2026-09-12 00:00:00")
    span_h = 42.0 * 24.0
    pay_h = rng.uniform(0.0, span_h, size=n)
    pay_times = pd.to_datetime([t_cut - pd.Timedelta(hours=float(span_h - h)) for h in pay_h])
    y_true = np.clip(rng.gamma(shape=4.0, scale=45.0, size=n), 15.0, 800.0)
    sign_times = pay_times + pd.to_timedelta(y_true, unit="h")

    obs_mask = sign_times < t_cut
    df_obs = pd.DataFrame(
        {
            "pkg_no": [f"P_{i}" for i in range(int(obs_mask.sum()))],
            "lgs_company_nm": ["LSP_0004"] * int(obs_mask.sum()),
            "pay_time": pay_times[obs_mask],
            "sign_time": sign_times[obs_mask],
        }
    )
    y_obs = y_true[obs_mask]
    w = censoring.compute_ipcw_weights(df_obs, t_cut, y_hours=y_obs, recency_boost=0.0, max_weight=50.0)

    true_mean = float(np.mean(y_true))
    obs_mean = float(np.mean(y_obs))
    ipcw_mean = float(np.average(y_obs, weights=w))
    assert abs(ipcw_mean - true_mean) < abs(obs_mean - true_mean)

    # Weighted p90 check
    order = np.argsort(y_obs)
    cw = np.cumsum(w[order]) / np.sum(w)
    ipcw_p90 = float(y_obs[order][np.searchsorted(cw, 0.90)])
    true_p90 = float(np.percentile(y_true, 90.0))
    obs_p90 = float(np.percentile(y_obs, 90.0))
    assert abs(ipcw_p90 - true_p90) < abs(obs_p90 - true_p90)


def test_features_zero_stage_cols_and_schema_parity(tmp_path: Path) -> None:
    core, stages, _ = _make_synthetic_data(n_train=360, seed=105)
    sp = cv_split.SplitSpec(
        name="t_fold",
        t_cut=pd.Timestamp("2026-09-05 00:00:00"),
        val_start=pd.Timestamp("2026-09-05 00:00:00"),
        val_end=pd.Timestamp("2026-09-14 00:00:00"),
    )

    # 1. Raw string input path
    (X_tr_s, y_tr_s, w_tr_s, m_tr_s), (X_val_s, y_val_s, m_val_s) = features.build_fold_datasets(
        sp, cfg=config, train_core_df=core, train_stages_df=stages
    )
    assert list(X_tr_s.columns) == list(X_val_s.columns)
    assert list(X_tr_s.dtypes) == list(X_val_s.dtypes)
    assert set(X_tr_s.columns).isdisjoint(cv_split.FORBIDDEN_FEATURE_COLS)
    assert len(X_tr_s) == len(y_tr_s) == len(w_tr_s) == len(m_tr_s)
    assert len(X_val_s) == len(y_val_s) == len(m_val_s)

    # 2. Int32-encoded input path (matching M1 Parquet contract)
    sys.path.insert(0, str(config.ROOT_DIR / "tests_e2e"))
    import e2e_fixtures as fx

    proc_dir = tmp_path / "data" / "processed"
    cat_maps = fx.write_synthetic_category_maps(core.loc[core["sign_time"] < sp.t_cut], proc_dir)
    core_int = fx.encode_df_with_category_maps(core, cat_maps, proc_dir)
    cfg_ns = fx.clone_config_with_paths(config, tmp_path)
    (X_tr_i, _, _, m_tr_i), (X_val_i, _, m_val_i) = features.build_fold_datasets(
        sp, cfg=cfg_ns, train_core_df=core_int, train_stages_df=stages
    )
    assert list(X_tr_i.columns) == list(X_val_i.columns)
    assert set(m_val_i["lgs_company_nm"]).issubset({f"LSP_{i:04d}" for i in range(1, 9)})
    assert set(m_tr_i["lgs_company_nm"]).issubset({f"LSP_{i:04d}" for i in range(1, 9)})


def test_features_future_signed_poison_invariance() -> None:
    core, stages, _ = _make_synthetic_data(n_train=360, seed=106)
    sp = cv_split.SplitSpec(
        name="t_fold",
        t_cut=pd.Timestamp("2026-09-05 00:00:00"),
        val_start=pd.Timestamp("2026-09-05 00:00:00"),
        val_end=pd.Timestamp("2026-09-14 00:00:00"),
    )
    n_adv = 40
    adv_core = core.iloc[:n_adv].copy().reset_index(drop=True)
    adv_stages = stages.iloc[:n_adv].copy().reset_index(drop=True)
    adv_core["pkg_no"] = [f"POISON_{i:06X}" for i in range(n_adv)]
    adv_stages["pkg_no"] = adv_core["pkg_no"]
    adv_core["pay_time"] = pd.Timestamp("2026-08-20 00:00:00")
    adv_core["issue_time"] = pd.Timestamp("2026-08-20 01:00:00")
    adv_core["sign_time"] = pd.Timestamp("2026-09-25 00:00:00")
    adv_core["y_total_hours"] = 1999.0
    adv_stages["pay_time"] = adv_core["pay_time"]
    adv_stages["sign_time"] = adv_core["sign_time"]
    adv_stages["pack_time"] = pd.Timestamp("2026-09-24 00:00:00")

    core_p = pd.concat([core, adv_core], ignore_index=True)
    stages_p = pd.concat([stages, adv_stages], ignore_index=True)

    (X_tr1, y_tr1, w_tr1, _), (X_val1, y_val1, _) = features.build_fold_datasets(
        # Payment/order arrival is already known at the cutoff. Hold that cohort
        # fixed while injecting unavailable labels/stages in the second input.
        sp, cfg=config, train_core_df=core, train_stages_df=stages,
        arrival_pay_times=core_p["pay_time"],
    )
    (X_tr2, y_tr2, w_tr2, _), (X_val2, y_val2, _) = features.build_fold_datasets(
        sp, cfg=config, train_core_df=core_p, train_stages_df=stages_p,
        arrival_pay_times=core_p["pay_time"],
    )
    pd.testing.assert_frame_equal(X_tr1, X_tr2)
    np.testing.assert_array_equal(y_tr1, y_tr2)
    np.testing.assert_array_equal(w_tr1, w_tr2)
    pd.testing.assert_frame_equal(X_val1, X_val2)
    np.testing.assert_array_equal(y_val1, y_val2)


def test_features_val_stage_poison_and_stripped_val_invariance() -> None:
    core, stages, _ = _make_synthetic_data(n_train=360, seed=107)
    sp = cv_split.SplitSpec(
        name="t_fold",
        t_cut=pd.Timestamp("2026-09-05 00:00:00"),
        val_start=pd.Timestamp("2026-09-05 00:00:00"),
        val_end=pd.Timestamp("2026-09-14 00:00:00"),
    )
    val_mask = (core["pay_time"] >= sp.val_start) & (core["pay_time"] < sp.val_end)
    val_pkgs = set(core.loc[val_mask, "pkg_no"])

    stages_stripped = stages.loc[~stages["pkg_no"].isin(val_pkgs)].copy().reset_index(drop=True)
    stages_poisoned = stages.copy()
    p_mask = stages_poisoned["pkg_no"].isin(val_pkgs)
    for scol in STAGE_TIME_COLS:
        stages_poisoned.loc[p_mask, scol] = pd.Timestamp("2099-12-31 00:00:00")
    core_poisoned = core.copy()
    core_poisoned.loc[val_mask, "sign_time"] = pd.Timestamp("2099-12-31 00:00:00")
    core_poisoned.loc[val_mask, "y_total_hours"] = 9999.0

    _, (X_val_s, _, _) = features.build_fold_datasets(sp, cfg=config, train_core_df=core, train_stages_df=stages_stripped)
    _, (X_val_p, _, _) = features.build_fold_datasets(sp, cfg=config, train_core_df=core_poisoned, train_stages_df=stages_poisoned)
    pd.testing.assert_frame_equal(X_val_s, X_val_p)


def test_features_causal_congestion_no_future_peek() -> None:
    core, stages, _ = _make_synthetic_data(n_train=360, seed=108)
    sp = cv_split.SplitSpec(
        name="t_fold",
        t_cut=pd.Timestamp("2026-09-05 00:00:00"),
        val_start=pd.Timestamp("2026-09-05 00:00:00"),
        val_end=pd.Timestamp("2026-09-14 00:00:00"),
    )
    val_mask = (core["pay_time"] >= sp.val_start) & (core["pay_time"] < sp.val_end)
    earliest_idx = core.index[val_mask][0]
    earliest_pkg = core.loc[earliest_idx, "pkg_no"]
    earliest_pay = pd.Timestamp(core.loc[earliest_idx, "pay_time"])

    core_mut = core.copy()
    stages_mut = stages.copy()
    extra = core.iloc[:10].copy().reset_index(drop=True)
    extra["pkg_no"] = [f"EXTRA_{i:06X}" for i in range(10)]
    extra["pay_time"] = earliest_pay + pd.Timedelta(hours=3)
    extra["issue_time"] = extra["pay_time"] + pd.Timedelta(minutes=15)
    extra["sign_time"] = sp.val_end + pd.Timedelta(days=3)
    extra_st = stages.iloc[:10].copy().reset_index(drop=True)
    extra_st["pkg_no"] = extra["pkg_no"]
    extra_st["pay_time"] = extra["pay_time"]
    extra_st["sign_time"] = extra["sign_time"]
    core_mut = pd.concat([core_mut, extra], ignore_index=True)
    stages_mut = pd.concat([stages_mut, extra_st], ignore_index=True)

    _, (X_val1, _, m1) = features.build_fold_datasets(sp, cfg=config, train_core_df=core, train_stages_df=stages)
    _, (X_val2, _, m2) = features.build_fold_datasets(sp, cfg=config, train_core_df=core_mut, train_stages_df=stages_mut)
    r1 = X_val1.loc[m1["pkg_no"] == earliest_pkg].reset_index(drop=True)
    r2 = X_val2.loc[m2["pkg_no"] == earliest_pkg].reset_index(drop=True)
    pd.testing.assert_frame_equal(r1, r2)


def test_features_unseen_ch0051_ch0032_city_post_hierarchical_fallback() -> None:
    core, stages, _ = _make_synthetic_data(n_train=360, seed=109)
    sp = cv_split.SplitSpec(
        name="t_fold",
        t_cut=pd.Timestamp("2026-09-05 00:00:00"),
        val_start=pd.Timestamp("2026-09-05 00:00:00"),
        val_end=pd.Timestamp("2026-09-14 00:00:00"),
    )
    val_mask = (core["pay_time"] >= sp.val_start) & (core["pay_time"] < sp.val_end)
    idx1 = core.index[val_mask & (core["lgs_company_nm"] == "LSP_0001")][:3]
    idx5 = core.index[val_mask & (core["lgs_company_nm"] == "LSP_0005")][:3]
    core.loc[idx1, "shpp_chnl"] = "CH_0051"
    core.loc[idx5, "shpp_chnl"] = "CH_0032"
    core.loc[val_mask, "shpp_city_nm"] = "CT_UNSEEN_999"
    core.loc[val_mask, "shpp_post_no"] = "PS_UNSEEN_999"

    _, (X_val, _, _) = features.build_fold_datasets(sp, cfg=config, train_core_df=core, train_stages_df=stages)
    num = X_val.select_dtypes(include=[np.number]).to_numpy(dtype=float)
    assert np.isfinite(num).all()
    # Unseen postcode inherits te_c_prvn_city_mean, which inherits te_c_prvn_mean
    assert np.allclose(X_val["te_post_mean"], X_val["te_c_prvn_city_mean"], atol=1e-4)
    assert np.allclose(X_val["te_c_prvn_city_mean"], X_val["te_c_prvn_mean"], atol=1e-4)
    # Unseen channel on LSP_0001 inherits te_c_wh_mean for te_c_wh_chnl_mean
    lsp1_pos = np.where((core.loc[val_mask, "lgs_company_nm"] == "LSP_0001").to_numpy())[0][:3]
    assert np.allclose(
        X_val.iloc[lsp1_pos]["te_c_wh_chnl_mean"],
        X_val.iloc[lsp1_pos]["te_c_wh_mean"],
        atol=1e-4,
    )


def test_features_aug31_anomaly_and_nullable_cols() -> None:
    core, stages, _ = _make_synthetic_data(n_train=400, seed=110)
    sp = cv_split.SplitSpec(
        name="aug31_fold",
        t_cut=pd.Timestamp("2026-08-30 00:00:00"),
        val_start=pd.Timestamp("2026-08-30 00:00:00"),
        val_end=pd.Timestamp("2026-09-05 00:00:00"),
    )
    val_mask = (core["pay_time"] >= sp.val_start) & (core["pay_time"] < sp.val_end)
    val_idx = core.index[val_mask]
    core.loc[val_idx[0], "pay_time"] = pd.Timestamp("2026-08-31 15:00:00")
    core.loc[val_idx[0], "issue_time"] = pd.Timestamp("2026-08-31 14:55:00")  # negative lag edge case
    for col in ("combine_type", "start_airport_cd", "end_airport_cd", "route_cat", "send_country_nm"):
        core[col] = None

    (X_tr, _, _, _), (X_val, _, m_val) = features.build_fold_datasets(
        sp, cfg=config, train_core_df=core, train_stages_df=stages
    )
    assert np.isfinite(X_tr.to_numpy(dtype=float)).all()
    assert np.isfinite(X_val.to_numpy(dtype=float)).all()
    row0 = X_val.loc[m_val["pkg_no"] == core.loc[val_idx[0], "pkg_no"]].iloc[0]
    assert row0["is_aug31_anomaly"] == 1.0
    assert row0["is_aug31_afternoon"] == 1.0
    assert row0["issue_lag_hours"] == 0.0
    assert row0["is_zero_or_neg_issue_lag"] == 1.0


def test_features_dtype_float32_memory_discipline() -> None:
    core, stages, _ = _make_synthetic_data(n_train=300, seed=111)
    sp = cv_split.SplitSpec(
        name="t_fold",
        t_cut=pd.Timestamp("2026-09-05 00:00:00"),
        val_start=pd.Timestamp("2026-09-05 00:00:00"),
        val_end=pd.Timestamp("2026-09-14 00:00:00"),
    )
    (X_tr, _, _, _), (X_val, _, _) = features.build_fold_datasets(
        sp, cfg=config, train_core_df=core, train_stages_df=stages
    )
    assert X_tr.select_dtypes(include=["object", "string"]).shape[1] == 0
    for col, dt in X_tr.dtypes.items():
        assert dt in (np.dtype("float32"), np.dtype("int32")), f"{col} has unexpected dtype {dt}"


def test_build_test_features_no_target_or_stage_dependency() -> None:
    core, stages, test_df = _make_synthetic_data(n_train=360, n_test=40, seed=112)
    (X_tr, y_tr, w_tr, _), (X_te, m_te) = features.build_test_features(
        cfg=config, train_core_df=core, train_stages_df=stages, test_df=test_df
    )
    assert len(X_te) == len(test_df) == len(m_te)
    assert list(X_tr.columns) == list(X_te.columns)
    assert len(y_tr) == len(w_tr) == len(X_tr)
    assert np.isfinite(X_te.to_numpy(dtype=float)).all()


def test_run_baseline_cli_help_and_smoke(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "src.run_baseline", "--help"],
        cwd=str(config.ROOT_DIR),
        env=config.get_w_subprocess_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "baseline" in proc.stdout.lower()

    core, stages, _ = _make_synthetic_data(n_train=600, seed=113)
    sys.path.insert(0, str(config.ROOT_DIR / "tests_e2e"))
    import e2e_fixtures as fx

    proc_dir = tmp_path / "data" / "processed"
    cat_maps = fx.write_synthetic_category_maps(core, proc_dir)
    core_int = fx.encode_df_with_category_maps(core, cat_maps, proc_dir)
    pq.write_table(pa.Table.from_pandas(core_int, preserve_index=False), proc_dir / "train_core.parquet")
    pq.write_table(pa.Table.from_pandas(stages, preserve_index=False), proc_dir / "train_stages.parquet")

    cfg_ns = fx.clone_config_with_paths(config, tmp_path)
    out = run_baseline.run_baseline(
        splits=["roll_aug25", "hold_sep12"],
        max_iter=15,
        log=True,
        cfg=cfg_ns,
        ledger_path=tmp_path / "experiments" / "ledger.csv",
        artifacts_dir=tmp_path / "experiments" / "artifacts",
    )
    ledger = pd.read_csv(tmp_path / "experiments" / "ledger.csv")
    assert ledger["exp_id"].iloc[-2] == "baseline_m2_mean_oof"
    assert ledger["exp_id"].iloc[-1] == "baseline_m2_quantile_oof"
    assert float(ledger["A"].iloc[-1]) < float(ledger["A"].iloc[0])

    oof_df = pd.read_csv(out["oof_artifact_path"])
    assert list(oof_df.columns) == ["pkg_no", "lgs_company_nm", "y_total_hours", "pred_hours"]
    assert not oof_df["pkg_no"].duplicated().any()
    assert (oof_df["pred_hours"] > 0.0).all()


def test_src_passes_e2e_ast_antileakage_scanner() -> None:
    sys.path.insert(0, str(config.ROOT_DIR / "tests_e2e"))
    import e2e_fixtures as fx

    ok, errs = fx.scan_src_antileakage(config.ROOT_DIR / "src")
    assert ok, f"AST anti-leakage violations: {errs}"
