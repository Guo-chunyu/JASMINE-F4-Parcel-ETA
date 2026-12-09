"""Tier 1 E2E Feature Coverage Tests (70 tests: 5 per Feature F1..F14)."""
from __future__ import annotations

import copy
import dataclasses
import inspect
import json
import os
import re
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import e2e_fixtures as fx


def _safe_eval_predictions(metrics_mod, truth_df, pred_df, exp_id, notes, tmp_dir: Path):
    fn = metrics_mod.evaluate_predictions
    sig = inspect.signature(fn)
    ledger_tmp = tmp_dir / "test_ledger.csv"
    if "ledger_path" in sig.parameters:
        return fn(truth_df, pred_df, exp_id=exp_id, notes=notes, ledger_path=ledger_tmp)
    # Prevent test calls from mutating real workspace experiments/ledger.csv
    cfg_mod = fx.import_target_src("src.config")
    orig_ledger = getattr(cfg_mod, "LEDGER_PATH", None)
    orig_exp = getattr(cfg_mod, "EXPERIMENTS_DIR", None)
    try:
        if orig_ledger is not None:
            cfg_mod.LEDGER_PATH = ledger_tmp
        if orig_exp is not None:
            cfg_mod.EXPERIMENTS_DIR = tmp_dir
        return fn(truth_df, pred_df, exp_id, notes)
    finally:
        if orig_ledger is not None:
            cfg_mod.LEDGER_PATH = orig_ledger
        if orig_exp is not None:
            cfg_mod.EXPERIMENTS_DIR = orig_exp


def _make_fold_spec(cv_split_mod, t_cut_str="2026-09-05 00:00:00", val_start_str="2026-09-05 00:00:00", val_end_str="2026-09-14 00:00:00"):
    splits = cv_split_mod.get_temporal_splits()
    t_cut = pd.Timestamp(t_cut_str)
    val_start = pd.Timestamp(val_start_str)
    val_end = pd.Timestamp(val_end_str)
    if splits:
        sample = splits[0]
        if isinstance(sample, dict):
            cloned = dict(sample)
            if "name" in cloned:
                cloned["name"] = "e2e_fold"
            elif "fold_id" in cloned:
                cloned["fold_id"] = "e2e_fold"
            else:
                cloned["name"] = "e2e_fold"
            cloned["t_cut"] = t_cut
            cloned["val_start"] = val_start
            cloned["val_end"] = val_end
            return cloned
        if dataclasses.is_dataclass(sample):
            field_names = {f.name for f in dataclasses.fields(sample)}
            updates: dict[str, object] = {"t_cut": t_cut, "val_start": val_start, "val_end": val_end}
            if "name" in field_names:
                updates["name"] = "e2e_fold"
            elif "fold_id" in field_names:
                updates["fold_id"] = "e2e_fold"
            try:
                return dataclasses.replace(sample, **updates)
            except TypeError:
                pass
        cls = type(sample)
        try:
            return cls(name="e2e_fold", t_cut=t_cut, val_start=val_start, val_end=val_end)
        except TypeError:
            try:
                cloned_obj = copy.copy(sample)
                for attr, val in (("t_cut", t_cut), ("val_start", val_start), ("val_end", val_end)):
                    object.__setattr__(cloned_obj, attr, val)
                return cloned_obj
            except Exception:
                pass
    from types import SimpleNamespace
    return SimpleNamespace(name="e2e_fold", t_cut=t_cut, val_start=val_start, val_end=val_end)


def _get_ipcw_weights_adapter(df: pd.DataFrame, t_cut: pd.Timestamp, stages_df: pd.DataFrame | None = None) -> np.ndarray:
    """Obtain IPCW/sample weights via src.censoring.compute_ipcw_weights if exposed, else via features.build_fold_datasets."""
    try:
        cens = fx.import_target_src("src.censoring")
    except ImportError:
        cens = None
    if cens is not None and hasattr(cens, "compute_ipcw_weights"):
        return np.asarray(cens.compute_ipcw_weights(df, t_cut), dtype=float)

    cfg = fx.import_target_src("src.config")
    cv_split = fx.import_target_src("src.cv_split")
    features = fx.import_target_src("src.features")
    # Ensure at least 1 validation row exists after t_cut for build_fold_datasets
    core_full = df.copy()
    if "issue_time" not in core_full.columns:
        core_full["issue_time"] = pd.to_datetime(core_full["pay_time"]) + pd.Timedelta(minutes=10)
    for col in fx.SHARED_23_COLS:
        if col not in core_full.columns:
            if col == "pkg_goods_cnt":
                core_full[col] = 1
            elif col == "weight":
                core_full[col] = 500.0
            elif col == "shpp_country_nm":
                core_full[col] = "CO_0001"
            elif col == "pay_mthd":
                core_full[col] = "PM_0001"
            elif col in fx.NULLABLE_DECISION_COLS:
                core_full[col] = None
            else:
                core_full[col] = "DEFAULT"
    # Ensure >= 10 pre-cutoff training rows so KFold(n_splits=5) in features.py cannot fail on 1-2 rows
    orig_pkgs = core_full["pkg_no"].astype(str).tolist()
    if len(core_full) < 10:
        n_pad = 10 - len(core_full)
        pad_rows = []
        base_row = core_full.iloc[0].to_dict()
        for pi in range(n_pad):
            r = dict(base_row)
            r["pkg_no"] = f"PKG_EEEE0000{pi:04X}"
            r["pay_time"] = pd.Timestamp("2026-08-05 00:00:00") + pd.Timedelta(hours=pi)
            r["issue_time"] = r["pay_time"] + pd.Timedelta(minutes=10)
            r["sign_time"] = min(pd.Timestamp(t_cut) - pd.Timedelta(days=1), r["pay_time"] + pd.Timedelta(days=4))
            r["y_total_hours"] = float((r["sign_time"] - r["pay_time"]).total_seconds() / 3600.0)
            pad_rows.append(r)
        core_full = pd.concat([core_full, pd.DataFrame(pad_rows)], ignore_index=True)

    val_row = core_full.iloc[[0]].copy()
    val_row["pkg_no"] = "PKG_FFFFFFFFFFFE"
    val_row["pay_time"] = pd.Timestamp(t_cut) + pd.Timedelta(hours=1)
    val_row["issue_time"] = pd.Timestamp(t_cut) + pd.Timedelta(hours=1, minutes=10)
    val_row["sign_time"] = pd.Timestamp(t_cut) + pd.Timedelta(days=2)
    core_with_val = pd.concat([core_full, val_row], ignore_index=True)

    if stages_df is None:
        st_data = {"pkg_no": core_with_val["pkg_no"], "pay_time": core_with_val["pay_time"]}
        for scol in fx.STAGE_43_COLS:
            st_data[scol] = core_with_val["sign_time"] if scol == "sign_time" else pd.Series([pd.NaT] * len(core_with_val), dtype="datetime64[ns]")
        stages_full = pd.DataFrame(st_data)
    else:
        stages_full = stages_df

    sp = _make_fold_spec(
        cv_split,
        t_cut_str=str(pd.Timestamp(t_cut)),
        val_start_str=str(pd.Timestamp(t_cut)),
        val_end_str=str(pd.Timestamp(t_cut) + pd.Timedelta(days=9)),
    )
    with fx.e2e_temp_dir("ipcw_adp_") as tmp:
        (_, _, w_tr, meta_tr), _ = fx.call_build_fold_datasets(features, sp, tmp, core_with_val, stages_full, cfg)
    w_arr = np.asarray(w_tr, dtype=float)
    if "pkg_no" in meta_tr.columns and len(meta_tr) == len(w_arr):
        w_map = dict(zip(meta_tr["pkg_no"].astype(str), w_arr))
        if all(p in w_map for p in orig_pkgs):
            return np.asarray([w_map[p] for p in orig_pkgs], dtype=float)
    return w_arr[:len(orig_pkgs)]


# ---------------------------------------------------------------------------
# F1: Data Prep & Schema Contract (5 tests)
# ---------------------------------------------------------------------------

class TestT1F1DataPrepSchema(unittest.TestCase):
    TIER = 1
    FEATURE = "F1"

    def test_t1_f1_01_outputs_exist(self):
        ctx = fx.get_context()
        proc = ctx.target_root / "data" / "processed"
        for fname in ("train_core.parquet", "train_stages.parquet", "test.parquet", "shpp_post_no_map.parquet"):
            fpath = proc / fname
            self.assertTrue(fpath.exists(), f"Missing processed file: {fpath}")
            self.assertGreater(fpath.stat().st_size, 0, f"Empty processed file: {fpath}")
            if ctx.mode == "full":
                self.assertTrue(fx.is_parquet_file(fpath), f"Invalid PAR1 magic in {fpath}")
        cat_maps = proc / "category_maps.json"
        self.assertTrue(cat_maps.exists() and cat_maps.stat().st_size > 0, f"Missing category_maps.json: {cat_maps}")

    def test_t1_f1_02_exact_row_counts(self):
        ctx = fx.get_context()
        proc = ctx.target_root / "data" / "processed"
        _, n_core = fx.read_parquet_schema_and_count(proc / "train_core.parquet")
        _, n_stages = fx.read_parquet_schema_and_count(proc / "train_stages.parquet")
        _, n_test = fx.read_parquet_schema_and_count(proc / "test.parquet")
        if ctx.mode == "full":
            self.assertEqual(n_core, fx.EXPECTED_TRAIN_ROW_COUNT)
            self.assertEqual(n_stages, fx.EXPECTED_TRAIN_ROW_COUNT)
            self.assertEqual(n_test, fx.EXPECTED_TEST_ROW_COUNT)
        else:
            self.assertEqual(n_core, n_stages)
            self.assertGreater(n_core, 0)
            self.assertGreater(n_test, 0)

    def test_t1_f1_03_column_separation_contract(self):
        ctx = fx.get_context()
        proc = ctx.target_root / "data" / "processed"
        core_cols, _ = fx.read_parquet_schema_and_count(proc / "train_core.parquet")
        stage_cols, _ = fx.read_parquet_schema_and_count(proc / "train_stages.parquet")
        test_cols, _ = fx.read_parquet_schema_and_count(proc / "test.parquet")

        self.assertEqual(list(test_cols), list(fx.SHARED_23_COLS))
        for col in fx.SHARED_23_COLS:
            self.assertIn(col, core_cols)
        self.assertIn("sign_time", core_cols)
        self.assertIn("y_total_hours", core_cols)
        self.assertTrue(set(core_cols).isdisjoint(set(fx.STAGE_42_NO_SIGN)))

        self.assertIn("pkg_no", stage_cols)
        for scol in fx.STAGE_43_COLS:
            self.assertIn(scol, stage_cols)

    def test_t1_f1_04_id_and_label_invariants(self):
        ctx = fx.get_context()
        proc = ctx.target_root / "data" / "processed"
        if ctx.mode == "full":
            import pyarrow.parquet as pq
            pf_core = pq.ParquetFile(proc / "train_core.parquet")
            train_pkgs: set[str] = set()
            for rg_idx in range(pf_core.num_row_groups):
                tbl = pf_core.read_row_group(rg_idx, columns=["pkg_no", "pay_time", "issue_time", "sign_time", "y_total_hours"])
                df_rg = tbl.to_pandas()
                self.assertTrue(df_rg["pkg_no"].notna().all())
                self.assertTrue(df_rg["pkg_no"].astype(str).str.match(fx.PKG_NO_REGEX).all())
                train_pkgs.update(df_rg["pkg_no"].astype(str).tolist())
                y = pd.to_numeric(df_rg["y_total_hours"], errors="coerce")
                self.assertTrue(np.isfinite(y).all())
                self.assertTrue(((y > 0) & (y < 2160)).all())
                pay = pd.to_datetime(df_rg["pay_time"])
                issue = pd.to_datetime(df_rg["issue_time"])
                sign = pd.to_datetime(df_rg["sign_time"])
                self.assertTrue(pay.notna().all() and issue.notna().all() and sign.notna().all())
                self.assertTrue((issue >= pay).all())
            self.assertEqual(len(train_pkgs), fx.EXPECTED_TRAIN_ROW_COUNT)

            pf_test = pq.ParquetFile(proc / "test.parquet")
            test_pkgs: set[str] = set()
            for rg_idx in range(pf_test.num_row_groups):
                tbl_t = pf_test.read_row_group(rg_idx, columns=["pkg_no", "pay_time", "issue_time"])
                df_t = tbl_t.to_pandas()
                self.assertTrue(df_t["pkg_no"].notna().all())
                self.assertTrue(df_t["pkg_no"].astype(str).str.match(fx.PKG_NO_REGEX).all())
                test_pkgs.update(df_t["pkg_no"].astype(str).tolist())
                pay_t = pd.to_datetime(df_t["pay_time"])
                issue_t = pd.to_datetime(df_t["issue_time"])
                self.assertTrue(pay_t.notna().all() and issue_t.notna().all())
                self.assertTrue((issue_t >= pay_t).all())
            self.assertEqual(len(test_pkgs), fx.EXPECTED_TEST_ROW_COUNT)
            return

        core_df = fx.read_table_auto(
            proc / "train_core.parquet",
            columns=["pkg_no", "pay_time", "issue_time", "sign_time", "y_total_hours"],
            max_rows=50_000,
        )
        test_df = fx.read_table_auto(
            proc / "test.parquet",
            columns=["pkg_no", "pay_time", "issue_time"],
            max_rows=50_000,
        )
        self.assertTrue(core_df["pkg_no"].notna().all())
        self.assertEqual(core_df["pkg_no"].nunique(), len(core_df))
        self.assertTrue(test_df["pkg_no"].notna().all())
        self.assertEqual(test_df["pkg_no"].nunique(), len(test_df))
        self.assertTrue(core_df["pkg_no"].astype(str).str.match(fx.PKG_NO_REGEX).all())
        self.assertTrue(test_df["pkg_no"].astype(str).str.match(fx.PKG_NO_REGEX).all())

        y = pd.to_numeric(core_df["y_total_hours"], errors="coerce")
        self.assertTrue(np.isfinite(y).all())
        self.assertTrue(((y > 0) & (y < 2160)).all())

        pay = pd.to_datetime(core_df["pay_time"])
        issue = pd.to_datetime(core_df["issue_time"])
        sign = pd.to_datetime(core_df["sign_time"])
        self.assertTrue(pay.notna().all() and issue.notna().all() and sign.notna().all())
        self.assertTrue((issue >= pay).all())

    def test_t1_f1_05_nullable_semantics_preserved(self):
        ctx = fx.get_context()
        proc = ctx.target_root / "data" / "processed"
        cat_maps_path = proc / "category_maps.json"
        cat_maps = json.loads(cat_maps_path.read_text(encoding="utf-8")) if cat_maps_path.exists() else {}
        missing_id = int(cat_maps.get("special_ids", {}).get("<MISSING>", 1))

        core_df = fx.read_table_auto(
            proc / "train_core.parquet",
            columns=["combine_type", "route_cat", "send_country_nm"],
            max_rows=20_000,
        )
        for col in ("combine_type", "route_cat", "send_country_nm"):
            if pd.api.types.is_integer_dtype(core_df[col]):
                self.assertTrue(core_df[col].notna().all(), f"Unexpected NaN in int32 encoded {col}")
                self.assertTrue((core_df[col] >= 0).all(), f"Negative ID in {col}")
                col_missing_id = int(cat_maps.get("columns", {}).get(col, {}).get("<MISSING>", missing_id))
                self.assertTrue((core_df[col] == col_missing_id).any(), f"Expected MISSING_ID ({col_missing_id}) in {col}")
                rev = cat_maps.get("reverse_columns", {}).get(col, {})
                for raw_label in rev.values():
                    self.assertNotEqual(str(raw_label).lower(), "nan", f"'nan' label found in {col} map")
                    self.assertNotEqual(str(raw_label), "", f"Empty label found in {col} map")
            else:
                self.assertTrue(core_df[col].isna().any(), f"Expected nulls in {col}")
                non_null = core_df[col].dropna().astype(str)
                self.assertFalse((non_null.str.lower() == "nan").any(), f"'nan' string found in {col}")
                self.assertFalse((non_null == "").any(), f"Empty string found in {col}")

        st_df = fx.read_table_auto(
            proc / "train_stages.parquet",
            columns=list(fx.ALL_NULL_STAGE_COLS),
            max_rows=5_000,
        )
        for col in fx.ALL_NULL_STAGE_COLS:
            self.assertTrue(st_df[col].isna().all(), f"Expected all-null stage column {col}")


# ---------------------------------------------------------------------------
# F2: Official Scoring & Format Oracle (5 tests)
# ---------------------------------------------------------------------------

class TestT1F2OfficialScoringOracle(unittest.TestCase):
    TIER = 1
    FEATURE = "F2"

    def test_t1_f2_01_matches_official_score_py(self):
        oracle = fx.F4ZipOracle()
        official_score, _ = oracle.load_official_scorer()
        metrics_mod = fx.import_target_src("src.metrics")
        rng = np.random.default_rng(101)
        n = 400
        g = np.repeat(fx.CARRIERS_8, n // 8)
        y = rng.uniform(50.0, 350.0, size=n)
        T = y + rng.normal(25.0, 40.0, size=n)
        T = np.maximum(T, 5.0)
        truth_df = pd.DataFrame({
            "pkg_no": [f"PKG_{i:012X}" for i in range(n)],
            "lgs_company_nm": g,
            "y_total_hours": y,
        })
        pred_df = pd.DataFrame({"pkg_no": truth_df["pkg_no"], "pred_hours": T})
        ref = official_score(g, y, T)
        with fx.e2e_temp_dir("t1f2_") as tmp:
            got = _safe_eval_predictions(metrics_mod, truth_df, pred_df, "t1_f2_01", "oracle check", tmp)
        for k in ("ME", "pen_ontime", "pen_severe", "B", "A"):
            self.assertAlmostEqual(float(got[k]), float(ref[k]), places=10)

    def test_t1_f2_02_perfect_prediction_zero_score(self):
        oracle = fx.F4ZipOracle()
        official_score, _ = oracle.load_official_scorer()
        metrics_mod = fx.import_target_src("src.metrics")
        g = np.repeat(fx.CARRIERS_8, 10)
        y = np.linspace(40.0, 280.0, 80)
        truth_df = pd.DataFrame({"pkg_no": [f"PKG_{i:012X}" for i in range(80)], "lgs_company_nm": g, "y_total_hours": y})
        pred_df = pd.DataFrame({"pkg_no": truth_df["pkg_no"], "pred_hours": y})
        ref = official_score(g, y, y)
        with fx.e2e_temp_dir("t1f2_") as tmp:
            got = _safe_eval_predictions(metrics_mod, truth_df, pred_df, "t1_f2_02", "perfect", tmp)
        for k in ("ME", "pen_ontime", "pen_severe", "B", "A"):
            self.assertAlmostEqual(float(ref[k]), 0.0, places=12)
            self.assertAlmostEqual(float(got[k]), 0.0, places=12)

    def test_t1_f2_03_strict_vs_standard_identity(self):
        oracle = fx.F4ZipOracle()
        official_score, _ = oracle.load_official_scorer()
        rng = np.random.default_rng(202)
        for _ in range(5):
            g = np.repeat(fx.CARRIERS_8, 50)
            y = rng.exponential(120.0, size=400) + 20.0
            T = rng.uniform(50.0, 260.0, size=400)
            res = official_score(g, y, T)
            self.assertAlmostEqual(res["B"], res["ME"] + res["pen_ontime"], places=10)
            self.assertAlmostEqual(res["A"], res["B"] + res["pen_severe"], places=10)
            self.assertGreaterEqual(res["A"], res["B"])

    def test_t1_f2_04_unweighted_carrier_penalty(self):
        oracle = fx.F4ZipOracle()
        official_score, _ = oracle.load_official_scorer()
        # 100 rows in LSP_0008 (1% deficit -> 89% on-time) vs 1000 rows in LSP_0006 (100% on-time)
        g_tiny = np.array(["LSP_0008"] * 100 + ["LSP_0006"] * 1000)
        y_tiny = np.full(1100, 100.0)
        T_tiny = np.full(1100, 100.0)
        T_tiny[:11] = 99.0  # 11/100 = 11% late -> r=0.89 -> deficit 1% -> pen=5.0
        res_tiny = official_score(g_tiny, y_tiny, T_tiny)

        g_mega = np.array(["LSP_0008"] * 100 + ["LSP_0006"] * 1000)
        y_mega = np.full(1100, 100.0)
        T_mega = np.full(1100, 100.0)
        T_mega[100:210] = 99.0  # 110/1000 = 11% late -> r=0.89 -> deficit 1% -> pen=5.0
        res_mega = official_score(g_mega, y_mega, T_mega)

        self.assertAlmostEqual(res_tiny["pen_ontime"], 5.0, places=8)
        self.assertAlmostEqual(res_mega["pen_ontime"], 5.0, places=8)

    def test_t1_f2_05_per_carrier_diagnostics_and_format(self):
        metrics_mod = fx.import_target_src("src.metrics")
        g = np.repeat(fx.CARRIERS_8, 25)
        y = np.full(200, 150.0)
        T = np.full(200, 155.0)
        truth_df = pd.DataFrame({"pkg_no": [f"PKG_{i:012X}" for i in range(200)], "lgs_company_nm": g, "y_total_hours": y})
        pred_df = pd.DataFrame({"pkg_no": truth_df["pkg_no"], "pred_hours": T})
        with fx.e2e_temp_dir("t1f2_") as tmp:
            got = _safe_eval_predictions(metrics_mod, truth_df, pred_df, "t1_f2_05", "carrier diag", tmp)
        self.assertIn("per_carrier_df", got)
        pc = fx.to_pandas_df(got["per_carrier_df"])
        self.assertEqual(set(pc["lgs_company_nm"]), fx.CARRIERS_8_SET)


# ---------------------------------------------------------------------------
# F3: Anti-Leakage Temporal CV Split (5 tests)
# ---------------------------------------------------------------------------

class TestT1F3AntiLeakageTemporalCV(unittest.TestCase):
    TIER = 1
    FEATURE = "F3"

    def test_t1_f3_01_multi_cutoff_splits_defined(self):
        cv_split = fx.import_target_src("src.cv_split")
        splits = cv_split.get_temporal_splits()
        self.assertGreaterEqual(len(splits), 2, "Expected multi-cutoff temporal splits (>=2)")
        for sp in splits:
            t_cut = pd.Timestamp(sp["t_cut"] if isinstance(sp, dict) else sp.t_cut)
            val_start = pd.Timestamp(sp["val_start"] if isinstance(sp, dict) else sp.val_start)
            val_end = pd.Timestamp(sp["val_end"] if isinstance(sp, dict) else sp.val_end)
            self.assertLessEqual(t_cut, val_start)
            self.assertLess(val_start, val_end)

    def test_t1_f3_02_train_strictly_sign_time_lt_tcut(self):
        cv_split = fx.import_target_src("src.cv_split")
        train_core, _, _ = fx.generate_synthetic_raw_frames(n_train=600, n_test=50, seed=11)
        t_cut = pd.Timestamp("2026-09-03 00:00:00")
        filtered = fx.to_pandas_df(cv_split.filter_train_by_cutoff(train_core, t_cut))
        self.assertGreater(len(filtered), 0)
        self.assertTrue((pd.to_datetime(filtered["sign_time"]) < t_cut).all())

    def test_t1_f3_03_val_retains_uncensored_truth(self):
        cv_split = fx.import_target_src("src.cv_split")
        train_core, _, _ = fx.generate_synthetic_raw_frames(n_train=600, n_test=50, seed=12)
        val_start = pd.Timestamp("2026-09-03 00:00:00")
        val_end = pd.Timestamp("2026-09-12 00:00:00")
        # Force a slow package inside val window with sign_time well after val_end
        train_core.loc[0, "pay_time"] = pd.Timestamp("2026-09-05 12:00:00")
        train_core.loc[0, "sign_time"] = pd.Timestamp("2026-10-15 12:00:00")
        train_core.loc[0, "y_total_hours"] = 960.0
        val_df = fx.to_pandas_df(cv_split.get_val_slice(train_core, val_start, val_end))
        self.assertIn(train_core.loc[0, "pkg_no"], set(val_df["pkg_no"]))
        expected_n = int(((pd.to_datetime(train_core["pay_time"]) >= val_start) & (pd.to_datetime(train_core["pay_time"]) < val_end)).sum())
        self.assertEqual(len(val_df), expected_n)

    def test_t1_f3_04_train_val_disjoint_pkg_no(self):
        cv_split = fx.import_target_src("src.cv_split")
        train_core, _, _ = fx.generate_synthetic_raw_frames(n_train=800, n_test=50, seed=13)
        t_cut = pd.Timestamp("2026-09-03 00:00:00")
        val_start = pd.Timestamp("2026-09-03 00:00:00")
        val_end = pd.Timestamp("2026-09-12 00:00:00")
        tr = fx.to_pandas_df(cv_split.filter_train_by_cutoff(train_core, t_cut))
        val = fx.to_pandas_df(cv_split.get_val_slice(train_core, val_start, val_end))
        self.assertTrue(set(tr["pkg_no"]).isdisjoint(set(val["pkg_no"])))

    def test_t1_f3_05_all_eight_carriers_present(self):
        cv_split = fx.import_target_src("src.cv_split")
        train_core, _, _ = fx.generate_synthetic_raw_frames(n_train=1200, n_test=50, seed=14)
        t_cut = pd.Timestamp("2026-09-05 00:00:00")
        val_start = pd.Timestamp("2026-09-05 00:00:00")
        val_end = pd.Timestamp("2026-09-14 00:00:00")
        tr = fx.to_pandas_df(cv_split.filter_train_by_cutoff(train_core, t_cut))
        val = fx.to_pandas_df(cv_split.get_val_slice(train_core, val_start, val_end))
        self.assertEqual(set(tr["lgs_company_nm"]), fx.CARRIERS_8_SET)
        self.assertEqual(set(val["lgs_company_nm"]), fx.CARRIERS_8_SET)


# ---------------------------------------------------------------------------
# F4: Decision-Time & Anomaly Features (5 tests)
# ---------------------------------------------------------------------------

class TestT1F4DecisionTimeFeatures(unittest.TestCase):
    TIER = 1
    FEATURE = "F4"

    def test_t1_f4_01_fold_feature_shapes_and_finiteness(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=600, n_test=60, seed=21)
        sp = _make_fold_spec(cv_split)
        with fx.e2e_temp_dir("t1f4_") as tmp:
            (X_tr, y_tr, w_tr, meta_tr), (X_val, y_val, meta_val) = fx.call_build_fold_datasets(
                features, sp, tmp, core, stages, cfg
            )
        self.assertEqual(len(X_tr), len(y_tr))
        self.assertEqual(len(X_tr), len(w_tr))
        self.assertEqual(len(X_tr), len(meta_tr))
        self.assertEqual(len(X_val), len(y_val))
        self.assertEqual(len(X_val), len(meta_val))
        num_tr = X_tr.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        num_val = X_val.select_dtypes(include=[np.number]).to_numpy(dtype=float)
        self.assertTrue(np.isfinite(num_tr).all())
        self.assertTrue(np.isfinite(num_val).all())

    def test_t1_f4_02_issue_minus_pay_and_calendar(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=500, n_test=50, seed=22)
        sp = _make_fold_spec(cv_split)
        with fx.e2e_temp_dir("t1f4_") as tmp:
            (X_tr, _, _, _), (X_val, _, _) = fx.call_build_fold_datasets(features, sp, tmp, core, stages, cfg)
        self.assertGreater(X_tr.shape[1], 3)
        self.assertEqual(list(X_tr.columns), list(X_val.columns))
        self.assertNotIn("sign_time", X_val.columns)
        self.assertNotIn("y_total_hours", X_val.columns)

    def test_t1_f4_03_nullable_metadata_handling(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=500, n_test=50, seed=23)
        for col in fx.NULLABLE_DECISION_COLS:
            core[col] = None
        sp = _make_fold_spec(cv_split)
        with fx.e2e_temp_dir("t1f4_") as tmp:
            (X_tr, _, _, _), (X_val, _, _) = fx.call_build_fold_datasets(features, sp, tmp, core, stages, cfg)
        self.assertTrue(np.isfinite(X_tr.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())
        self.assertTrue(np.isfinite(X_val.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())

    def test_t1_f4_04_aug31_anomaly_graceful(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=700, n_test=50, seed=24)
        # Ensure validation includes 2026-08-31 anomaly day
        sp = _make_fold_spec(cv_split, "2026-08-30 00:00:00", "2026-08-30 00:00:00", "2026-09-04 00:00:00")
        with fx.e2e_temp_dir("t1f4_") as tmp:
            (X_tr, _, _, _), (X_val, _, _) = fx.call_build_fold_datasets(features, sp, tmp, core, stages, cfg)
        self.assertGreater(len(X_val), 0)
        self.assertTrue(np.isfinite(X_val.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())

    def test_t1_f4_05_causal_congestion_no_future_peek(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=600, n_test=50, seed=25)
        sp = _make_fold_spec(cv_split, "2026-09-05 00:00:00", "2026-09-05 00:00:00", "2026-09-12 00:00:00")
        val_start = pd.Timestamp(fx.sp_get(sp, "val_start"))
        val_end = pd.Timestamp(fx.sp_get(sp, "val_end"))
        # Pick earliest val row and mutate/add/remove future val rows (> earliest_pay + 2h)
        val_mask = (pd.to_datetime(core["pay_time"]) >= val_start) & (pd.to_datetime(core["pay_time"]) < val_end)
        val_indices = core.index[val_mask].tolist()
        earliest_idx = min(val_indices, key=lambda idx: core.loc[idx, "pay_time"])
        earliest_pkg = core.loc[earliest_idx, "pkg_no"]
        earliest_pay = pd.Timestamp(core.loc[earliest_idx, "pay_time"])

        core_mut = core.copy()
        stages_mut = stages.copy()
        future_val_mask = val_mask & (pd.to_datetime(core_mut["pay_time"]) > earliest_pay + pd.Timedelta(hours=2))
        core_mut.loc[future_val_mask, "weight"] = 999999.0
        core_mut.loc[future_val_mask, "pkg_goods_cnt"] = 250

        # Add extra future validation rows on the same calendar day (+3h) to catch count-lookahead
        same_day_future_ts = min(
            earliest_pay + pd.Timedelta(hours=3),
            earliest_pay.floor("D") + pd.Timedelta(hours=23, minutes=50),
        )
        if same_day_future_ts <= earliest_pay + pd.Timedelta(hours=2):
            same_day_future_ts = earliest_pay + pd.Timedelta(hours=3)
        n_extra = 12
        extra_core = core.iloc[:n_extra].copy().reset_index(drop=True)
        extra_stages = stages.iloc[:n_extra].copy().reset_index(drop=True)
        extra_core["pkg_no"] = [f"PKG_E4F50000{i:04X}" for i in range(n_extra)]
        extra_core["pay_time"] = same_day_future_ts
        extra_core["issue_time"] = same_day_future_ts + pd.Timedelta(minutes=15)
        extra_core["sign_time"] = val_end + pd.Timedelta(days=5)
        extra_core["y_total_hours"] = 240.0
        extra_stages["pkg_no"] = extra_core["pkg_no"]
        extra_stages["pay_time"] = extra_core["pay_time"]
        extra_stages["sign_time"] = extra_core["sign_time"]

        core_mut = pd.concat([core_mut, extra_core], ignore_index=True)
        stages_mut = pd.concat([stages_mut, extra_stages], ignore_index=True)

        with fx.e2e_temp_dir("t1f4_a_") as tmp1, fx.e2e_temp_dir("t1f4_b_") as tmp2:
            (_, _, _, _), (X_val1, _, m1) = fx.call_build_fold_datasets(features, sp, tmp1, core, stages, cfg)
            (_, _, _, _), (X_val2, _, m2) = fx.call_build_fold_datasets(features, sp, tmp2, core_mut, stages_mut, cfg)

        r1 = X_val1.loc[m1["pkg_no"] == earliest_pkg].reset_index(drop=True)
        r2 = X_val2.loc[m2["pkg_no"] == earliest_pkg].reset_index(drop=True)
        pd.testing.assert_frame_equal(r1, r2)


# ---------------------------------------------------------------------------
# F5: Unseen Encoding & Hierarchy Fallbacks (5 tests)
# ---------------------------------------------------------------------------

class TestT1F5UnseenEncodingFallbacks(unittest.TestCase):
    TIER = 1
    FEATURE = "F5"

    def _run_unseen_val(self, mutator):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=600, n_test=50, seed=31)
        sp = _make_fold_spec(cv_split)
        val_start = pd.Timestamp(fx.sp_get(sp, "val_start"))
        val_end = pd.Timestamp(fx.sp_get(sp, "val_end"))
        val_mask = (pd.to_datetime(core["pay_time"]) >= val_start) & (pd.to_datetime(core["pay_time"]) < val_end)
        mutator(core, val_mask)
        with fx.e2e_temp_dir("t1f5_") as tmp:
            (_, _, _, _), (X_val, _, meta_val) = fx.call_build_fold_datasets(features, sp, tmp, core, stages, cfg)
        return X_val, meta_val

    def test_t1_f5_01_unk_bucket_exists_no_keyerror(self):
        def _mut(core, val_mask):
            core.loc[val_mask, "shpp_chnl"] = "CH_BRAND_NEW"
            core.loc[val_mask, "shpp_city_nm"] = "CT_BRAND_NEW"
            core.loc[val_mask, "shpp_post_no"] = "PS_BRAND_NEW"
        X_val, _ = self._run_unseen_val(_mut)
        self.assertGreater(len(X_val), 0)
        self.assertTrue(np.isfinite(X_val.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())

    def test_t1_f5_02_unseen_channels_ch0051_ch0032(self):
        def _mut(core, val_mask):
            idx1 = core.index[val_mask & (core["lgs_company_nm"] == "LSP_0001")][:5]
            idx5 = core.index[val_mask & (core["lgs_company_nm"] == "LSP_0005")][:3]
            core.loc[idx1, "shpp_chnl"] = "CH_0051"
            core.loc[idx5, "shpp_chnl"] = "CH_0032"
        X_val, _ = self._run_unseen_val(_mut)
        self.assertTrue(np.isfinite(X_val.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())

    def test_t1_f5_03_unseen_city_falls_back_to_province(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=600, n_test=50, seed=31)
        sp = _make_fold_spec(cv_split)
        t_cut = pd.Timestamp(fx.sp_get(sp, "t_cut"))
        val_start = pd.Timestamp(fx.sp_get(sp, "val_start"))
        val_end = pd.Timestamp(fx.sp_get(sp, "val_end"))

        # Differentiate PV_0001 vs PV_0002 in pre-cutoff train so province-level fallback differs
        pre_mask = pd.to_datetime(core["sign_time"]) < t_cut
        core.loc[pre_mask & (core["shpp_prvn_nm"] == "PV_0001"), "y_total_hours"] = 75.0
        core.loc[pre_mask & (core["shpp_prvn_nm"] == "PV_0002"), "y_total_hours"] = 310.0

        val_mask = (pd.to_datetime(core["pay_time"]) >= val_start) & (pd.to_datetime(core["pay_time"]) < val_end)
        val_idx = core.index[val_mask].tolist()
        self.assertGreaterEqual(len(val_idx), 2)
        i1, i2 = val_idx[0], val_idx[1]
        # Make two val rows identical except province (PV_0001 vs PV_0002) and unseen city names
        for col in core.columns:
            if col not in {"pkg_no", "shpp_prvn_nm", "shpp_city_nm"}:
                core.loc[i2, col] = core.loc[i1, col]
        core.loc[i1, "shpp_prvn_nm"] = "PV_0001"
        core.loc[i1, "shpp_city_nm"] = "CT_UNSEEN_PV1"
        core.loc[i2, "shpp_prvn_nm"] = "PV_0002"
        core.loc[i2, "shpp_city_nm"] = "CT_UNSEEN_PV2"
        p1, p2 = str(core.loc[i1, "pkg_no"]), str(core.loc[i2, "pkg_no"])

        with fx.e2e_temp_dir("t1f5_pv_") as tmp:
            (_, _, _, _), (X_val, _, meta_val) = fx.call_build_fold_datasets(features, sp, tmp, core, stages, cfg)
        self.assertTrue(np.isfinite(X_val.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())
        r1 = X_val.loc[meta_val["pkg_no"].astype(str) == p1].select_dtypes(include=[np.number]).to_numpy(dtype=float)
        r2 = X_val.loc[meta_val["pkg_no"].astype(str) == p2].select_dtypes(include=[np.number]).to_numpy(dtype=float)
        self.assertEqual(len(r1), 1)
        self.assertEqual(len(r2), 1)
        self.assertFalse(
            np.allclose(r1, r2, atol=1e-6),
            "Unseen cities in distinct provinces (PV_0001 vs PV_0002) produced identical fallback features",
        )

    def test_t1_f5_04_unseen_postcode_no_crash(self):
        def _mut(core, val_mask):
            n_val = int(val_mask.sum())
            core.loc[val_mask, "shpp_post_no"] = [f"PS_UNSEEN_{i:06d}" for i in range(n_val)]
        X_val, _ = self._run_unseen_val(_mut)
        self.assertTrue(np.isfinite(X_val.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())

    def test_t1_f5_05_smoothed_encoding_shrinkage(self):
        def _mut(core, val_mask):
            core.loc[val_mask, "shpp_chnl"] = "CH_0051"
            core.loc[val_mask, "shpp_city_nm"] = "CT_UNSEEN_1"
        X_val, _ = self._run_unseen_val(_mut)

        def _is_te_col(col_name: str) -> bool:
            cl = str(col_name).lower()
            if any(excl in cl for excl in ("route", "date", "rate", "diff", "delta", "ratio", "zscore")):
                return False
            return (
                cl.endswith("_te")
                or "_te_" in cl
                or cl.startswith("te_")
                or cl.endswith("_prior")
                or "_prior_" in cl
                or cl.startswith("prior_")
                or "target_enc" in cl
            )

        te_cols = [c for c in X_val.columns if _is_te_col(str(c))]
        if te_cols:
            vals = X_val[te_cols].to_numpy(dtype=float)
            self.assertTrue(np.isfinite(vals).all())
            self.assertTrue(((vals >= 0.0) & (vals < 2160.0)).all())


# ---------------------------------------------------------------------------
# F6: Causal Historical Stage Aggregates (5 tests)
# ---------------------------------------------------------------------------

class TestT1F6CausalStageAggregates(unittest.TestCase):
    TIER = 1
    FEATURE = "F6"

    def test_t1_f6_01_zero_raw_stage_cols_in_X(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=500, n_test=50, seed=41)
        sp = _make_fold_spec(cv_split)
        with fx.e2e_temp_dir("t1f6_") as tmp:
            (X_tr, _, _, _), (X_val, _, _) = fx.call_build_fold_datasets(features, sp, tmp, core, stages, cfg)
        forbidden = set(fx.STAGE_43_COLS) | {"y_total_hours"}
        self.assertTrue(set(X_tr.columns).isdisjoint(forbidden))
        self.assertTrue(set(X_val.columns).isdisjoint(forbidden))

    def test_t1_f6_02_aggregates_strictly_lt_tcut(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=600, n_test=50, seed=42)
        sp = _make_fold_spec(cv_split)
        t_cut = pd.Timestamp(fx.sp_get(sp, "t_cut"))
        stages_mut = stages.copy()
        post_cut_mask = pd.to_datetime(stages_mut["sign_time"]) >= t_cut
        stages_mut.loc[post_cut_mask, "pack_time"] = pd.Timestamp("2026-12-31 00:00:00")
        with fx.e2e_temp_dir("t1f6_a_") as t1, fx.e2e_temp_dir("t1f6_b_") as t2:
            (_, _, _, _), (X_val1, _, _) = fx.call_build_fold_datasets(features, sp, t1, core, stages, cfg)
            (_, _, _, _), (X_val2, _, _) = fx.call_build_fold_datasets(features, sp, t2, core, stages_mut, cfg)
        pd.testing.assert_frame_equal(X_val1, X_val2)

    def test_t1_f6_03_null_stage_not_zero_duration(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=500, n_test=30, seed=43)
        lsp1_pkgs = set(core.loc[core["lgs_company_nm"] == "LSP_0001", "pkg_no"])
        stages.loc[stages["pkg_no"].isin(lsp1_pkgs), "pack_time"] = pd.NaT

        stage_stats = fx.import_target_src("src.stage_stats")
        if hasattr(stage_stats, "compute_causal_stage_stats"):
            res = stage_stats.compute_causal_stage_stats(core, stages, pd.Timestamp("2026-09-10 00:00:00"))
            if isinstance(res, dict) and "carrier_stats" in res:
                cs = fx.to_pandas_df(res["carrier_stats"])
                row = cs.loc[cs["lgs_company_nm"] == "LSP_0001"]
                if len(row) and "hist_stage_pack_mean" in row.columns:
                    self.assertGreater(float(row["hist_stage_pack_mean"].iloc[0]), 0.0)
        sp = _make_fold_spec(cv_split)
        with fx.e2e_temp_dir("t1f6_null_") as tmp:
            (X_tr, _, _, _), (X_val, _, _) = fx.call_build_fold_datasets(features, sp, tmp, core, stages, cfg)
        self.assertTrue(np.isfinite(X_tr.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())
        self.assertTrue(np.isfinite(X_val.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())

    def test_t1_f6_04_inversion_safe_stage_stats(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=500, n_test=30, seed=44)
        stages["pack_time"] = pd.to_datetime(core["issue_time"]) - pd.Timedelta(hours=12)

        stage_stats = fx.import_target_src("src.stage_stats")
        if hasattr(stage_stats, "compute_causal_stage_stats"):
            res = stage_stats.compute_causal_stage_stats(core, stages, pd.Timestamp("2026-09-10 00:00:00"))
            if isinstance(res, dict) and "carrier_stats" in res:
                cs = fx.to_pandas_df(res["carrier_stats"])
                num_df = cs.select_dtypes(include=[np.number])
                self.assertTrue(np.isfinite(num_df.to_numpy(dtype=float)).all())
                for col in num_df.columns:
                    if fx.is_nonnegative_stage_stat_col(str(col)):
                        self.assertTrue((num_df[col].to_numpy(dtype=float) >= 0.0).all(), f"Negative {col} in carrier_stats")
        sp = _make_fold_spec(cv_split)
        with fx.e2e_temp_dir("t1f6_inv_") as tmp:
            (X_tr, _, _, _), (X_val, _, _) = fx.call_build_fold_datasets(features, sp, tmp, core, stages, cfg)
        self.assertTrue(np.isfinite(X_tr.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())
        self.assertTrue(np.isfinite(X_val.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())

    def test_t1_f6_05_train_val_schema_parity(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=500, n_test=50, seed=45)
        sp = _make_fold_spec(cv_split)
        with fx.e2e_temp_dir("t1f6_") as tmp:
            (X_tr, _, _, _), (X_val, _, _) = fx.call_build_fold_datasets(features, sp, tmp, core, stages, cfg)
        self.assertEqual(list(X_tr.columns), list(X_val.columns))
        self.assertEqual(list(X_tr.dtypes), list(X_val.dtypes))


# ---------------------------------------------------------------------------
# F7: Right-Censoring Compensation (5 tests)
# ---------------------------------------------------------------------------

class TestT1F7RightCensoringCompensation(unittest.TestCase):
    TIER = 1
    FEATURE = "F7"

    def test_t1_f7_01_weights_positive_finite(self):
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=400, n_test=20, seed=51)
        t_cut = pd.Timestamp("2026-09-10 00:00:00")
        tr = core.loc[pd.to_datetime(core["sign_time"]) < t_cut].copy()
        w = _get_ipcw_weights_adapter(tr, t_cut, stages)
        self.assertEqual(len(w), len(tr))
        self.assertTrue(np.isfinite(w).all())
        self.assertTrue((w > 0.0).all())

    def test_t1_f7_02_late_cohort_higher_ipcw(self):
        t_cut = pd.Timestamp("2026-09-15 00:00:00")
        df = pd.DataFrame({
            "pkg_no": ["PKG_000000000001", "PKG_000000000002"],
            "lgs_company_nm": ["LSP_0006", "LSP_0006"],
            "pay_time": [pd.Timestamp("2026-08-05 00:00:00"), pd.Timestamp("2026-09-13 00:00:00")],
            "issue_time": [pd.Timestamp("2026-08-05 00:10:00"), pd.Timestamp("2026-09-13 00:10:00")],
            "sign_time": [pd.Timestamp("2026-08-12 00:00:00"), pd.Timestamp("2026-09-14 12:00:00")],
            "y_total_hours": [168.0, 36.0],
        })
        w = _get_ipcw_weights_adapter(df, t_cut)
        self.assertGreaterEqual(w[1], w[0])

    def test_t1_f7_03_full_train_regime_stable(self):
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=300, n_test=20, seed=53)
        t_cut = pd.Timestamp("2026-12-31 00:00:00")
        w = _get_ipcw_weights_adapter(core, t_cut, stages)
        self.assertTrue(np.isfinite(w).all())
        self.assertTrue((w > 0.0).all())

    def test_t1_f7_04_weights_bounded_no_explosion(self):
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=400, n_test=20, seed=54)
        t_cut = pd.Timestamp("2026-09-10 00:00:00")
        tr = core.loc[pd.to_datetime(core["sign_time"]) < t_cut].copy()
        w = _get_ipcw_weights_adapter(tr, t_cut, stages)
        self.assertLessEqual(float(w.max() / max(w.min(), 1e-12)), 100.0)

    def test_t1_f7_05_early_uncensored_near_unit_weight(self):
        t_cut = pd.Timestamp("2026-09-20 00:00:00")
        df = pd.DataFrame({
            "pkg_no": ["PKG_000000000001"],
            "lgs_company_nm": ["LSP_0006"],
            "pay_time": [pd.Timestamp("2026-08-01 00:00:00")],
            "issue_time": [pd.Timestamp("2026-08-01 00:10:00")],
            "sign_time": [pd.Timestamp("2026-08-08 00:00:00")],
            "y_total_hours": [168.0],
        })
        w = _get_ipcw_weights_adapter(df, t_cut)
        self.assertAlmostEqual(float(w[0]), 1.0, delta=0.15)


# ---------------------------------------------------------------------------
# F8: Pipeline CLI Entry Points (5 tests)
# ---------------------------------------------------------------------------

class TestT1F8PipelineCLIs(unittest.TestCase):
    TIER = 1
    FEATURE = "F8"

    def test_t1_f8_01_data_prep_cli_help(self):
        proc = fx.run_cli(["-m", "src.data_prep", "--help"])
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_t1_f8_02_run_baseline_cli_help(self):
        proc = fx.run_cli(["-m", "src.run_baseline", "--help"])
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_t1_f8_03_train_pipeline_cli_help(self):
        proc = fx.run_cli(["-m", "src.train_pipeline", "--help"])
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_t1_f8_04_predict_test_cli_help(self):
        proc = fx.run_cli(["-m", "src.predict_test", "--help"])
        self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_t1_f8_05_config_paths_on_W_not_C(self):
        cfg = fx.import_target_src("src.config")
        ctx = fx.get_context()
        for attr in ("DATA_DIR", "OUTPUTS_DIR", "EXPERIMENTS_DIR", "REPORT_DIR", "TMP_DIR"):
            if hasattr(cfg, attr):
                p = Path(getattr(cfg, attr)).resolve()
                self.assertTrue(
                    str(p).lower().startswith("w:\\") or str(ctx.target_root).lower() in str(p).lower(),
                    f"src.config.{attr}={p} must live on W:\\ under target workspace",
                )
        cache_dirs = getattr(cfg, "CACHE_DIRS", None)
        if isinstance(cache_dirs, dict):
            for cname, cpath in cache_dirs.items():
                p = Path(cpath).resolve()
                self.assertTrue(
                    str(p).lower().startswith("w:\\") or str(ctx.target_root).lower() in str(p).lower(),
                    f"src.config.CACHE_DIRS[{cname!r}]={p} must live on W:\\ under target workspace",
                )


# ---------------------------------------------------------------------------
# F9: Calibrated CDF & Carrier Optimizer (5 tests)
# ---------------------------------------------------------------------------

class TestT1F9CalibratedCDFOptimizer(unittest.TestCase):
    TIER = 1
    FEATURE = "F9"

    @staticmethod
    def _synth_prob_problem(seed: int = 90, n_oof: int = 800, n_tgt: int = 800):
        rng = np.random.default_rng(seed)
        taus = np.array([0.05, 0.10, 0.25, 0.50, 0.70, 0.85, 0.90, 0.95, 0.97, 0.99])
        carriers = np.repeat(fx.CARRIERS_8, n_oof // 8)
        mu_map = {"LSP_0001": 128.0, "LSP_0002": 165.0, "LSP_0003": 152.0, "LSP_0004": 235.0,
                  "LSP_0005": 144.0, "LSP_0006": 175.0, "LSP_0007": 160.0, "LSP_0008": 190.0}
        sd_map = {"LSP_0001": 22.0, "LSP_0002": 28.0, "LSP_0003": 25.0, "LSP_0004": 65.0,
                  "LSP_0005": 26.0, "LSP_0006": 30.0, "LSP_0007": 27.0, "LSP_0008": 38.0}
        from scipy.stats import norm
        z = norm.ppf(taus)

        def _make_set(n):
            g = np.repeat(fx.CARRIERS_8, n // 8)
            mu = np.array([mu_map[c] for c in g]) + rng.normal(0.0, 5.0, size=n)
            sd = np.array([sd_map[c] for c in g])
            y = np.maximum(15.0, mu + rng.normal(0.0, 1.0, size=n) * sd)
            Q = np.maximum(10.0, mu[:, None] + sd[:, None] * z[None, :])
            meta = pd.DataFrame({"pkg_no": [f"PKG_{i:012X}" for i in range(n)], "lgs_company_nm": g})
            return {"Q": Q, "tau_grid": taus, "mu_hat": mu}, meta, y

        oof_cdf, oof_meta, y_oof = _make_set(n_oof)
        tgt_cdf, tgt_meta, y_tgt = _make_set(n_tgt)
        return oof_cdf, oof_meta, y_oof, tgt_cdf, tgt_meta, y_tgt

    def test_t1_f9_01_cdf_monotone_and_bounded(self):
        cal = fx.import_target_src("src.calibrate")
        cfg = fx.import_target_src("src.config")
        oof_cdf, oof_meta, y_oof, tgt_cdf, tgt_meta, _ = self._synth_prob_problem()
        ev = fx.make_cdf_evaluator(cal, oof_cdf["Q"][:50], oof_cdf["tau_grid"])
        t_grid = np.array([20.0, 80.0, 150.0, 250.0, 500.0])
        vals = np.column_stack([ev(np.full(50, t)) for t in t_grid])
        self.assertTrue(((vals >= 0.0) & (vals <= 1.0)).all())
        self.assertTrue((np.diff(vals, axis=1) >= -1e-12).all())
        # Also verify calibrate_and_optimize produces finite positive output
        T_check = fx.call_calibrate_and_optimize(
            cal, oof_cdf["Q"], oof_cdf["tau_grid"], oof_cdf["mu_hat"], oof_meta, y_oof,
            tgt_cdf["Q"], tgt_cdf["mu_hat"], tgt_meta, cfg,
        )
        self.assertTrue(np.isfinite(T_check).all() and (T_check > 0.0).all())

    def test_t1_f9_02_optimizer_positive_finite(self):
        cal = fx.import_target_src("src.calibrate")
        cfg = fx.import_target_src("src.config")
        oof_cdf, oof_meta, y_oof, tgt_cdf, tgt_meta, _ = self._synth_prob_problem()
        T_pred = fx.call_calibrate_and_optimize(
            cal, oof_cdf["Q"], oof_cdf["tau_grid"], oof_cdf["mu_hat"], oof_meta, y_oof,
            tgt_cdf["Q"], tgt_cdf["mu_hat"], tgt_meta, cfg,
        )
        self.assertEqual(len(T_pred), len(tgt_meta))
        self.assertTrue(np.isfinite(T_pred).all())
        self.assertTrue((T_pred > 0.0).all())

    def test_t1_f9_03_optimizer_meets_carrier_sla(self):
        cal = fx.import_target_src("src.calibrate")
        cfg = fx.import_target_src("src.config")
        oof_cdf, oof_meta, y_oof, tgt_cdf, tgt_meta, y_tgt = self._synth_prob_problem(n_oof=1600, n_tgt=1600)
        T_pred = fx.call_calibrate_and_optimize(
            cal, oof_cdf["Q"], oof_cdf["tau_grid"], oof_cdf["mu_hat"], oof_meta, y_oof,
            tgt_cdf["Q"], tgt_cdf["mu_hat"], tgt_meta, cfg,
        )
        for g in fx.CARRIERS_8:
            mask = (tgt_meta["lgs_company_nm"] == g).to_numpy()
            r_g = float((y_tgt[mask] <= T_pred[mask]).mean())
            s_g = float(((y_tgt[mask] - T_pred[mask]) > 24.0).mean())
            self.assertGreaterEqual(r_g, 0.88, f"Carrier {g} r_g too low: {r_g}")
            self.assertLessEqual(s_g, 0.05, f"Carrier {g} s_g too high: {s_g}")

    def test_t1_f9_04_optimizer_beats_naive_quantiles(self):
        oracle = fx.F4ZipOracle()
        score_fn, _ = oracle.load_official_scorer()
        cal = fx.import_target_src("src.calibrate")
        cfg = fx.import_target_src("src.config")
        oof_cdf, oof_meta, y_oof, tgt_cdf, tgt_meta, y_tgt = self._synth_prob_problem(n_oof=1600, n_tgt=1600)
        T_opt = fx.call_calibrate_and_optimize(
            cal, oof_cdf["Q"], oof_cdf["tau_grid"], oof_cdf["mu_hat"], oof_meta, y_oof,
            tgt_cdf["Q"], tgt_cdf["mu_hat"], tgt_meta, cfg,
        )
        g = tgt_meta["lgs_company_nm"].to_numpy()
        res_opt = score_fn(g, y_tgt, T_opt)
        res_mean = score_fn(g, y_tgt, tgt_cdf["mu_hat"])
        self.assertLess(res_opt["A"], res_mean["A"])

    def test_t1_f9_05_small_carrier_larger_safety_buffer(self):
        cal = fx.import_target_src("src.calibrate")
        cfg = fx.import_target_src("src.config")
        taus = np.array([0.05, 0.10, 0.50, 0.90, 0.97, 0.99])
        from scipy.stats import norm
        z = norm.ppf(taus)
        # Identical empirical N(160, 25) distribution; LSP_0008 has n=50 vs LSP_0006 n=750
        n8, n6 = 50, 750
        y8 = 160.0 + 25.0 * norm.ppf(np.linspace(0.005, 0.995, n8))
        y6 = 160.0 + 25.0 * norm.ppf(np.linspace(0.005, 0.995, n6))
        g_oof = np.array(["LSP_0008"] * n8 + ["LSP_0006"] * n6)
        y_oof = np.concatenate([y8, y6])
        Q_oof = np.repeat((160.0 + 25.0 * z)[None, :], n8 + n6, axis=0)
        oof_meta = pd.DataFrame({"pkg_no": [f"PKG_{i:012X}" for i in range(n8 + n6)], "lgs_company_nm": g_oof})
        tgt_meta = pd.DataFrame({"pkg_no": ["PKG_A00000000001", "PKG_A00000000002"], "lgs_company_nm": ["LSP_0008", "LSP_0006"]})
        Q_tgt = np.repeat((160.0 + 25.0 * z)[None, :], 2, axis=0)
        T_out = fx.call_calibrate_and_optimize(
            cal, Q_oof, taus, np.full(n8 + n6, 160.0), oof_meta, y_oof,
            Q_tgt, np.full(2, 160.0), tgt_meta, cfg,
        )
        self.assertGreaterEqual(T_out[0], T_out[1])


# ---------------------------------------------------------------------------
# F10: Final Submission CSV (5 tests)
# ---------------------------------------------------------------------------

class TestT1F10FinalSubmissionCSV(unittest.TestCase):
    TIER = 1
    FEATURE = "F10"

    def _sub_path(self) -> Path:
        return fx.get_context().target_root / "outputs" / "submission.csv"

    def test_t1_f10_01_submission_exists_nonempty(self):
        p = self._sub_path()
        self.assertTrue(p.exists(), f"Missing submission.csv: {p}")
        self.assertGreater(p.stat().st_size, 0)

    def test_t1_f10_02_exact_two_column_header(self):
        p = self._sub_path()
        self.assertTrue(p.exists(), f"Missing submission.csv: {p}")
        df_head = pd.read_csv(p, nrows=5)
        self.assertEqual(list(df_head.columns), ["pkg_no", "pred_hours"])

    def test_t1_f10_03_exact_911415_test_ids(self):
        p = self._sub_path()
        self.assertTrue(p.exists(), f"Missing submission.csv: {p}")
        sub_df = pd.read_csv(p, usecols=["pkg_no"], dtype={"pkg_no": str})
        self.assertEqual(len(sub_df), fx.EXPECTED_TEST_ROW_COUNT)
        self.assertFalse(sub_df["pkg_no"].duplicated().any())
        _, id_set = fx.F4ZipOracle().get_test_ids_and_carriers()
        self.assertEqual(set(sub_df["pkg_no"]), id_set)

    def test_t1_f10_04_all_pred_hours_finite_positive(self):
        p = self._sub_path()
        self.assertTrue(p.exists(), f"Missing submission.csv: {p}")
        sub_df = pd.read_csv(p)
        vals = pd.to_numeric(sub_df["pred_hours"], errors="coerce").to_numpy(dtype=float)
        self.assertTrue(np.isfinite(vals).all())
        self.assertTrue((vals > 0.0).all())

    def test_t1_f10_05_passes_tools_score_py_validation(self):
        p = self._sub_path()
        self.assertTrue(p.exists(), f"Missing submission.csv: {p}")
        sub_df = pd.read_csv(p, dtype={"pkg_no": str})
        ok, errs = fx.F4ZipOracle().validate_submission_oracle(sub_df)
        self.assertTrue(ok, f"Submission validation errors: {errs}")


# ---------------------------------------------------------------------------
# F11: Experiment Ledger & Convergence (5 tests)
# ---------------------------------------------------------------------------

class TestT1F11ExperimentLedger(unittest.TestCase):
    TIER = 1
    FEATURE = "F11"

    def _ledger_path(self) -> Path:
        return fx.get_context().target_root / "experiments" / "ledger.csv"

    def test_t1_f11_01_ledger_exists_nonempty(self):
        p = self._ledger_path()
        self.assertTrue(p.exists(), f"Missing ledger.csv: {p}")
        df = pd.read_csv(p)
        self.assertGreaterEqual(len(df), 2)

    def test_t1_f11_02_ledger_required_columns(self):
        p = self._ledger_path()
        self.assertTrue(p.exists(), f"Missing ledger.csv: {p}")
        df = pd.read_csv(p)
        for col in ("ME", "pen_ontime", "pen_severe", "B", "A"):
            self.assertIn(col, df.columns)
        has_id = any(c in df.columns for c in ("exp_id", "run_id", "model", "name", "stage"))
        self.assertTrue(has_id, f"Expected an experiment identifier column in {list(df.columns)}")

    def test_t1_f11_03_ledger_metric_consistency(self):
        p = self._ledger_path()
        self.assertTrue(p.exists(), f"Missing ledger.csv: {p}")
        df = pd.read_csv(p)
        ok, errs = fx.validate_ledger_df(df)
        self.assertTrue(ok, f"Ledger consistency failed: {errs}")

    def test_t1_f11_04_baseline_to_final_improvement(self):
        p = self._ledger_path()
        self.assertTrue(p.exists(), f"Missing ledger.csv: {p}")
        df = pd.read_csv(p)
        a = pd.to_numeric(df["A"], errors="coerce")
        self.assertLess(float(a.iloc[-1]), float(a.iloc[0]))

    def test_t1_f11_05_convergence_and_bounds_evidence(self):
        ctx = fx.get_context()
        p = self._ledger_path()
        self.assertTrue(p.exists(), f"Missing ledger.csv: {p}")
        df = pd.read_csv(p)
        a = pd.to_numeric(df["A"], errors="coerce").to_numpy(dtype=float)
        total_gain = float(a[0] - a[-1])
        self.assertGreater(total_gain, 0.0)
        art_dir = ctx.target_root / "experiments" / "artifacts"
        self.assertTrue(art_dir.exists(), f"Missing artifacts dir: {art_dir}")
        self.assertTrue(any(art_dir.iterdir()), f"Artifacts dir is empty: {art_dir}")


# ---------------------------------------------------------------------------
# F12: Solution Report PDF (5 tests)
# ---------------------------------------------------------------------------

class TestT1F12SolutionReportPDF(unittest.TestCase):
    TIER = 1
    FEATURE = "F12"

    def _report_dir(self) -> Path:
        return fx.get_context().target_root / "report"

    def test_t1_f12_01_pdf_exists_and_valid_header(self):
        pdf = self._report_dir() / "F4_solution_report.pdf"
        self.assertTrue(pdf.exists(), f"Missing solution report PDF: {pdf}")
        raw = pdf.read_bytes()
        self.assertGreater(len(raw), 100)
        self.assertTrue(raw.startswith(b"%PDF-1.") or raw.startswith(b"%PDF-2."))
        self.assertIn(b"%%EOF", raw[-4096:])

    def test_t1_f12_02_pdf_page_count_le_10(self):
        pdf = self._report_dir() / "F4_solution_report.pdf"
        self.assertTrue(pdf.exists(), f"Missing solution report PDF: {pdf}")
        info = fx.inspect_pdf(pdf)
        self.assertTrue(info["valid_pdf"], info.get("errors"))
        self.assertGreaterEqual(info["page_count"], 1)
        self.assertLessEqual(info["page_count"], 10)

    def test_t1_f12_03_pages_1_2_work_description_sheet(self):
        pdf = self._report_dir() / "F4_solution_report.pdf"
        self.assertTrue(pdf.exists(), f"Missing solution report PDF: {pdf}")
        info = fx.inspect_pdf(pdf)
        p12 = "".join(info.get("pages_text", [])[:2])
        self.assertIn("作品说明单", re.sub(r"\s+", "", p12))

    def test_t1_f12_04_required_technical_sections(self):
        ok, errs, info = fx.validate_report_deliverable(self._report_dir())
        self.assertTrue(ok, f"Report validation failed: {errs}")
        bad_chars = [
            ch
            for page_t in info.get("pages_text", [])
            for ch in page_t
            if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\n\r\t\f")
        ]
        self.assertEqual(bad_chars, [], f"PDF contains mojibake/control chars: {bad_chars[:10]}")

    def test_t1_f12_05_report_source_files_present(self):
        rdir = self._report_dir()
        self.assertTrue(rdir.exists(), f"Missing report dir: {rdir}")
        src_exts = {".tex", ".md", ".py", ".typ", ".docx", ".html"}
        files = [p for p in rdir.rglob("*") if p.is_file() and p.suffix.lower() in src_exts]
        self.assertGreater(len(files), 0, f"No report source files found in {rdir}")
        fig_dir = rdir / "figures"
        if fig_dir.exists():
            pngs = sorted(fig_dir.glob("*.png"))
            for png_p in pngs:
                raw_hdr = png_p.read_bytes()[:8]
                self.assertEqual(raw_hdr, b"\x89PNG\r\n\x1a\n", f"Invalid PNG header: {png_p}")
                try:
                    from PIL import Image
                    with Image.open(png_p) as im:
                        im.verify()
                    with Image.open(png_p) as im2:
                        w, h = im2.size
                    self.assertGreater(w, 100)
                    self.assertGreater(h, 100)
                except ImportError:
                    import matplotlib.image as mpimg
                    arr = mpimg.imread(str(png_p))
                    self.assertGreater(arr.shape[0], 100)
                    self.assertGreater(arr.shape[1], 100)


# ---------------------------------------------------------------------------
# F13: Multi-Family Probabilistic/Quantile Models (PROJECT.md F9, 5 tests)
# ---------------------------------------------------------------------------

class TestT1F13QuantileModels(unittest.TestCase):
    TIER = 1
    FEATURE = "F13"

    @staticmethod
    def _build_fold_xy(seed: int = 1301):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=500, n_test=40, seed=seed)
        sp = _make_fold_spec(cv_split)
        with fx.e2e_temp_dir("t1f13_") as tmp:
            (X_tr, y_tr, w_tr, _), (X_val, y_val, _) = fx.call_build_fold_datasets(
                features, sp, tmp, core, stages, cfg
            )
        return cfg, X_tr, y_tr, w_tr, X_val, y_val

    def test_t1_f13_01_model_discovery_and_tau_grid_contract(self):
        ctx = fx.get_context()
        cfg = fx.import_target_src("src.config")
        taus = np.asarray(getattr(cfg, "TAU_GRID", ()), dtype=float)
        self.assertGreaterEqual(len(taus), 10, "src.config.TAU_GRID must define >= 10 quantile levels")
        self.assertTrue(((taus > 0.0) & (taus < 1.0)).all())
        self.assertTrue((np.diff(taus) > 0.0).all(), "TAU_GRID must be strictly increasing")

        mods = fx.discover_model_modules(ctx.target_root)
        self.assertGreaterEqual(len(mods), 1, "No quantile model modules found under src/models/")
        if ctx.mode == "preflight":
            self.assertGreaterEqual(len(mods), 2, "Preflight requires >= 2 model families")

    def test_t1_f13_02_quantile_matrix_shape_finite_positive(self):
        ctx = fx.get_context()
        cfg, X_tr, y_tr, w_tr, X_val, _ = self._build_fold_xy(seed=1302)
        mods = fx.discover_model_modules(ctx.target_root, include_ensemble=False)
        self.assertGreaterEqual(len(mods), 1, "No base quantile model found in src/models/")
        taus = np.asarray(getattr(cfg, "TAU_GRID", [0.10, 0.50, 0.90, 0.97]), dtype=float)
        for name, mod in mods:
            with self.subTest(model=name):
                Q_val = fx.call_fit_predict_quantiles(mod, X_tr, y_tr, w_tr, X_val, tau_grid=taus, seed=42)
                self.assertEqual(Q_val.shape, (len(X_val), len(taus)))
                self.assertTrue(np.isfinite(Q_val).all())
                self.assertTrue((Q_val > 0.0).all())
                self.assertGreater(float(np.std(Q_val)), 0.1)

    def test_t1_f13_03_quantile_monotonicity_across_tau_grid(self):
        ctx = fx.get_context()
        cfg, X_tr, y_tr, w_tr, X_val, _ = self._build_fold_xy(seed=1303)
        mods = fx.discover_model_modules(ctx.target_root, include_ensemble=False)
        self.assertGreaterEqual(len(mods), 1, "No quantile model found in src/models/")
        taus = np.asarray(getattr(cfg, "TAU_GRID", [0.05, 0.25, 0.50, 0.85, 0.90, 0.97]), dtype=float)
        for name, mod in mods:
            with self.subTest(model=name):
                Q_val = fx.call_fit_predict_quantiles(mod, X_tr, y_tr, w_tr, X_val, tau_grid=taus, seed=42)
                self.assertTrue((np.diff(Q_val, axis=1) >= -1e-9).all(), f"{name}: Predicted quantiles cross across tau_grid")
                mid_idx = int(np.argmin(np.abs(taus - 0.50)))
                mean_med = float(np.mean(Q_val[:, mid_idx]))
                self.assertTrue(10.0 < mean_med < 1000.0, f"{name}: Unexpected median prediction scale: {mean_med}")

    def test_t1_f13_04_sample_weight_and_seed_determinism(self):
        ctx = fx.get_context()
        cfg, X_tr, y_tr, _, X_val, _ = self._build_fold_xy(seed=1304)
        mods = fx.discover_model_modules(ctx.target_root, include_ensemble=False)
        self.assertGreaterEqual(len(mods), 1, "No base quantile model found in src/models/")
        taus = np.array([0.10, 0.50, 0.90, 0.97])
        w_unif = np.ones(len(y_tr), dtype=float)
        w_shift = np.where(y_tr >= np.median(y_tr), 20.0, 0.1)
        for name, mod in mods:
            with self.subTest(model=name):
                Q1 = fx.call_fit_predict_quantiles(mod, X_tr, y_tr, w_unif, X_val, tau_grid=taus, seed=42)
                Q2 = fx.call_fit_predict_quantiles(mod, X_tr, y_tr, w_unif, X_val, tau_grid=taus, seed=42)
                np.testing.assert_allclose(Q1, Q2, rtol=1e-5, atol=1e-5)
                Q_shift = fx.call_fit_predict_quantiles(mod, X_tr, y_tr, w_shift, X_val, tau_grid=taus, seed=42)
                self.assertGreater(
                    float(np.mean(Q_shift)),
                    float(np.mean(Q1)) + 2.0,
                    f"{name}: sample_weight sensitivity failed (shift={np.mean(Q_shift):.2f}, unif={np.mean(Q1):.2f})",
                )

    def test_t1_f13_05_multi_family_ensemble_beats_constant_pinball(self):
        ctx = fx.get_context()
        cfg, X_tr, y_tr, w_tr, X_val, y_val = self._build_fold_xy(seed=1305)
        mods = fx.discover_model_modules(ctx.target_root, include_ensemble=False)
        self.assertGreaterEqual(len(mods), 1, "No quantile model found in src/models/")
        taus = np.array([0.10, 0.50, 0.90, 0.97])
        Q_list = [
            fx.call_fit_predict_quantiles(mod, X_tr, y_tr, w_tr, X_val, tau_grid=taus, seed=42)
            for _, mod in mods
        ]
        ens_mods = [m for name, m in fx.discover_model_modules(ctx.target_root) if "ensemble" in name]
        if ens_mods and hasattr(ens_mods[0], "blend_quantiles"):
            Q_ens = np.asarray(ens_mods[0].blend_quantiles(Q_list), dtype=float)
        else:
            Q_ens = np.sort(np.mean(Q_list, axis=0), axis=1)

        self.assertEqual(Q_ens.shape, (len(X_val), len(taus)))
        self.assertTrue(np.isfinite(Q_ens).all() and (Q_ens > 0.0).all())
        self.assertTrue((np.diff(Q_ens, axis=1) >= -1e-9).all())

        def _pinball(y_arr, Q_mat):
            err = y_arr[:, None] - Q_mat
            return float(np.mean(np.maximum(taus[None, :] * err, (taus[None, :] - 1.0) * err)))

        naive_Q = np.repeat(np.full((1, len(taus)), float(np.median(y_tr))), len(y_val), axis=0)
        self.assertLess(_pinball(y_val, Q_ens), _pinball(y_val, naive_Q))


# ---------------------------------------------------------------------------
# F14: Theoretical Bound & Convergence Audit (PROJECT.md F12, 5 tests)
# ---------------------------------------------------------------------------

class TestT1F14BoundsAudit(unittest.TestCase):
    TIER = 1
    FEATURE = "F14"

    def test_t1_f14_01_bounds_module_and_artifacts_exist(self):
        ctx = fx.get_context()
        bounds = fx.import_target_src("src.bounds_analysis")
        self.assertTrue(
            hasattr(bounds, "compute_empirical_lower_bound"),
            "src.bounds_analysis must expose compute_empirical_lower_bound",
        )
        art_dir = ctx.target_root / "experiments" / "artifacts"
        self.assertTrue(art_dir.exists() and any(art_dir.iterdir()), f"Missing convergence artifacts in {art_dir}")

    def test_t1_f14_02_fixed_policy_reference_is_not_global_bound(self):
        oracle = fx.F4ZipOracle()
        score_fn, _ = oracle.load_official_scorer()
        bounds = fx.import_target_src("src.bounds_analysis")
        cal = fx.import_target_src("src.calibrate")
        cfg = fx.import_target_src("src.config")

        oof_cdf, oof_meta, y_oof, tgt_cdf, tgt_meta, y_tgt = TestT1F9CalibratedCDFOptimizer._synth_prob_problem(
            seed=1402, n_oof=1200, n_tgt=1200
        )
        T_opt = fx.call_calibrate_and_optimize(
            cal, oof_cdf["Q"], oof_cdf["tau_grid"], oof_cdf["mu_hat"], oof_meta, y_oof,
            tgt_cdf["Q"], tgt_cdf["mu_hat"], tgt_meta, cfg,
        )
        res = score_fn(tgt_meta["lgs_company_nm"].to_numpy(), y_tgt, T_opt)
        taus = tgt_cdf["tau_grid"]
        q90 = tgt_cdf["Q"][:, int(np.argmin(np.abs(taus - 0.90)))]
        q97 = tgt_cdf["Q"][:, int(np.argmin(np.abs(taus - 0.97)))]
        T_min = np.maximum(q90, q97 - 24.0)

        lb = fx.call_compute_empirical_lower_bound(bounds, y_tgt, T_min, g=tgt_meta["lgs_company_nm"].to_numpy())
        me_lb = float(lb["me_lower_bound"])
        self.assertGreaterEqual(me_lb, 0.0)
        self.assertAlmostEqual(me_lb, max(0.0, float(np.mean(T_min)-np.mean(y_tgt))), places=6)
        self.assertFalse(lb["is_global_lower_bound"])
        self.assertEqual(lb["reference_scope"], "fixed_model_quantile_policy")

    def test_t1_f14_03_regime1_high_sigma_bound_positive(self):
        bounds = fx.import_target_src("src.bounds_analysis")
        y = np.full(200, 150.0)
        T_min = np.full(200, 185.0)
        lb = fx.call_compute_empirical_lower_bound(bounds, y, T_min)
        self.assertAlmostEqual(float(lb["me_lower_bound"]), 35.0, places=5)
        if "regime" in lb:
            self.assertEqual(int(round(float(lb["regime"]))), 1)

    def test_t1_f14_04_regime2_low_sigma_bound_near_zero(self):
        bounds = fx.import_target_src("src.bounds_analysis")
        y = np.full(200, 180.0)
        T_min = np.full(200, 165.0)
        lb = fx.call_compute_empirical_lower_bound(bounds, y, T_min)
        self.assertAlmostEqual(float(lb["me_lower_bound"]), 0.0, places=6)
        if "regime" in lb:
            self.assertEqual(int(round(float(lb["regime"]))), 2)

    def test_t1_f14_05_ledger_and_reference_artifact_consistency(self):
        ctx = fx.get_context()
        ledger_path = ctx.target_root / "experiments" / "ledger.csv"
        self.assertTrue(ledger_path.exists(), f"Missing ledger.csv: {ledger_path}")
        df = pd.read_csv(ledger_path)
        a = pd.to_numeric(df["A"], errors="coerce").to_numpy(dtype=float)
        self.assertGreaterEqual(len(a), 2)
        self.assertLess(a[-1], a[0])
        bounds = fx.import_target_src("src.bounds_analysis")
        audit_now = bounds.audit_convergence(df)
        self.assertFalse(audit_now["converged"])
        self.assertFalse(audit_now["optimality_proven"])
        self.assertIn("ledger_stable", audit_now)

        audit_json = ctx.target_root / "experiments" / "artifacts" / "bounds_audit.json"
        if audit_json.exists():
            payload = json.loads(audit_json.read_text(encoding="utf-8"))
            # Legacy artifact metadata is historical; recomputation above checks
            # current semantics. A repaired artifact must explicitly deny a proof.
            conv_audit = payload.get("convergence_audit", {})
            if "audit_scope" in conv_audit:
                self.assertFalse(conv_audit["converged"])
                self.assertFalse(conv_audit["optimality_proven"])
            pooled_ach = payload.get("pooled_oof_achieved", {})
            if "split_name" in df.columns and (df["split_name"].astype(str) == "pooled_oof").any():
                pooled_a = float(pd.to_numeric(df.loc[df["split_name"].astype(str) == "pooled_oof", "A"], errors="coerce").iloc[-1])
            else:
                pooled_a = float(a[-1])
            self.assertIn("A", pooled_ach, "bounds_audit.json missing pooled_oof_achieved.A")
            self.assertAlmostEqual(float(pooled_ach["A"]), pooled_a, delta=1e-2)
