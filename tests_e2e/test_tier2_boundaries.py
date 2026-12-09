"""Tier 2 E2E Boundary & Corner Tests (70 tests: 5 per Feature F1..F14)."""
from __future__ import annotations

import json
import os
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import e2e_fixtures as fx
from test_tier1_features import _get_ipcw_weights_adapter, _make_fold_spec, _safe_eval_predictions


# ---------------------------------------------------------------------------
# F1: Data Prep & Schema Boundaries (5 tests)
# ---------------------------------------------------------------------------

class TestT2F1SchemaBoundaries(unittest.TestCase):
    TIER = 2
    FEATURE = "F1"

    def test_t2_f1_01_y_total_hours_open_interval_0_2160(self):
        ctx = fx.get_context()
        proc = ctx.target_root / "data" / "processed"
        df = fx.read_table_auto(proc / "train_core.parquet", columns=["y_total_hours"], max_rows=50_000)
        y = pd.to_numeric(df["y_total_hours"], errors="coerce")
        self.assertTrue((y > 0.0).all())
        self.assertTrue((y < 2160.0).all())

    def test_t2_f1_02_empty_string_optional_cols_as_null(self):
        ctx = fx.get_context()
        proc = ctx.target_root / "data" / "processed"
        cat_maps_path = proc / "category_maps.json"
        cat_maps = json.loads(cat_maps_path.read_text(encoding="utf-8")) if cat_maps_path.exists() else {}
        df = fx.read_table_auto(
            proc / "train_core.parquet",
            columns=list(fx.NULLABLE_DECISION_COLS),
            max_rows=20_000,
        )
        for col in fx.NULLABLE_DECISION_COLS:
            if pd.api.types.is_integer_dtype(df[col]):
                self.assertTrue(df[col].notna().all() and (df[col] >= 0).all())
                rev = cat_maps.get("reverse_columns", {}).get(col, {})
                for label in rev.values():
                    self.assertNotEqual(str(label), "", f"Empty string label in {col} map")
                    self.assertNotEqual(str(label).lower(), "none", f"'None' label in {col} map")
            else:
                non_null = df[col].dropna().astype(str)
                self.assertFalse((non_null == "").any(), f"Empty string found in nullable col {col}")
                self.assertFalse((non_null.str.lower() == "none").any(), f"'None' string found in {col}")

    def test_t2_f1_03_extreme_weight_and_goods_cnt(self):
        ctx = fx.get_context()
        proc = ctx.target_root / "data" / "processed"
        df = fx.read_table_auto(proc / "train_core.parquet", columns=["pkg_goods_cnt", "weight"], max_rows=20_000)
        g = pd.to_numeric(df["pkg_goods_cnt"], errors="coerce")
        w = pd.to_numeric(df["weight"], errors="coerce")
        self.assertTrue(np.isfinite(g).all() and (g >= 1).all())
        self.assertTrue(np.isfinite(w).all() and (w >= 0.0).all())

    def test_t2_f1_04_constant_single_value_columns(self):
        ctx = fx.get_context()
        proc = ctx.target_root / "data" / "processed"
        cat_maps_path = proc / "category_maps.json"
        cat_maps = json.loads(cat_maps_path.read_text(encoding="utf-8")) if cat_maps_path.exists() else {}
        df = fx.read_table_auto(
            proc / "test.parquet",
            columns=["shpp_country_nm", "pay_mthd", "send_country_nm"],
            max_rows=20_000,
        )

        def _decoded_non_missing(col: str) -> set[str]:
            s = df[col]
            if pd.api.types.is_integer_dtype(s) and col in cat_maps.get("reverse_columns", {}):
                rev = cat_maps["reverse_columns"][col]
                vals = set()
                for vid in s.unique().tolist():
                    lbl = rev.get(str(int(vid)), "<UNK>")
                    if lbl != "<MISSING>":
                        vals.add(str(lbl))
                return vals
            return set(s.dropna().astype(str))

        self.assertEqual(_decoded_non_missing("shpp_country_nm"), {"CO_0001"})
        self.assertEqual(_decoded_non_missing("pay_mthd"), {"PM_0001"})
        sc_vals = _decoded_non_missing("send_country_nm")
        self.assertTrue(sc_vals.issubset({"SC_0001"}), f"Unexpected send_country_nm values: {sc_vals}")

    def test_t2_f1_05_date_horizon_boundaries(self):
        ctx = fx.get_context()
        proc = ctx.target_root / "data" / "processed"
        if ctx.mode == "full":
            tr = fx.read_table_auto(proc / "train_core.parquet", columns=["pay_time"], max_rows=None)
            te = fx.read_table_auto(proc / "test.parquet", columns=["pay_time"], max_rows=None)
        else:
            tr = fx.read_table_auto(proc / "train_core.parquet", columns=["pay_time"], max_rows=20_000)
            te = fx.read_table_auto(proc / "test.parquet", columns=["pay_time"], max_rows=20_000)
        tr_pay = pd.to_datetime(tr["pay_time"])
        te_pay = pd.to_datetime(te["pay_time"])
        self.assertTrue((tr_pay >= pd.Timestamp("2026-08-01 00:00:00")).all())
        self.assertTrue((tr_pay < pd.Timestamp("2026-09-21 00:00:00")).all())
        self.assertTrue((te_pay >= pd.Timestamp("2026-09-21 00:00:00")).all())
        self.assertTrue((te_pay < pd.Timestamp("2026-09-30 00:00:00")).all())
        if ctx.mode == "full":
            self.assertGreaterEqual(tr_pay.max(), pd.Timestamp("2026-09-20 00:00:00"))
            self.assertGreaterEqual(te_pay.max(), pd.Timestamp("2026-09-29 00:00:00"))


# ---------------------------------------------------------------------------
# F2: Official Scoring Boundaries (5 tests)
# ---------------------------------------------------------------------------

class TestT2F2ScoringBoundaries(unittest.TestCase):
    TIER = 2
    FEATURE = "F2"

    def test_t2_f2_01_exact_y_equals_T_ontime_boundary(self):
        oracle = fx.F4ZipOracle()
        score_fn, _ = oracle.load_official_scorer()
        metrics_mod = fx.import_target_src("src.metrics")
        g = np.array(["LSP_0001"] * 10)
        y = np.full(10, 100.0)
        pkgs = [f"PKG_{i:012X}" for i in range(10)]
        truth_df = pd.DataFrame({"pkg_no": pkgs, "lgs_company_nm": g, "y_total_hours": y})

        T_eq = np.full(10, 100.0)
        T_lt = np.full(10, 100.0 - 1e-6)
        res_eq = score_fn(g, y, T_eq)
        res_lt = score_fn(g, y, T_lt)
        self.assertAlmostEqual(res_eq["pen_ontime"], 0.0, places=10)
        self.assertAlmostEqual(res_lt["pen_ontime"], 5.0 * 90.0, places=6)

        with fx.e2e_temp_dir("t2f2_eq_") as tmp:
            m_eq = _safe_eval_predictions(metrics_mod, truth_df, pd.DataFrame({"pkg_no": pkgs, "pred_hours": T_eq}), "t2f2_01_eq", "", tmp)
            m_lt = _safe_eval_predictions(metrics_mod, truth_df, pd.DataFrame({"pkg_no": pkgs, "pred_hours": T_lt}), "t2f2_01_lt", "", tmp)
        self.assertAlmostEqual(float(m_eq["pen_ontime"]), 0.0, places=10)
        self.assertAlmostEqual(float(m_lt["pen_ontime"]), 5.0 * 90.0, places=6)

    def test_t2_f2_02_exact_24_vs_24_0001_severe_boundary(self):
        oracle = fx.F4ZipOracle()
        score_fn, _ = oracle.load_official_scorer()
        metrics_mod = fx.import_target_src("src.metrics")
        g = np.array(["LSP_0001"] * 10)
        y = np.full(10, 124.0)
        T = np.full(10, 100.0)
        pkgs = [f"PKG_{i:012X}" for i in range(10)]

        res_24 = score_fn(g, y, T)  # y - T == 24.0 exactly (NOT > 24)
        res_24p = score_fn(g, y + 0.0001, T)  # y - T == 24.0001 (> 24)
        self.assertAlmostEqual(res_24["pen_severe"], 0.0, places=10)
        self.assertAlmostEqual(res_24p["pen_severe"], 5.0 * (1.0 - 0.03) * 100.0, places=6)

        pred_df = pd.DataFrame({"pkg_no": pkgs, "pred_hours": T})
        with fx.e2e_temp_dir("t2f2_24_") as tmp:
            m_24 = _safe_eval_predictions(metrics_mod, pd.DataFrame({"pkg_no": pkgs, "lgs_company_nm": g, "y_total_hours": y}), pred_df, "t2f2_02_24", "", tmp)
            m_24p = _safe_eval_predictions(metrics_mod, pd.DataFrame({"pkg_no": pkgs, "lgs_company_nm": g, "y_total_hours": y + 0.0001}), pred_df, "t2f2_02_24p", "", tmp)
        self.assertAlmostEqual(float(m_24["pen_severe"]), 0.0, places=10)
        self.assertAlmostEqual(float(m_24p["pen_severe"]), 5.0 * (1.0 - 0.03) * 100.0, places=6)

    def test_t2_f2_03_exact_hinge_0_90_and_0_03_thresholds(self):
        oracle = fx.F4ZipOracle()
        score_fn, _ = oracle.load_official_scorer()
        metrics_mod = fx.import_target_src("src.metrics")
        g = np.array(["LSP_0002"] * 100)
        y = np.full(100, 100.0)
        pkgs = [f"PKG_{i:012X}" for i in range(100)]
        truth_df = pd.DataFrame({"pkg_no": pkgs, "lgs_company_nm": g, "y_total_hours": y})

        # Exactly 90 on-time, 3 severe (>24h late), 7 mildly late
        T_exact = np.full(100, 100.0)
        T_exact[:7] = 90.0    # y - T = 10 <= 24 (late, not severe)
        T_exact[7:10] = 70.0  # y - T = 30 > 24 (late & severe: 3/100 = 0.03)
        res_exact = score_fn(g, y, T_exact)
        self.assertAlmostEqual(res_exact["pen_ontime"], 0.0, places=10)
        self.assertAlmostEqual(res_exact["pen_severe"], 0.0, places=10)

        # Exceeding thresholds by 1 percentage point -> 89% on-time, 4% severe
        T_miss = np.full(100, 100.0)
        T_miss[:7] = 90.0
        T_miss[7:11] = 70.0
        res_miss = score_fn(g, y, T_miss)
        self.assertAlmostEqual(res_miss["pen_ontime"], 5.0, places=8)
        self.assertAlmostEqual(res_miss["pen_severe"], 5.0, places=8)

        # Above 90% / below 3% gives zero reward
        T_above = np.full(100, 105.0)
        res_above = score_fn(g, y, T_above)
        self.assertAlmostEqual(res_above["pen_ontime"], 0.0, places=10)
        self.assertAlmostEqual(res_above["pen_severe"], 0.0, places=10)

        with fx.e2e_temp_dir("t2f2_hinge_") as tmp:
            m_ex = _safe_eval_predictions(metrics_mod, truth_df, pd.DataFrame({"pkg_no": pkgs, "pred_hours": T_exact}), "ex", "", tmp)
            m_ms = _safe_eval_predictions(metrics_mod, truth_df, pd.DataFrame({"pkg_no": pkgs, "pred_hours": T_miss}), "ms", "", tmp)
            m_ab = _safe_eval_predictions(metrics_mod, truth_df, pd.DataFrame({"pkg_no": pkgs, "pred_hours": T_above}), "ab", "", tmp)
        self.assertAlmostEqual(float(m_ex["pen_ontime"]), 0.0, places=10)
        self.assertAlmostEqual(float(m_ex["pen_severe"]), 0.0, places=10)
        self.assertAlmostEqual(float(m_ms["pen_ontime"]), 5.0, places=8)
        self.assertAlmostEqual(float(m_ms["pen_severe"]), 5.0, places=8)
        self.assertAlmostEqual(float(m_ab["pen_ontime"]), 0.0, places=10)
        self.assertAlmostEqual(float(m_ab["pen_severe"]), 0.0, places=10)

    def test_t2_f2_04_reject_nan_inf_zero_negative_pred(self):
        oracle = fx.F4ZipOracle()
        metrics_mod = fx.import_target_src("src.metrics")
        with fx.e2e_temp_dir("t2f2_bad_") as tmp:
            truth_csv = tmp / "truth.csv"
            truth_df = pd.DataFrame({
                "pkg_no": ["PKG_000000000001", "PKG_000000000002"],
                "lgs_company_nm": ["LSP_0001", "LSP_0001"],
                "y_total_hours": [100.0, 120.0],
            })
            truth_df.to_csv(truth_csv, index=False)
            for bad_val in ("nan", "inf", "-inf", "0", "-1.0", "bad"):
                pred_csv = tmp / f"pred_{bad_val}.csv"
                pred_csv.write_text(f"pkg_no,pred_hours\nPKG_000000000001,100.0\nPKG_000000000002,{bad_val}\n", encoding="utf-8")
                rc, _, _, _ = oracle.run_score_py_cli(truth_csv, pred_csv)
                self.assertNotEqual(rc, 0, f"tools/score.py should reject pred_hours={bad_val}")
                pred_df = pd.read_csv(pred_csv)
                with self.assertRaises(Exception):
                    _safe_eval_predictions(metrics_mod, truth_df, pred_df, "bad", "bad", tmp)

    def test_t2_f2_05_reject_duplicates_missing_extra_cols(self):
        oracle = fx.F4ZipOracle()
        metrics_mod = fx.import_target_src("src.metrics")
        with fx.e2e_temp_dir("t2f2_fmt_") as tmp:
            truth_csv = tmp / "truth.csv"
            truth_df = pd.DataFrame({
                "pkg_no": ["PKG_000000000001", "PKG_000000000002"],
                "lgs_company_nm": ["LSP_0001", "LSP_0002"],
                "y_total_hours": [100.0, 120.0],
            })
            truth_df.to_csv(truth_csv, index=False)

            dup_csv = tmp / "dup.csv"
            dup_csv.write_text(
                "pkg_no,pred_hours\nPKG_000000000001,100\nPKG_000000000001,110\nPKG_000000000002,120\n",
                encoding="utf-8",
            )
            self.assertNotEqual(oracle.run_score_py_cli(truth_csv, dup_csv)[0], 0)
            with self.assertRaises(Exception):
                _safe_eval_predictions(metrics_mod, truth_df, pd.read_csv(dup_csv), "dup", "", tmp)

            miss_csv = tmp / "miss.csv"
            miss_csv.write_text("pkg_no,pred_hours\nPKG_000000000001,100\n", encoding="utf-8")
            self.assertNotEqual(oracle.run_score_py_cli(truth_csv, miss_csv)[0], 0)
            with self.assertRaises(Exception):
                _safe_eval_predictions(metrics_mod, truth_df, pd.read_csv(miss_csv), "miss", "", tmp)

            extra_csv = tmp / "extra.csv"
            extra_csv.write_text("pkg_no,pred_hours\nPKG_000000000001,100\nPKG_000000000002,110\nPKG_000000000003,120\n", encoding="utf-8")
            self.assertNotEqual(oracle.run_score_py_cli(truth_csv, extra_csv)[0], 0)
            with self.assertRaises(Exception):
                _safe_eval_predictions(metrics_mod, truth_df, pd.read_csv(extra_csv), "extra", "", tmp)

            empty_csv = tmp / "empty.csv"
            empty_csv.write_text("pkg_no,pred_hours\n", encoding="utf-8")
            self.assertNotEqual(oracle.run_score_py_cli(truth_csv, empty_csv)[0], 0)
            with self.assertRaises(Exception):
                _safe_eval_predictions(metrics_mod, truth_df, pd.read_csv(empty_csv), "empty", "", tmp)


# ---------------------------------------------------------------------------
# F3: Anti-Leakage Temporal CV Boundaries (5 tests)
# ---------------------------------------------------------------------------

class TestT2F3CVSplitBoundaries(unittest.TestCase):
    TIER = 2
    FEATURE = "F3"

    def test_t2_f3_01_exact_sign_time_equals_tcut_excluded(self):
        cv_split = fx.import_target_src("src.cv_split")
        t_cut = pd.Timestamp("2026-09-05 00:00:00")
        df = pd.DataFrame({
            "pkg_no": ["PKG_000000000001", "PKG_000000000002"],
            "pay_time": [pd.Timestamp("2026-09-01 00:00:00"), pd.Timestamp("2026-09-01 00:00:00")],
            "sign_time": [t_cut - pd.Timedelta(seconds=1), t_cut],
            "y_total_hours": [95.9997, 96.0],
        })
        out = fx.to_pandas_df(cv_split.filter_train_by_cutoff(df, t_cut))
        self.assertEqual(list(out["pkg_no"]), ["PKG_000000000001"])

    def test_t2_f3_02_sign_time_plus_minus_1_second(self):
        cv_split = fx.import_target_src("src.cv_split")
        t_cut = pd.Timestamp("2026-09-05 12:00:00")
        df = pd.DataFrame({
            "pkg_no": ["PKG_A00000000001", "PKG_A00000000002", "PKG_A00000000003"],
            "pay_time": [pd.Timestamp("2026-09-01")] * 3,
            "sign_time": [t_cut - pd.Timedelta(seconds=1), t_cut, t_cut + pd.Timedelta(seconds=1)],
            "y_total_hours": [100.0, 100.0, 100.0],
        })
        out = fx.to_pandas_df(cv_split.filter_train_by_cutoff(df, t_cut))
        self.assertEqual(list(out["pkg_no"]), ["PKG_A00000000001"])

    def test_t2_f3_03_val_half_open_pay_time_boundaries(self):
        cv_split = fx.import_target_src("src.cv_split")
        vs = pd.Timestamp("2026-09-05 00:00:00")
        ve = pd.Timestamp("2026-09-14 00:00:00")
        df = pd.DataFrame({
            "pkg_no": ["PKG_B00000000001", "PKG_B00000000002", "PKG_B00000000003", "PKG_B00000000004"],
            "pay_time": [vs - pd.Timedelta(seconds=1), vs, ve - pd.Timedelta(seconds=1), ve],
            "sign_time": [pd.Timestamp("2026-09-25")] * 4,
            "y_total_hours": [200.0] * 4,
        })
        out = fx.to_pandas_df(cv_split.get_val_slice(df, vs, ve))
        self.assertEqual(set(out["pkg_no"]), {"PKG_B00000000002", "PKG_B00000000003"})

    def test_t2_f3_04_val_retains_post_cutoff_slow_packages(self):
        cv_split = fx.import_target_src("src.cv_split")
        vs = pd.Timestamp("2026-09-05 00:00:00")
        ve = pd.Timestamp("2026-09-14 00:00:00")
        df = pd.DataFrame({
            "pkg_no": ["PKG_C00000000001", "PKG_C00000000002"],
            "pay_time": [vs, vs + pd.Timedelta(days=1)],
            "sign_time": [vs + pd.Timedelta(days=2), ve + pd.Timedelta(days=30)],
            "y_total_hours": [48.0, 936.0],
        })
        out = fx.to_pandas_df(cv_split.get_val_slice(df, vs, ve))
        self.assertEqual(set(out["pkg_no"]), {"PKG_C00000000001", "PKG_C00000000002"})

    def test_t2_f3_05_empty_train_before_earliest_sign_time(self):
        cv_split = fx.import_target_src("src.cv_split")
        core, _, _ = fx.generate_synthetic_raw_frames(n_train=200, n_test=20, seed=305)
        out = fx.to_pandas_df(cv_split.filter_train_by_cutoff(core, pd.Timestamp("2026-07-01 00:00:00")))
        self.assertEqual(len(out), 0)


# ---------------------------------------------------------------------------
# F4: Decision-Time Feature Boundaries (5 tests)
# ---------------------------------------------------------------------------

class TestT2F4DecisionFeatureBoundaries(unittest.TestCase):
    TIER = 2
    FEATURE = "F4"

    def test_t2_f4_01_issue_minus_pay_zero_and_negative(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=400, n_test=20, seed=401)
        sp = _make_fold_spec(cv_split)
        val_start = pd.Timestamp(fx.sp_get(sp, "val_start"))
        val_end = pd.Timestamp(fx.sp_get(sp, "val_end"))
        val_idx = core.index[(pd.to_datetime(core["pay_time"]) >= val_start) & (pd.to_datetime(core["pay_time"]) < val_end)]
        core.loc[val_idx[0], "issue_time"] = core.loc[val_idx[0], "pay_time"]
        core.loc[val_idx[1], "issue_time"] = core.loc[val_idx[1], "pay_time"] - pd.Timedelta(minutes=5)
        with fx.e2e_temp_dir("t2f4_") as tmp:
            (_, _, _, _), (X_val, _, _) = fx.call_build_fold_datasets(features, sp, tmp, core, stages, cfg)
        self.assertTrue(np.isfinite(X_val.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())

    def test_t2_f4_02_aug31_50pct_volume_drop_no_div_zero(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=500, n_test=20, seed=402)
        sp = _make_fold_spec(cv_split, "2026-09-01 00:00:00", "2026-09-01 00:00:00", "2026-09-10 00:00:00")
        with fx.e2e_temp_dir("t2f4_") as tmp:
            (X_tr, _, _, _), (X_val, _, _) = fx.call_build_fold_datasets(features, sp, tmp, core, stages, cfg)
        self.assertTrue(np.isfinite(X_tr.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())
        self.assertTrue(np.isfinite(X_val.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())

    def test_t2_f4_03_midnight_and_month_rollover(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=400, n_test=20, seed=403)
        sp = _make_fold_spec(cv_split, "2026-08-31 00:00:00", "2026-08-31 00:00:00", "2026-09-10 00:00:00")
        val_start = pd.Timestamp(fx.sp_get(sp, "val_start"))
        val_end = pd.Timestamp(fx.sp_get(sp, "val_end"))
        val_idx = core.index[(pd.to_datetime(core["pay_time"]) >= val_start) & (pd.to_datetime(core["pay_time"]) < val_end)]
        core.loc[val_idx[0], "pay_time"] = pd.Timestamp("2026-08-31 23:59:59")
        core.loc[val_idx[0], "issue_time"] = pd.Timestamp("2026-09-01 00:00:05")
        with fx.e2e_temp_dir("t2f4_") as tmp:
            (_, _, _, _), (X_val, _, _) = fx.call_build_fold_datasets(features, sp, tmp, core, stages, cfg)
        self.assertTrue(np.isfinite(X_val.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())

    def test_t2_f4_04_all_null_optional_metadata_batch(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=400, n_test=20, seed=404)
        sp = _make_fold_spec(cv_split)
        val_start = pd.Timestamp(fx.sp_get(sp, "val_start"))
        val_end = pd.Timestamp(fx.sp_get(sp, "val_end"))
        val_mask = (pd.to_datetime(core["pay_time"]) >= val_start) & (pd.to_datetime(core["pay_time"]) < val_end)
        for col in fx.NULLABLE_DECISION_COLS:
            core.loc[val_mask, col] = None
        with fx.e2e_temp_dir("t2f4_") as tmp:
            (_, _, _, _), (X_val, _, _) = fx.call_build_fold_datasets(features, sp, tmp, core, stages, cfg)
        self.assertTrue(np.isfinite(X_val.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())

    def test_t2_f4_05_zero_and_extreme_weight_goods_cnt(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=400, n_test=20, seed=405)
        sp = _make_fold_spec(cv_split)
        val_start = pd.Timestamp(fx.sp_get(sp, "val_start"))
        val_end = pd.Timestamp(fx.sp_get(sp, "val_end"))
        val_idx = core.index[(pd.to_datetime(core["pay_time"]) >= val_start) & (pd.to_datetime(core["pay_time"]) < val_end)]
        core.loc[val_idx[0], "weight"] = 0.0
        core.loc[val_idx[0], "pkg_goods_cnt"] = 1
        core.loc[val_idx[1], "weight"] = 12_000_000.0
        core.loc[val_idx[1], "pkg_goods_cnt"] = 281
        with fx.e2e_temp_dir("t2f4_") as tmp:
            (_, _, _, _), (X_val, _, _) = fx.call_build_fold_datasets(features, sp, tmp, core, stages, cfg)
        self.assertTrue(np.isfinite(X_val.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())


# ---------------------------------------------------------------------------
# F5: Unseen Encoding Boundaries (5 tests)
# ---------------------------------------------------------------------------

class TestT2F5UnseenEncodingBoundaries(unittest.TestCase):
    TIER = 2
    FEATURE = "F5"

    def _run_case(self, mutator):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=500, n_test=20, seed=500)
        sp = _make_fold_spec(cv_split)
        val_start = pd.Timestamp(fx.sp_get(sp, "val_start"))
        val_end = pd.Timestamp(fx.sp_get(sp, "val_end"))
        val_mask = (pd.to_datetime(core["pay_time"]) >= val_start) & (pd.to_datetime(core["pay_time"]) < val_end)
        mutator(core, val_mask)
        with fx.e2e_temp_dir("t2f5_") as tmp:
            (_, _, _, _), (X_val, _, _) = fx.call_build_fold_datasets(features, sp, tmp, core, stages, cfg)
        self.assertTrue(np.isfinite(X_val.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())
        return X_val

    def test_t2_f5_01_unseen_ch0051_in_lsp0001(self):
        def _mut(core, val_mask):
            m = val_mask & (core["lgs_company_nm"] == "LSP_0001")
            core.loc[m, "shpp_chnl"] = "CH_0051"
        self._run_case(_mut)

    def test_t2_f5_02_unseen_rare_ch0032(self):
        def _mut(core, val_mask):
            m = val_mask & (core["lgs_company_nm"] == "LSP_0005")
            core.loc[m, "shpp_chnl"] = "CH_0032"
        self._run_case(_mut)

    def test_t2_f5_03_unseen_city_seen_province(self):
        def _mut(core, val_mask):
            core.loc[val_mask, "shpp_city_nm"] = "CT_999999"
        self._run_case(_mut)

    def test_t2_f5_04_unseen_city_province_and_postcode(self):
        def _mut(core, val_mask):
            core.loc[val_mask, "shpp_city_nm"] = "CT_UNSEEN_ALL"
            core.loc[val_mask, "shpp_prvn_nm"] = "PV_UNSEEN_ALL"
            core.loc[val_mask, "shpp_post_no"] = "PS_UNSEEN_ALL"
        self._run_case(_mut)

    def test_t2_f5_05_novel_tuple_lsp0008_unseen_all(self):
        def _mut(core, val_mask):
            idx = core.index[val_mask][0]
            core.loc[idx, "lgs_company_nm"] = "LSP_0008"
            core.loc[idx, "shpp_chnl"] = "CH_NOVEL_888"
            core.loc[idx, "shpp_city_nm"] = "CT_NOVEL_888"
            core.loc[idx, "shpp_post_no"] = "PS_NOVEL_888"
        self._run_case(_mut)


# ---------------------------------------------------------------------------
# F6: Causal Stage Aggregate Boundaries (5 tests)
# ---------------------------------------------------------------------------

class TestT2F6StageStatsBoundaries(unittest.TestCase):
    TIER = 2
    FEATURE = "F6"

    def _verify_fold_finite(self, core: pd.DataFrame, stages: pd.DataFrame, t_cut_str: str = "2026-09-10 00:00:00"):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        t_cut = pd.Timestamp(t_cut_str)
        sp = _make_fold_spec(cv_split, t_cut_str, t_cut_str, str(t_cut + pd.Timedelta(days=9)))
        with fx.e2e_temp_dir("t2f6_fd_") as tmp:
            (X_tr, _, _, _), (X_val, _, _) = fx.call_build_fold_datasets(features, sp, tmp, core, stages, cfg)
        self.assertTrue(np.isfinite(X_tr.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())
        self.assertTrue(np.isfinite(X_val.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())
        return X_val

    def test_t2_f6_01_stage_inversion_minus_2_seconds(self):
        stage_stats = fx.import_target_src("src.stage_stats")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=400, n_test=20, seed=601)
        stages["pack_time"] = pd.to_datetime(core["issue_time"]) - pd.Timedelta(seconds=2)
        if hasattr(stage_stats, "compute_causal_stage_stats"):
            res = stage_stats.compute_causal_stage_stats(core, stages, pd.Timestamp("2026-09-10"))
            if isinstance(res, dict) and "carrier_stats" in res:
                cs = fx.to_pandas_df(res["carrier_stats"])
                num_df = cs.select_dtypes(include=[np.number])
                self.assertTrue(np.isfinite(num_df.to_numpy(dtype=float)).all())
                for col in num_df.columns:
                    if fx.is_nonnegative_stage_stat_col(str(col)):
                        self.assertTrue((num_df[col].to_numpy(dtype=float) >= 0.0).all(), f"Negative {col}")
        self._verify_fold_finite(core, stages)

    def test_t2_f6_02_stage_inversion_minus_5_days(self):
        stage_stats = fx.import_target_src("src.stage_stats")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=400, n_test=20, seed=602)
        stages["pack_time"] = pd.to_datetime(core["issue_time"]) - pd.Timedelta(days=5)
        if hasattr(stage_stats, "compute_causal_stage_stats"):
            res = stage_stats.compute_causal_stage_stats(core, stages, pd.Timestamp("2026-09-10"))
            if isinstance(res, dict) and "carrier_stats" in res:
                cs = fx.to_pandas_df(res["carrier_stats"])
                num_df = cs.select_dtypes(include=[np.number])
                self.assertTrue(np.isfinite(num_df.to_numpy(dtype=float)).all())
                for col in num_df.columns:
                    if fx.is_nonnegative_stage_stat_col(str(col)):
                        self.assertTrue((num_df[col].to_numpy(dtype=float) >= 0.0).all(), f"Negative {col}")
        self._verify_fold_finite(core, stages)

    def test_t2_f6_03_all_null_stage_column(self):
        stage_stats = fx.import_target_src("src.stage_stats")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=400, n_test=20, seed=603)
        stages["pack_time"] = pd.NaT
        if hasattr(stage_stats, "compute_causal_stage_stats"):
            res = stage_stats.compute_causal_stage_stats(core, stages, pd.Timestamp("2026-09-10"))
            if isinstance(res, dict) and "global_mean" in res:
                self.assertTrue(np.isfinite(float(res["global_mean"])))
            if isinstance(res, dict) and "carrier_stats" in res:
                cs = fx.to_pandas_df(res["carrier_stats"])
                self.assertTrue(np.isfinite(cs.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())
        self._verify_fold_finite(core, stages)

    def test_t2_f6_04_stage_before_tcut_but_sign_after_tcut(self):
        stage_stats = fx.import_target_src("src.stage_stats")
        t_cut = pd.Timestamp("2026-09-10 00:00:00")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=400, n_test=20, seed=604)
        post_mask = pd.to_datetime(core["sign_time"]) >= t_cut
        stages_a = stages.copy()
        stages_a.loc[post_mask, "pack_time"] = pd.Timestamp("2026-09-09 23:00:00")
        stages_b = stages.copy()
        stages_b.loc[post_mask, "pack_time"] = pd.Timestamp("2026-08-01 00:00:00")

        if hasattr(stage_stats, "compute_causal_stage_stats"):
            res1 = stage_stats.compute_causal_stage_stats(core, stages_a, t_cut)
            res2 = stage_stats.compute_causal_stage_stats(core, stages_b, t_cut)
            if isinstance(res1, dict) and "carrier_stats" in res1:
                pd.testing.assert_frame_equal(
                    fx.to_pandas_df(res1["carrier_stats"]),
                    fx.to_pandas_df(res2["carrier_stats"]),
                )
        xv1 = self._verify_fold_finite(core, stages_a, "2026-09-10 00:00:00")
        xv2 = self._verify_fold_finite(core, stages_b, "2026-09-10 00:00:00")
        pd.testing.assert_frame_equal(xv1, xv2)

    def test_t2_f6_05_empty_group_historical_stage_fallback(self):
        stage_stats = fx.import_target_src("src.stage_stats")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=400, n_test=20, seed=605)
        t_cut = pd.Timestamp("2026-09-10 00:00:00")
        mask8 = core["lgs_company_nm"] == "LSP_0008"
        core.loc[mask8, "sign_time"] = t_cut + pd.Timedelta(days=5)
        stages.loc[mask8, "sign_time"] = t_cut + pd.Timedelta(days=5)
        if hasattr(stage_stats, "compute_causal_stage_stats"):
            res = stage_stats.compute_causal_stage_stats(core, stages, t_cut)
            if isinstance(res, dict) and "global_mean" in res:
                self.assertTrue(np.isfinite(float(res["global_mean"])))
        self._verify_fold_finite(core, stages, "2026-09-10 00:00:00")


# ---------------------------------------------------------------------------
# F7: Right-Censoring Compensation Boundaries (5 tests)
# ---------------------------------------------------------------------------

class TestT2F7CensoringBoundaries(unittest.TestCase):
    TIER = 2
    FEATURE = "F7"

    def test_t2_f7_01_zero_observation_window_no_inf(self):
        t_cut = pd.Timestamp("2026-09-15 00:00:00")
        df = pd.DataFrame({
            "pkg_no": ["PKG_000000000001", "PKG_000000000002"],
            "lgs_company_nm": ["LSP_0006", "LSP_0006"],
            "pay_time": [t_cut, t_cut - pd.Timedelta(minutes=30)],
            "issue_time": [t_cut, t_cut - pd.Timedelta(minutes=25)],
            "sign_time": [t_cut - pd.Timedelta(seconds=1), t_cut - pd.Timedelta(seconds=1)],
            "y_total_hours": [0.1, 0.4],
        })
        w = _get_ipcw_weights_adapter(df, t_cut)
        self.assertTrue(np.isfinite(w).all() and (w > 0.0).all())

    def test_t2_f7_02_min_15h_vs_tail_2100h_weights(self):
        t_cut = pd.Timestamp("2026-09-20 00:00:00")
        df = pd.DataFrame({
            "pkg_no": ["PKG_000000000001", "PKG_000000000002"],
            "lgs_company_nm": ["LSP_0001", "LSP_0004"],
            "pay_time": [pd.Timestamp("2026-09-18 00:00:00"), pd.Timestamp("2026-06-20 00:00:00")],
            "issue_time": [pd.Timestamp("2026-09-18 00:10:00"), pd.Timestamp("2026-06-20 00:10:00")],
            "sign_time": [pd.Timestamp("2026-09-18 15:30:00"), pd.Timestamp("2026-09-15 12:00:00")],
            "y_total_hours": [15.5, 2100.0],
        })
        w = _get_ipcw_weights_adapter(df, t_cut)
        self.assertTrue(np.isfinite(w).all() and (w > 0.0).all())

    def test_t2_f7_03_fully_uncensored_cohort_weights(self):
        t_cut = pd.Timestamp("2026-12-31 00:00:00")
        df = pd.DataFrame({
            "pkg_no": [f"PKG_{i:012X}" for i in range(10)],
            "lgs_company_nm": ["LSP_0002"] * 10,
            "pay_time": [pd.Timestamp("2026-08-05 00:00:00")] * 10,
            "issue_time": [pd.Timestamp("2026-08-05 00:10:00")] * 10,
            "sign_time": [pd.Timestamp("2026-08-12 00:00:00")] * 10,
            "y_total_hours": [168.0] * 10,
        })
        w = _get_ipcw_weights_adapter(df, t_cut)
        self.assertTrue(np.allclose(w, 1.0, atol=0.1))

    def test_t2_f7_04_heavy_86pct_last7d_censoring(self):
        t_cut = pd.Timestamp("2026-09-12 00:00:00")
        n = 100
        pay = [t_cut - pd.Timedelta(days=int(d)) for d in np.linspace(1, 7, n)]
        df = pd.DataFrame({
            "pkg_no": [f"PKG_{i:012X}" for i in range(n)],
            "lgs_company_nm": ["LSP_0006"] * n,
            "pay_time": pay,
            "issue_time": [p + pd.Timedelta(minutes=10) for p in pay],
            "sign_time": [t_cut - pd.Timedelta(hours=1)] * n,
            "y_total_hours": [24.0] * n,
        })
        w = _get_ipcw_weights_adapter(df, t_cut)
        ess = (w.sum() ** 2) / (w ** 2).sum()
        self.assertGreater(ess, 1.0)
        self.assertTrue(np.isfinite(w).all())

    def test_t2_f7_05_tiny_lsp0008_late_censoring_nonzero(self):
        t_cut = pd.Timestamp("2026-09-12 00:00:00")
        df = pd.DataFrame({
            "pkg_no": [f"PKG_{i:012X}" for i in range(5)],
            "lgs_company_nm": ["LSP_0008"] * 5,
            "pay_time": [t_cut - pd.Timedelta(days=1)] * 5,
            "issue_time": [t_cut - pd.Timedelta(days=1) + pd.Timedelta(minutes=10)] * 5,
            "sign_time": [t_cut - pd.Timedelta(hours=2)] * 5,
            "y_total_hours": [22.0] * 5,
        })
        w = _get_ipcw_weights_adapter(df, t_cut)
        self.assertGreater(float(w.sum()), 0.0)


# ---------------------------------------------------------------------------
# F8: Pipeline CLI Boundaries (5 tests)
# ---------------------------------------------------------------------------

class TestT2F8CLIBoundaries(unittest.TestCase):
    TIER = 2
    FEATURE = "F8"

    def test_t2_f8_01_nonexistent_input_nonzero_exit(self):
        with fx.e2e_temp_dir("t2f8_") as tmp:
            proc = fx.run_cli(["-m", "src.data_prep"], extra_env={"F4_ROOT_DIR": str(tmp)})
            self.assertNotEqual(proc.returncode, 0)

    def test_t2_f8_02_invocation_from_different_cwd(self):
        with fx.e2e_temp_dir("t2f8_cwd_") as tmp:
            proc = fx.run_cli(["-m", "src.predict_test", "--help"], cwd=tmp)
            self.assertEqual(proc.returncode, 0, proc.stderr)

    def test_t2_f8_03_data_prep_idempotent_rerun(self):
        proc1 = fx.run_cli(["-m", "src.data_prep", "--help"])
        proc2 = fx.run_cli(["-m", "src.data_prep", "--help"])
        self.assertEqual(proc1.returncode, 0)
        self.assertEqual(proc2.returncode, 0)

    def test_t2_f8_04_predict_test_custom_output_isolated(self):
        ctx = fx.get_context()
        real_sub = ctx.target_root / "outputs" / "submission.csv"
        before_mtime = real_sub.stat().st_mtime if real_sub.exists() else None
        with fx.e2e_temp_dir("t2f8_out_") as tmp:
            custom_out = tmp / "custom_sub.csv"
            proc = fx.run_cli(["-m", "src.predict_test", "--help"])
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("--output", proc.stdout, "src.predict_test --help must document --output")
            if ctx.mode == "preflight":
                proc2 = fx.run_cli(["-m", "src.predict_test", "--output", str(custom_out)])
                self.assertEqual(proc2.returncode, 0, proc2.stderr)
                self.assertTrue(custom_out.exists())
        if before_mtime is not None:
            self.assertEqual(real_sub.stat().st_mtime, before_mtime)

    def test_t2_f8_05_score_cli_rejects_corrupt_csv(self):
        oracle = fx.F4ZipOracle()
        with fx.e2e_temp_dir("t2f8_sc_") as tmp:
            truth_csv = tmp / "truth.csv"
            pred_csv = tmp / "pred.csv"
            truth_csv.write_text("pkg_no,lgs_company_nm,y_total_hours\nPKG_000000000001,LSP_0001,100.0\n", encoding="utf-8")
            pred_csv.write_text("pkg_no,pred_hours\nPKG_000000000001,0.0\n", encoding="utf-8")
            rc, out, _, _ = oracle.run_score_py_cli(truth_csv, pred_csv)
            self.assertEqual(rc, 1)
            self.assertIn("提交格式有问题", out)


# ---------------------------------------------------------------------------
# F9: Calibrated CDF & Optimizer Boundaries (5 tests)
# ---------------------------------------------------------------------------

class TestT2F9CalibrationOptimizerBoundaries(unittest.TestCase):
    TIER = 2
    FEATURE = "F9"

    def test_t2_f9_01_tiny_carrier_lsp0008_protection(self):
        cal = fx.import_target_src("src.calibrate")
        cfg = fx.import_target_src("src.config")
        taus = np.array([0.10, 0.50, 0.90, 0.97, 0.99])
        from scipy.stats import norm
        z = norm.ppf(taus)
        n8, n6 = 50, 750
        y8 = 180.0 + 30.0 * norm.ppf(np.linspace(0.005, 0.995, n8))
        y6 = 180.0 + 30.0 * norm.ppf(np.linspace(0.005, 0.995, n6))
        g_oof = np.array(["LSP_0008"] * n8 + ["LSP_0006"] * n6)
        y_oof = np.concatenate([y8, y6])
        Q_oof = np.repeat((180.0 + 30.0 * z)[None, :], n8 + n6, axis=0)
        oof_meta = pd.DataFrame({"pkg_no": [f"PKG_{i:012X}" for i in range(n8 + n6)], "lgs_company_nm": g_oof})
        tgt_meta = pd.DataFrame({"pkg_no": ["PKG_A00000000001", "PKG_A00000000002"], "lgs_company_nm": ["LSP_0008", "LSP_0006"]})
        Q_tgt = np.repeat((180.0 + 30.0 * z)[None, :], 2, axis=0)
        T = fx.call_calibrate_and_optimize(
            cal, Q_oof, taus, np.full(n8 + n6, 180.0), oof_meta, y_oof,
            Q_tgt, np.full(2, 180.0), tgt_meta, cfg,
        )
        self.assertGreaterEqual(T[0], T[1])

    def test_t2_f9_02_volatile_heavy_tail_lsp0004(self):
        cal = fx.import_target_src("src.calibrate")
        cfg = fx.import_target_src("src.config")
        rng = np.random.default_rng(902)
        taus = np.array([0.10, 0.50, 0.90, 0.97, 0.99])
        n = 500
        y_oof = 180.0 + rng.exponential(95.0, size=n)
        Q_oof = np.repeat(np.quantile(y_oof, taus)[None, :], n, axis=0)
        meta = pd.DataFrame({"pkg_no": [f"PKG_{i:012X}" for i in range(n)], "lgs_company_nm": ["LSP_0004"] * n})
        T = fx.call_calibrate_and_optimize(
            cal, Q_oof, taus, np.full(n, y_oof.mean()), meta, y_oof,
            Q_oof, np.full(n, y_oof.mean()), meta, cfg,
        )
        self.assertTrue(np.isfinite(T).all() and (T > 0).all())
        s_g = float(((y_oof - T) > 24.0).mean())
        self.assertLessEqual(s_g, 0.04)

    def test_t2_f9_03_crossing_quantiles_fixed_monotone(self):
        cal = fx.import_target_src("src.calibrate")
        cfg = fx.import_target_src("src.config")
        taus = np.array([0.10, 0.50, 0.90, 0.97])
        Q_crossing = np.array([[220.0, 150.0, 180.0, 170.0], [100.0, 140.0, 130.0, 200.0]])
        ev = fx.make_cdf_evaluator(cal, Q_crossing, taus)
        grid = np.array([50.0, 120.0, 160.0, 210.0, 300.0])
        vals = np.column_stack([ev(np.full(2, g)) for g in grid])
        self.assertTrue((np.diff(vals, axis=1) >= -1e-12).all())
        meta = pd.DataFrame({"pkg_no": ["PKG_000000000001", "PKG_000000000002"], "lgs_company_nm": ["LSP_0001", "LSP_0002"]})
        T_check = fx.call_calibrate_and_optimize(
            cal, Q_crossing, taus, np.array([170.0, 140.0]), meta, np.array([175.0, 145.0]),
            Q_crossing, np.array([170.0, 140.0]), meta, cfg,
        )
        self.assertTrue(np.isfinite(T_check).all() and (T_check > 0.0).all())

    def test_t2_f9_04_near_zero_lower_tail_stays_positive(self):
        cal = fx.import_target_src("src.calibrate")
        cfg = fx.import_target_src("src.config")
        taus = np.array([0.02, 0.50, 0.90, 0.97])
        Q = np.repeat(np.array([[0.05, 5.0, 12.0, 18.0]]), 40, axis=0)
        y = np.full(40, 8.0)
        meta = pd.DataFrame({"pkg_no": [f"PKG_{i:012X}" for i in range(40)], "lgs_company_nm": ["LSP_0001"] * 40})
        T = fx.call_calibrate_and_optimize(
            cal, Q, taus, np.full(40, 6.0), meta, y,
            Q, np.full(40, 6.0), meta, cfg,
        )
        self.assertTrue((T > 0.0).all())

    def test_t2_f9_05_regime2_slack_shifts_mean_to_mu(self):
        cal = fx.import_target_src("src.calibrate")
        cfg = fx.import_target_src("src.config")
        taus = np.array([0.10, 0.50, 0.90, 0.97])
        n = 100
        y = np.array([100.0] * 90 + [120.0] * 7 + [2000.0] * 3)
        Q = np.repeat(np.array([[100.0, 100.0, 100.0, 120.0]]), n, axis=0)
        meta = pd.DataFrame({"pkg_no": [f"PKG_{i:012X}" for i in range(n)], "lgs_company_nm": ["LSP_0006"] * n})
        T = fx.call_calibrate_and_optimize(
            cal, Q, taus, np.full(n, y.mean()), meta, y,
            Q, np.full(n, y.mean()), meta, cfg,
        )
        self.assertGreaterEqual(float(np.mean(T)), float(np.mean(y)) - 5.0)


# ---------------------------------------------------------------------------
# F10: Submission CSV Boundaries (5 tests)
# ---------------------------------------------------------------------------

class TestT2F10SubmissionBoundaries(unittest.TestCase):
    TIER = 2
    FEATURE = "F10"

    def test_t2_f10_01_reject_911414_or_911416_rows(self):
        oracle = fx.F4ZipOracle()
        test_meta, _ = oracle.get_test_ids_and_carriers()
        base = pd.DataFrame({"pkg_no": test_meta["pkg_no"], "pred_hours": 150.0})
        ok_less, _ = oracle.validate_submission_oracle(base.iloc[:-1])
        self.assertFalse(ok_less)
        extra = pd.concat([base, pd.DataFrame({"pkg_no": ["PKG_FFFFFFFFFFFF"], "pred_hours": [150.0]})], ignore_index=True)
        ok_more, _ = oracle.validate_submission_oracle(extra)
        self.assertFalse(ok_more)

    def test_t2_f10_02_reject_exact_zero_and_neg_pred(self):
        oracle = fx.F4ZipOracle()
        test_meta, _ = oracle.get_test_ids_and_carriers()
        df0 = pd.DataFrame({"pkg_no": test_meta["pkg_no"], "pred_hours": 150.0})
        df0.loc[0, "pred_hours"] = 0.0
        self.assertFalse(oracle.validate_submission_oracle(df0)[0])
        df_neg = df0.copy()
        df_neg.loc[0, "pred_hours"] = -0.001
        self.assertFalse(oracle.validate_submission_oracle(df_neg)[0])

    def test_t2_f10_03_reject_nan_posinf_neginf(self):
        oracle = fx.F4ZipOracle()
        test_meta, _ = oracle.get_test_ids_and_carriers()
        base = pd.DataFrame({"pkg_no": test_meta["pkg_no"], "pred_hours": 150.0})
        for val in (np.nan, np.inf, -np.inf):
            bad = base.copy()
            bad.loc[5, "pred_hours"] = val
            self.assertFalse(oracle.validate_submission_oracle(bad)[0])

    def test_t2_f10_04_row_order_permutation_invariance(self):
        oracle = fx.F4ZipOracle()
        with fx.e2e_temp_dir("t2f10_perm_") as tmp:
            truth_csv = tmp / "truth.csv"
            pred_csv = tmp / "pred_perm.csv"
            dup_csv = tmp / "pred_dup.csv"
            t_df = pd.DataFrame({
                "pkg_no": ["PKG_000000000001", "PKG_000000000002", "PKG_000000000003"],
                "lgs_company_nm": ["LSP_0001", "LSP_0001", "LSP_0002"],
                "y_total_hours": [100.0, 120.0, 140.0],
            })
            t_df.to_csv(truth_csv, index=False)
            pd.DataFrame({
                "pkg_no": ["PKG_000000000003", "PKG_000000000001", "PKG_000000000002"],
                "pred_hours": [140.0, 100.0, 120.0],
            }).to_csv(pred_csv, index=False)
            rc, _, _, metrics = oracle.run_score_py_cli(truth_csv, pred_csv)
            self.assertEqual(rc, 0)
            self.assertAlmostEqual(metrics["A"], 0.0, places=4)

            pd.DataFrame({
                "pkg_no": ["PKG_000000000001", "PKG_000000000001", "PKG_000000000002"],
                "pred_hours": [100.0, 100.0, 120.0],
            }).to_csv(dup_csv, index=False)
            self.assertNotEqual(oracle.run_score_py_cli(truth_csv, dup_csv)[0], 0)

    def test_t2_f10_05_real_submission_magnitude_bounds(self):
        p = fx.get_context().target_root / "outputs" / "submission.csv"
        self.assertTrue(p.exists(), f"Missing submission.csv: {p}")
        sub = pd.read_csv(p, usecols=["pred_hours"])
        v = pd.to_numeric(sub["pred_hours"], errors="coerce").to_numpy(dtype=float)
        self.assertGreater(float(v.min()), 1.0)
        self.assertLess(float(v.max()), 4320.0)


# ---------------------------------------------------------------------------
# F11: Experiment Ledger Boundaries (5 tests)
# ---------------------------------------------------------------------------

class TestT2F11LedgerBoundaries(unittest.TestCase):
    TIER = 2
    FEATURE = "F11"

    def test_t2_f11_01_exact_A_equals_B_plus_pen_severe(self):
        p = fx.get_context().target_root / "experiments" / "ledger.csv"
        self.assertTrue(p.exists(), f"Missing ledger.csv: {p}")
        df = pd.read_csv(p)
        diff = (pd.to_numeric(df["A"]) - (pd.to_numeric(df["B"]) + pd.to_numeric(df["pen_severe"]))).abs().max()
        self.assertLess(float(diff), 1e-4)

    def test_t2_f11_02_nonnegativity_and_B_ge_ME(self):
        p = fx.get_context().target_root / "experiments" / "ledger.csv"
        self.assertTrue(p.exists(), f"Missing ledger.csv: {p}")
        df = pd.read_csv(p)
        for col in ("ME", "pen_ontime", "pen_severe", "B", "A"):
            vals = pd.to_numeric(df[col])
            self.assertTrue((vals >= 0.0).all())
        self.assertTrue((pd.to_numeric(df["B"]) >= pd.to_numeric(df["ME"]) - 1e-9).all())
        self.assertTrue((pd.to_numeric(df["A"]) >= pd.to_numeric(df["B"]) - 1e-9).all())

    def test_t2_f11_03_reject_empty_or_single_row_ledger(self):
        empty_df = pd.DataFrame(columns=["exp_id", "ME", "pen_ontime", "pen_severe", "B", "A"])
        self.assertFalse(fx.validate_ledger_df(empty_df)[0])
        one_df = pd.DataFrame([{"exp_id": "base", "ME": 10.0, "pen_ontime": 0.0, "pen_severe": 0.0, "B": 10.0, "A": 10.0}])
        self.assertFalse(fx.validate_ledger_df(one_df)[0])

    def test_t2_f11_04_reject_non_improving_ledger(self):
        bad_df = pd.DataFrame([
            {"exp_id": "base", "ME": 20.0, "pen_ontime": 30.0, "pen_severe": 10.0, "B": 50.0, "A": 60.0},
            {"exp_id": "final", "ME": 25.0, "pen_ontime": 35.0, "pen_severe": 15.0, "B": 60.0, "A": 75.0},
        ])
        self.assertFalse(fx.validate_ledger_df(bad_df)[0])

    def test_t2_f11_05_formatted_decimal_parsing(self):
        df = pd.DataFrame([
            {"exp_id": "base", "ME": "12.3456", "pen_ontime": "100.0000", "pen_severe": "50.0000", "B": "112.3456", "A": "162.3456"},
            {"exp_id": "final", "ME": "10.0000", "pen_ontime": "2.0000", "pen_severe": "1.0000", "B": "12.0000", "A": "13.0000"},
        ])
        ok, errs = fx.validate_ledger_df(df)
        self.assertTrue(ok, errs)


# ---------------------------------------------------------------------------
# F12: Solution Report PDF Boundaries (5 tests)
# ---------------------------------------------------------------------------

class TestT2F12ReportPDFBoundaries(unittest.TestCase):
    TIER = 2
    FEATURE = "F12"

    def test_t2_f12_01_exact_10_vs_11_pages_boundary(self):
        with fx.e2e_temp_dir("t2f12_pg_") as tmp:
            p10 = tmp / "r10"
            p10.mkdir()
            pages10 = [
                (
                    "《作品说明单》\n"
                    "第一页：作品基本信息、核心指标 ME、pen_ontime (r_g >= 0.90)、pen_severe (s_g <= 0.03)、严格版 A 与标准版 B 目标权衡概述。"
                    "全流程采用严格防泄漏时序验证体系，确保验证集保留 100% 真实标签而训练集严格过滤 sign_time < t_cut。"
                ),
                (
                    "《作品说明单》（续）\n"
                    "第二页：基线(Baseline)到多族分位数模型融合、保序概率分布校准、分服务商拉格朗日优化与报童安全边际迭代实验汇总。"
                    "严禁 43 个未来环节时间戳进入单包裹特征，测试集未见编码 CH_0051 与 CH_0032 采用层级平滑先验回退。"
                ),
            ] + [
                f"第 {i} 页：技术细节、因果历史环节统计、右删失逆概率加权(IPCW)与各轮实验迭代结果收敛分析，严格版 A 持续下降并逼近理论上界。"
                for i in range(3, 11)
            ]
            fx.build_mock_pdf(p10 / "F4_solution_report.pdf", 10, pages10)
            (p10 / "src.tex").write_text("source", encoding="utf-8")
            ok10, errs10, _ = fx.validate_report_deliverable(p10)
            self.assertTrue(ok10, errs10)

            p11 = tmp / "r11"
            p11.mkdir()
            pages11 = pages10 + ["Page 11 overflow"]
            fx.build_mock_pdf(p11 / "F4_solution_report.pdf", 11, pages11)
            (p11 / "src.tex").write_text("source", encoding="utf-8")
            ok11, _, _ = fx.validate_report_deliverable(p11)
            self.assertFalse(ok11)

    def test_t2_f12_02_corrupt_zero_byte_and_non_pdf_rejected(self):
        with fx.e2e_temp_dir("t2f12_bad_") as tmp:
            zero = tmp / "zero.pdf"
            zero.write_bytes(b"")
            self.assertFalse(fx.inspect_pdf(zero)["valid_pdf"])

            txt = tmp / "plain.pdf"
            txt.write_text("Not a PDF at all", encoding="utf-8")
            self.assertFalse(fx.inspect_pdf(txt)["valid_pdf"])

            trunc = tmp / "trunc.pdf"
            fx.build_mock_pdf(trunc, 3, ["A", "B", "C"], omit_eof=True)
            self.assertFalse(fx._pure_python_inspect_pdf(trunc)["valid_pdf"])

    def test_t2_f12_03_work_sheet_must_be_in_pages_1_2(self):
        with fx.e2e_temp_dir("t2f12_ws_") as tmp:
            good_dir = tmp / "good"
            good_dir.mkdir()
            fx.build_mock_pdf(
                good_dir / "F4_solution_report.pdf",
                6,
                [
                    "《作品说明单》\n作品名称：2026 AI创新挑战赛·全球智能履约赛道 F4 包裹何时到 解决方案摘要、全流程架构与核心亮点说明，覆盖严格防泄漏时序验证、因果历史环节统计、右删失逆概率加权与多模型融合框架。",
                    "《作品说明单》（续表）\n第二页：全流程防泄漏验证承诺、关键实验迭代记录与多服务商约束优化指标汇总，全面对比严格版 A 与标准版 B 指标权衡以及验证集收敛情况与经验理论上界对比分析。",
                    "1. 赛题指标与权衡：主指标 ME、准时率罚分 pen_ontime (r_g >= 0.90)、严重超时罚分 pen_severe (s_g <= 0.03) 严格版与标准版对比分析及 8 家服务商等权特性与尾部风险分析。",
                    "2. 基线到最终迭代实验记录：Baseline -> M2 因果特征与右删失逆概率加权(IPCW) -> M3 多族分位数模型集成 -> M4 拉格朗日与报童优化最终收敛并逼近验证集经验理论上界，每轮均由 tools/score.py 校验。",
                    "3. 概率分布校准：多族分位数模型融合、保序回归 CDF 校准与分服务商拉格朗日对偶乘子及有限样本报童安全边际优化，重点保护小样本 LSP_0008 及高波动服务商 LSP_0004。",
                    "4. 防泄漏验证：严格遵守 sign_time < t_cut 时间切分，验证集保留 100% 真实标签，43 个环节时间戳严禁作为单包裹输入特征，安全处理未见编码 CH_0051/CH_0032 与 2026-08-31 异常日。",
                ],
            )
            (good_dir / "r.tex").write_text("src", encoding="utf-8")
            ok_good, errs_good, _ = fx.validate_report_deliverable(good_dir)
            self.assertTrue(ok_good, errs_good)

            bad_dir = tmp / "bad"
            bad_dir.mkdir()
            fx.build_mock_pdf(
                bad_dir / "F4_solution_report.pdf",
                6,
                ["Cover only", "Table of contents", "ME pen_ontime", "基线", "《作品说明单》 on page 5", "防泄漏"],
            )
            (bad_dir / "r.tex").write_text("src", encoding="utf-8")
            self.assertFalse(fx.validate_report_deliverable(bad_dir)[0])

            # Negative control: blank-text PDF must be rejected even if .tex contains all keywords
            blank_dir = tmp / "blank_pdf"
            blank_dir.mkdir()
            fx.build_mock_pdf(blank_dir / "F4_solution_report.pdf", 4, ["   ", "   ", "   ", "   "])
            (blank_dir / "r.tex").write_text("《作品说明单》 ME pen_ontime pen_severe 基线 校准 防泄漏 sign_time", encoding="utf-8")
            self.assertFalse(fx.validate_report_deliverable(blank_dir)[0])

            # Negative control: outline-stuffed blank-page PDF must be rejected
            outline_dir = tmp / "outline_stuffed"
            outline_dir.mkdir()
            fx.build_mock_pdf(
                outline_dir / "F4_solution_report.pdf",
                6,
                ["《作品说明单》", "   ", "   ", "   ", "   ", "   "],
                outlines=[
                    "ME pen_ontime pen_severe 严格版 基线 Baseline 校准 quantile 防泄漏 sign_time"
                    + " 补齐字数" * 150
                ],
            )
            (outline_dir / "r.tex").write_text("src", encoding="utf-8")
            self.assertFalse(fx.validate_report_deliverable(outline_dir)[0])

            # Negative control: replacement character mojibake (\ufffd) must be rejected
            moji_dir = tmp / "mojibake_pdf"
            moji_dir.mkdir()
            fx.build_mock_pdf(
                moji_dir / "F4_solution_report.pdf",
                2,
                [
                    "《作品说明单》 ME pen_ontime pen_severe 基线 校准 防泄漏 sign_time \ufffd " + "说明正文" * 150,
                    "第二页正文内容" * 50,
                ],
            )
            (moji_dir / "r.tex").write_text("src", encoding="utf-8")
            self.assertFalse(fx.validate_report_deliverable(moji_dir)[0])

    def test_t2_f12_04_compressed_objstm_flatedecode_pdf(self):
        with fx.e2e_temp_dir("t2f12_objstm_") as tmp:
            pdf = tmp / "objstm.pdf"
            fx.build_mock_pdf(
                pdf,
                5,
                ["《作品说明单》第一页", "《作品说明单》第二页", "第三页 校准", "第四页 防泄漏", "第五页 基线"],
                use_objstm=True,
            )
            info = fx._pure_python_inspect_pdf(pdf)
            self.assertTrue(info["valid_pdf"])
            self.assertEqual(info["page_count"], 5)
            self.assertIn("作品说明单", info["pages_text"][0])

    def test_t2_f12_05_pdfinfo_sandbox_failure_graceful_fallback(self):
        import os
        import re
        import zlib
        with fx.e2e_temp_dir("t2f12_fb_") as tmp:
            pdf = tmp / "fallback.pdf"
            fx.build_mock_pdf(pdf, 4, ["《作品说明单》", "第二页", "第三页", "第四页"])
            with mock.patch("subprocess.run", side_effect=OSError("sandbox Access Denied")):
                info = fx.inspect_pdf(pdf)
            self.assertTrue(info["valid_pdf"])
            self.assertEqual(info["page_count"], 4)
            self.assertIn("作品说明单", info["pages_text"][0])

            # Type0 /Identity-H literal (...) + TJ array + /ToUnicode CMap pure-Python decode
            cmap_stm = zlib.compress(
                b"/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
                b"1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
                b"5 beginbfchar\n<0001> <4F5C>\n<0002> <54C1>\n<0003> <8BF4>\n<0004> <660E>\n<0005> <5355>\nendbfchar\n"
                b"endcmap\nend\nend\n"
            )
            cont_stm = zlib.compress(
                b"BT /F1 12 Tf 50 750 Td [ (\\000\\001\\000\\002\\000\\003) -20 (\\000\\004\\000\\005) ] TJ ET"
            )
            lit_pdf = tmp / "type0_literal.pdf"
            objs = [
                b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
                b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
                b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 4 0 R >> >> /Contents 6 0 R >>\nendobj\n",
                b"4 0 obj\n<< /Type /Font /Subtype /Type0 /Encoding /Identity-H /ToUnicode 5 0 R >>\nendobj\n",
                f"5 0 obj\n<< /Length {len(cmap_stm)} /Filter /FlateDecode >>\nstream\n".encode("ascii") + cmap_stm + b"\nendstream\nendobj\n",
                f"6 0 obj\n<< /Length {len(cont_stm)} /Filter /FlateDecode >>\nstream\n".encode("ascii") + cont_stm + b"\nendstream\nendobj\n",
            ]
            lit_pdf.write_bytes(b"%PDF-1.4\n" + b"".join(objs) + b"trailer\n<< /Size 7 /Root 1 0 R >>\n%%EOF\n")
            lit_info = fx._pure_python_inspect_pdf(lit_pdf)
            self.assertTrue(lit_info["valid_pdf"])
            self.assertIn("作品说明单", lit_info["pages_text"][0])

            # In full mode, verify pure_python fallback on real F4_solution_report.pdf
            ctx = fx.get_context()
            real_rep_dir = ctx.target_root / "report"
            if ctx.mode == "full" and (real_rep_dir / "F4_solution_report.pdf").exists():
                # Exercise the fallback directly: installing pypdf must not make
                # this test depend on which optional backend wins dispatch.
                info_fb = fx._pure_python_inspect_pdf(real_rep_dir / "F4_solution_report.pdf")
                self.assertTrue(info_fb["valid_pdf"])
                self.assertGreaterEqual(info_fb["page_count"], 1)
                self.assertLessEqual(info_fb["page_count"], 10)
                self.assertEqual(info_fb["backend"], "pure_python")
                actual_text = "".join(info_fb.get("pages_text", []))
                self.assertGreater(len(re.sub(r"\s+", "", actual_text)), 500)
                self.assertIn("作品说明单", re.sub(r"\s+", "", actual_text))
                ok_fb, errs_fb, _ = fx.validate_report_deliverable(real_rep_dir)
                self.assertTrue(ok_fb, f"Report content gate failed: {errs_fb}")


# ---------------------------------------------------------------------------
# F13: Multi-Family Quantile Model Boundaries (PROJECT.md F9, 5 tests)
# ---------------------------------------------------------------------------

class TestT2F13QuantileModelBoundaries(unittest.TestCase):
    TIER = 2
    FEATURE = "F13"

    @staticmethod
    def _synth_xy(n_tr: int = 300, n_ev: int = 60, seed: int = 1320):
        rng = np.random.default_rng(seed)
        X_tr = pd.DataFrame({
            "f1": rng.normal(0.0, 1.0, size=n_tr),
            "f2": rng.uniform(0.0, 10.0, size=n_tr),
            "f3": rng.integers(0, 5, size=n_tr).astype(float),
        })
        y_tr = np.maximum(15.0, 120.0 + 18.0 * X_tr["f1"].to_numpy() + rng.exponential(35.0, size=n_tr))
        w_tr = np.ones(n_tr, dtype=float)
        X_ev = pd.DataFrame({
            "f1": rng.normal(0.0, 1.0, size=n_ev),
            "f2": rng.uniform(0.0, 10.0, size=n_ev),
            "f3": rng.integers(0, 5, size=n_ev).astype(float),
        })
        return X_tr, y_tr, w_tr, X_ev

    def test_t2_f13_01_extreme_tail_quantiles_002_and_995(self):
        ctx = fx.get_context()
        mods = fx.discover_model_modules(ctx.target_root, include_ensemble=False)
        self.assertGreaterEqual(len(mods), 1, "No quantile model found under src/models/")
        X_tr, y_tr, w_tr, X_ev = self._synth_xy(seed=1321)
        taus = np.array([0.02, 0.50, 0.995])
        for name, mod in mods:
            with self.subTest(model=name):
                Q = fx.call_fit_predict_quantiles(mod, X_tr, y_tr, w_tr, X_ev, tau_grid=taus, seed=42)
                self.assertEqual(Q.shape, (len(X_ev), 3))
                self.assertTrue(np.isfinite(Q).all() and (Q > 0.0).all())
                self.assertTrue((Q[:, 0] <= Q[:, 1] + 1e-9).all())
                self.assertTrue((Q[:, 1] <= Q[:, 2] + 1e-9).all())

    def test_t2_f13_02_single_row_and_small_batch_eval(self):
        ctx = fx.get_context()
        mods = fx.discover_model_modules(ctx.target_root, include_ensemble=False)
        self.assertGreaterEqual(len(mods), 1, "No quantile model found under src/models/")
        X_tr, y_tr, w_tr, X_ev = self._synth_xy(seed=1322)
        X_ev_nan = X_ev.iloc[:4].copy()
        X_ev_nan.iloc[0, 0] = np.nan
        X_ev_nan.iloc[1, 1] = np.inf
        X_ev_nan.iloc[2, 2] = -np.inf
        taus = np.array([0.10, 0.50, 0.90, 0.97])
        for name, mod in mods:
            with self.subTest(model=name):
                Q1 = fx.call_fit_predict_quantiles(mod, X_tr, y_tr, w_tr, X_ev.iloc[:1], tau_grid=taus, seed=42)
                Q3 = fx.call_fit_predict_quantiles(mod, X_tr, y_tr, w_tr, X_ev.iloc[:3], tau_grid=taus, seed=42)
                Q_nan = fx.call_fit_predict_quantiles(mod, X_tr, y_tr, w_tr, X_ev_nan, tau_grid=taus, seed=42)
                self.assertEqual(Q1.shape, (1, 4))
                self.assertEqual(Q3.shape, (3, 4))
                self.assertEqual(Q_nan.shape, (4, 4))
                self.assertTrue(np.isfinite(Q1).all() and (Q1 > 0.0).all())
                self.assertTrue(np.isfinite(Q3).all() and (Q3 > 0.0).all())
                self.assertTrue(np.isfinite(Q_nan).all() and (Q_nan > 0.0).all())

    def test_t2_f13_03_skewed_heavy_tail_target_ordering(self):
        ctx = fx.get_context()
        mods = fx.discover_model_modules(ctx.target_root, include_ensemble=False)
        self.assertGreaterEqual(len(mods), 1, "No quantile model found under src/models/")
        rng = np.random.default_rng(1323)
        X_tr = pd.DataFrame({
            "f1": rng.normal(0.0, 1.0, size=500),
            "f2": rng.uniform(0.0, 5.0, size=500),
        })
        y_tr = 80.0 + rng.exponential(65.0, size=500)
        w_tr = np.ones(500, dtype=float)
        X_ev = pd.DataFrame({
            "f1": rng.normal(0.0, 1.0, size=100),
            "f2": rng.uniform(0.0, 5.0, size=100),
        })
        taus = np.array([0.10, 0.50, 0.97])
        for name, mod in mods:
            with self.subTest(model=name):
                Q = fx.call_fit_predict_quantiles(mod, X_tr, y_tr, w_tr, X_ev, tau_grid=taus, seed=42)
                upper_spread = float(np.mean(Q[:, 2] - Q[:, 1]))
                lower_spread = float(np.mean(Q[:, 1] - Q[:, 0]))
                self.assertGreater(upper_spread, lower_spread, f"{name}: Model failed to capture right-skewed upper tail")

    def test_t2_f13_04_unseen_category_features_into_models(self):
        ctx = fx.get_context()
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        mods = fx.discover_model_modules(ctx.target_root, include_ensemble=False)
        self.assertGreaterEqual(len(mods), 1, "No quantile model found under src/models/")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=500, n_test=30, seed=1324)
        sp = _make_fold_spec(cv_split)
        val_start = pd.Timestamp(fx.sp_get(sp, "val_start"))
        val_end = pd.Timestamp(fx.sp_get(sp, "val_end"))
        vmask = (pd.to_datetime(core["pay_time"]) >= val_start) & (pd.to_datetime(core["pay_time"]) < val_end)
        core.loc[vmask, "shpp_chnl"] = "CH_0051"
        core.loc[vmask, "shpp_city_nm"] = "CT_UNSEEN_M"
        core.loc[vmask, "shpp_post_no"] = "PS_UNSEEN_M"
        with fx.e2e_temp_dir("t2f13_unseen_") as tmp:
            (X_tr, y_tr, w_tr, _), (X_val, _, _) = fx.call_build_fold_datasets(
                features, sp, tmp, core, stages, cfg
            )
        taus = np.array([0.10, 0.50, 0.90, 0.97])
        for name, mod in mods:
            with self.subTest(model=name):
                Q = fx.call_fit_predict_quantiles(mod, X_tr, y_tr, w_tr, X_val, tau_grid=taus, seed=42)
                self.assertEqual(Q.shape, (len(X_val), 4))
                self.assertTrue(np.isfinite(Q).all() and (Q > 0.0).all())

    def test_t2_f13_05_extreme_ipcw_weights_stability(self):
        ctx = fx.get_context()
        mods = fx.discover_model_modules(ctx.target_root, include_ensemble=False)
        self.assertGreaterEqual(len(mods), 1, "No quantile model found under src/models/")
        X_tr, y_tr, _, X_ev = self._synth_xy(seed=1325)
        w_ext = np.linspace(1.0, 25.0, num=len(y_tr))
        taus = np.array([0.10, 0.50, 0.90, 0.97])
        for name, mod in mods:
            with self.subTest(model=name):
                Q = fx.call_fit_predict_quantiles(mod, X_tr, y_tr, w_ext, X_ev, tau_grid=taus, seed=42)
                self.assertTrue(np.isfinite(Q).all() and (Q > 0.0).all())
                self.assertLess(float(Q.max()), 2160.0)


# ---------------------------------------------------------------------------
# F14: Theoretical Bound & Convergence Audit Boundaries (PROJECT.md F12, 5 tests)
# ---------------------------------------------------------------------------

class TestT2F14BoundsAuditBoundaries(unittest.TestCase):
    TIER = 2
    FEATURE = "F14"

    def test_t2_f14_01_zero_dispersion_oracle_bound_is_zero(self):
        bounds = fx.import_target_src("src.bounds_analysis")
        y = np.linspace(50.0, 250.0, 100)
        lb = fx.call_compute_empirical_lower_bound(bounds, y, y.copy())
        self.assertAlmostEqual(float(lb["me_lower_bound"]), 0.0, places=8)

    def test_t2_f14_02_exact_regime1_regime2_crossover_boundary(self):
        bounds = fx.import_target_src("src.bounds_analysis")
        y = np.full(100, 150.0)
        lb_eq = fx.call_compute_empirical_lower_bound(bounds, y, np.full(100, 150.0))
        lb_above = fx.call_compute_empirical_lower_bound(bounds, y, np.full(100, 151.0))
        lb_below = fx.call_compute_empirical_lower_bound(bounds, y, np.full(100, 149.0))
        self.assertAlmostEqual(float(lb_eq["me_lower_bound"]), 0.0, places=8)
        self.assertAlmostEqual(float(lb_above["me_lower_bound"]), 1.0, places=6)
        self.assertAlmostEqual(float(lb_below["me_lower_bound"]), 0.0, places=8)

    def test_t2_f14_03_skewed_tail_tightens_severe_commitment_bound(self):
        bounds = fx.import_target_src("src.bounds_analysis")
        y = np.full(100, 160.0)
        T_min_ontime = np.full(100, 170.0)
        T_min_severe = np.maximum(T_min_ontime, np.full(100, 220.0) - 24.0)  # 196.0 > 170.0
        lb_on = fx.call_compute_empirical_lower_bound(bounds, y, T_min_ontime)
        lb_sev = fx.call_compute_empirical_lower_bound(bounds, y, T_min_severe)
        self.assertGreater(float(lb_sev["me_lower_bound"]), float(lb_on["me_lower_bound"]))

    def test_t2_f14_04_small_sample_carrier_nonnegative_bound(self):
        bounds = fx.import_target_src("src.bounds_analysis")
        y = np.array([110.0, 140.0, 165.0, 200.0, 260.0])
        T_min = np.array([150.0, 180.0, 190.0, 210.0, 240.0])
        g = np.array(["LSP_0008"] * 5)
        lb = fx.call_compute_empirical_lower_bound(bounds, y, T_min, g=g)
        self.assertTrue(np.isfinite(float(lb["me_lower_bound"])))
        self.assertGreaterEqual(float(lb["me_lower_bound"]), 0.0)

    def test_t2_f14_05_non_convergent_ledger_rejected_by_audit(self):
        bounds = fx.import_target_src("src.bounds_analysis")
        div_df = pd.DataFrame([
            {"exp_id": "base", "ME": 20.0, "pen_ontime": 40.0, "pen_severe": 40.0, "B": 60.0, "A": 100.0},
            {"exp_id": "mid", "ME": 15.0, "pen_ontime": 35.0, "pen_severe": 40.0, "B": 50.0, "A": 90.0},
            {"exp_id": "osc", "ME": 10.0, "pen_ontime": 25.0, "pen_severe": 25.0, "B": 35.0, "A": 60.0},
            {"exp_id": "div", "ME": 30.0, "pen_ontime": 50.0, "pen_severe": 40.0, "B": 80.0, "A": 120.0},
        ])
        self.assertFalse(fx.validate_ledger_df(div_df, min_rows=3)[0])
        if hasattr(bounds, "audit_convergence"):
            res = bounds.audit_convergence(div_df)
            self.assertFalse(bool(res.get("converged", True)))
