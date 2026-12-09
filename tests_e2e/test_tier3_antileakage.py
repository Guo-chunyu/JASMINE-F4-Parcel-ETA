"""Tier 3 E2E Cross-Feature Combinations & Anti-Leakage Verification (14 tests)."""
from __future__ import annotations

import shutil
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import e2e_fixtures as fx
from test_tier1_features import _make_fold_spec, _safe_eval_predictions


class TestTier3AntiLeakage(unittest.TestCase):
    TIER = 3
    FEATURE = "T3_AntiLeakage"

    def test_t3_01_temporal_cutoff_strict_lt_and_boundary(self):
        cv_split = fx.import_target_src("src.cv_split")
        splits = cv_split.get_temporal_splits()
        self.assertGreaterEqual(len(splits), 1)
        for sp in splits:
            t_cut = pd.Timestamp(sp["t_cut"] if isinstance(sp, dict) else sp.t_cut)
            val_start = pd.Timestamp(sp["val_start"] if isinstance(sp, dict) else sp.val_start)
            val_end = pd.Timestamp(sp["val_end"] if isinstance(sp, dict) else sp.val_end)
            self.assertLessEqual(t_cut, val_start)
            self.assertLess(val_start, val_end)

        t_cut = pd.Timestamp("2026-09-05 00:00:00")
        df = pd.DataFrame({
            "pkg_no": [f"PKG_{i:012X}" for i in range(4)],
            "pay_time": [pd.Timestamp("2026-08-25")] * 4,
            "sign_time": [
                t_cut - pd.Timedelta(seconds=1),
                t_cut,
                t_cut + pd.Timedelta(seconds=1),
                t_cut + pd.Timedelta(days=5),
            ],
            "y_total_hours": [263.9, 264.0, 264.1, 384.0],
        })
        res = fx.to_pandas_df(cv_split.filter_train_by_cutoff(df, t_cut))
        self.assertEqual(list(res["pkg_no"]), ["PKG_000000000000"])
        self.assertTrue((pd.to_datetime(res["sign_time"]) < t_cut).all())

        if fx.get_context().mode == "preflight":
            # Negative control: leaky <= t_cut would retain row 1
            leaky_res = df.loc[pd.to_datetime(df["sign_time"]) <= t_cut]
            self.assertFalse((pd.to_datetime(leaky_res["sign_time"]) < t_cut).all())

    def test_t3_02_val_slice_retains_uncensored_slow_packages(self):
        cv_split = fx.import_target_src("src.cv_split")
        vs = pd.Timestamp("2026-09-05 00:00:00")
        ve = pd.Timestamp("2026-09-14 00:00:00")
        df = pd.DataFrame({
            "pkg_no": ["PKG_000000000001", "PKG_000000000002", "PKG_000000000003", "PKG_000000000004"],
            "pay_time": [vs - pd.Timedelta(seconds=1), vs, vs + pd.Timedelta(days=2), ve],
            "sign_time": [vs + pd.Timedelta(days=2), vs + pd.Timedelta(days=1), ve + pd.Timedelta(days=30), ve + pd.Timedelta(days=5)],
            "y_total_hours": [48.0, 24.0, 1800.0, 120.0],
        })
        val = fx.to_pandas_df(cv_split.get_val_slice(df, vs, ve))
        self.assertEqual(set(val["pkg_no"]), {"PKG_000000000002", "PKG_000000000003"})
        self.assertIn("PKG_000000000003", set(val["pkg_no"]))

        if fx.get_context().mode == "preflight":
            # Negative control: censoring val by sign_time < ve drops slow 1800h package
            leaky_val = val.loc[pd.to_datetime(val["sign_time"]) < ve]
            self.assertNotIn("PKG_000000000003", set(leaky_val["pkg_no"]))

    def test_t3_03_future_signed_train_poison_invariance(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=600, n_test=40, seed=303)
        sp = _make_fold_spec(cv_split, "2026-09-05 00:00:00", "2026-09-05 00:00:00", "2026-09-14 00:00:00")

        # Build adversarial rows with pay_time < t_cut BUT sign_time >= t_cut and extreme y / stage values
        n_adv = 120
        adv_core = core.iloc[:n_adv].copy().reset_index(drop=True)
        adv_stages = stages.iloc[:n_adv].copy().reset_index(drop=True)
        adv_core["pkg_no"] = [f"PKG_BAD00000{i:04X}" for i in range(n_adv)]
        adv_stages["pkg_no"] = adv_core["pkg_no"]
        adv_core["pay_time"] = pd.Timestamp("2026-08-20 00:00:00")
        adv_core["issue_time"] = pd.Timestamp("2026-08-20 01:00:00")
        adv_core["sign_time"] = pd.Timestamp("2026-09-25 00:00:00")
        adv_core["y_total_hours"] = 1999.0
        adv_stages["pay_time"] = adv_core["pay_time"]
        adv_stages["sign_time"] = adv_core["sign_time"]
        adv_stages["pack_time"] = pd.Timestamp("2026-09-24 00:00:00")

        core_poison = pd.concat([core, adv_core], ignore_index=True)
        stages_poison = pd.concat([stages, adv_stages], ignore_index=True)
        # Keep the same already-arrived payment cohort in both worlds: the new
        # IPCW denominator legitimately uses these known orders, not their future
        # labels. Poison only outcomes/stages that are unavailable at the cutoff.
        core_reference = core_poison.copy()
        stages_reference = stages_poison.copy()
        adv_mask = core_reference["pkg_no"].astype(str).str.startswith("PKG_BAD")
        core_reference.loc[adv_mask, "sign_time"] = pd.Timestamp("2026-09-15")
        core_reference.loc[adv_mask, "y_total_hours"] = 624.0
        stages_reference.loc[adv_mask, "sign_time"] = pd.Timestamp("2026-09-15")
        stages_reference.loc[adv_mask, "pack_time"] = pd.Timestamp("2026-09-14")

        with fx.e2e_temp_dir("t3_03a_") as t1, fx.e2e_temp_dir("t3_03b_") as t2:
            (X_tr1, y_tr1, w_tr1, _), (X_val1, y_val1, _) = fx.call_build_fold_datasets(features, sp, t1, core_reference, stages_reference, cfg)
            (X_tr2, y_tr2, w_tr2, _), (X_val2, y_val2, _) = fx.call_build_fold_datasets(features, sp, t2, core_poison, stages_poison, cfg)

        pd.testing.assert_frame_equal(X_tr1, X_tr2)
        np.testing.assert_array_equal(y_tr1, y_tr2)
        np.testing.assert_array_equal(w_tr1, w_tr2)
        pd.testing.assert_frame_equal(X_val1, X_val2)
        np.testing.assert_array_equal(y_val1, y_val2)

    def test_t3_04_stage_stats_strict_causality_and_inversions(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        stage_stats = fx.import_target_src("src.stage_stats")
        t_cut = pd.Timestamp("2026-09-05 00:00:00")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=500, n_test=20, seed=304)

        # (a) Rows with pack_time < t_cut but sign_time >= t_cut must NOT enter causal aggregates
        post_mask = pd.to_datetime(core["sign_time"]) >= t_cut
        stages_a = stages.copy()
        stages_a.loc[post_mask, "pack_time"] = pd.Timestamp("2026-09-04 23:59:00")
        stages_b = stages.copy()
        stages_b.loc[post_mask, "pack_time"] = pd.Timestamp("2026-08-01 00:00:00")

        if hasattr(stage_stats, "compute_causal_stage_stats"):
            r1 = stage_stats.compute_causal_stage_stats(core, stages_a, t_cut)
            r2 = stage_stats.compute_causal_stage_stats(core, stages_b, t_cut)
            if isinstance(r1, dict) and "carrier_stats" in r1:
                pd.testing.assert_frame_equal(fx.to_pandas_df(r1["carrier_stats"]), fx.to_pandas_df(r2["carrier_stats"]))

        sp = _make_fold_spec(cv_split, "2026-09-05 00:00:00", "2026-09-05 00:00:00", "2026-09-14 00:00:00")
        with fx.e2e_temp_dir("t3_04a_") as t1, fx.e2e_temp_dir("t3_04b_") as t2:
            (_, _, _, _), (X_val1, _, _) = fx.call_build_fold_datasets(features, sp, t1, core, stages_a, cfg)
            (_, _, _, _), (X_val2, _, _) = fx.call_build_fold_datasets(features, sp, t2, core, stages_b, cfg)
        pd.testing.assert_frame_equal(X_val1, X_val2)

        # (b) Recording inversions < issue_time + (c) all-null cols
        stages_inv = stages.copy()
        stages_inv.loc[:50, "pack_time"] = pd.to_datetime(core.loc[:50, "issue_time"]) - pd.Timedelta(hours=2)
        for col in fx.ALL_NULL_STAGE_COLS:
            stages_inv[col] = pd.NaT
        if hasattr(stage_stats, "compute_causal_stage_stats"):
            r_inv = stage_stats.compute_causal_stage_stats(core, stages_inv, t_cut)
            if isinstance(r_inv, dict) and "carrier_stats" in r_inv:
                cs = fx.to_pandas_df(r_inv["carrier_stats"])
                num_df = cs.select_dtypes(include=[np.number])
                self.assertTrue(np.isfinite(num_df.to_numpy(dtype=float)).all())
                for col in num_df.columns:
                    if fx.is_nonnegative_stage_stat_col(str(col)):
                        self.assertTrue((num_df[col].to_numpy(dtype=float) >= 0.0).all(), f"Negative {col}")
        with fx.e2e_temp_dir("t3_04inv_") as t3:
            (X_tr_inv, _, _, _), (X_val_inv, _, _) = fx.call_build_fold_datasets(features, sp, t3, core, stages_inv, cfg)
        self.assertTrue(np.isfinite(X_tr_inv.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())
        self.assertTrue(np.isfinite(X_val_inv.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())

    def test_t3_05_ast_static_scan_43_stage_ban_in_src(self):
        ctx = fx.get_context()
        src_dir = ctx.target_root / "src"
        ok, violations = fx.scan_src_antileakage(src_dir)
        self.assertTrue(ok, f"AST anti-leakage violations in {src_dir}: {violations}")

        if ctx.mode == "preflight":
            # 3 Negative-control canaries verifying the AST scanner detects leakage
            with fx.e2e_temp_dir("t3_05_neg_") as tmp:
                # Canary A: features.py reads df["pack_time"]
                bad_a = tmp / "neg_a"
                shutil.copytree(src_dir, bad_a)
                (bad_a / "features.py").write_text('def leak(df):\n    return df["pack_time"]\n', encoding="utf-8")
                ok_a, _ = fx.scan_src_antileakage(bad_a)
                self.assertFalse(ok_a, "Scanner failed to detect features.py accessing pack_time")

                # Canary B: models/lgbm.py accesses sign_time
                bad_b = tmp / "neg_b"
                shutil.copytree(src_dir, bad_b)
                (bad_b / "models" / "lgbm.py").write_text('def leak(df):\n    return df["sign_time"]\n', encoding="utf-8")
                ok_b, _ = fx.scan_src_antileakage(bad_b)
                self.assertFalse(ok_b, "Scanner failed to detect models/lgbm.py accessing sign_time")

                # Canary C: stage_stats.py performs an unfiltered merge on pkg_no (true leakage)
                bad_c = tmp / "neg_c"
                shutil.copytree(src_dir, bad_c)
                (bad_c / "stage_stats.py").write_text(
                    'def bad(a, b, t_cut):\n    m = a.merge(b, on="pkg_no")\n    return m.groupby("lgs_company_nm").mean()\n',
                    encoding="utf-8",
                )
                ok_c, _ = fx.scan_src_antileakage(bad_c)
                self.assertFalse(ok_c, "Scanner failed to detect unfiltered merge on pkg_no in stage_stats.py")

                # Positive control: pre-cutoff (< t_cut) merge on pkg_no followed by groupby/agg is valid
                good_c = tmp / "pos_c"
                shutil.copytree(src_dir, good_c)
                (good_c / "stage_stats.py").write_text(
                    'def good(a, b, t_cut):\n'
                    '    a_pre = a[a["sign_time"] < t_cut]\n'
                    '    b_pre = b[b["sign_time"] < t_cut]\n'
                    '    m = a_pre.merge(b_pre[["pkg_no", "lgs_company_nm"]], on="pkg_no")\n'
                    '    return m.groupby("lgs_company_nm").agg({"pack_time": "count"})\n',
                    encoding="utf-8",
                )
                ok_pos, pos_v = fx.scan_src_antileakage(good_c)
                self.assertTrue(ok_pos, f"Scanner falsely flagged causal pre-cutoff stage_stats merge: {pos_v}")

    def test_t3_06_runtime_val_stage_column_absence_and_poison_invariance(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=500, n_test=30, seed=306)
        sp = _make_fold_spec(cv_split, "2026-09-05 00:00:00", "2026-09-05 00:00:00", "2026-09-14 00:00:00")

        val_start = pd.Timestamp(fx.sp_get(sp, "val_start"))
        val_end = pd.Timestamp(fx.sp_get(sp, "val_end"))
        val_mask = (pd.to_datetime(core["pay_time"]) >= val_start) & (pd.to_datetime(core["pay_time"]) < val_end)
        val_pkgs = set(core.loc[val_mask, "pkg_no"])

        # Poison all stage columns on validation packages in train_stages AND sign_time/y_total_hours in core
        stages_poisoned = stages.copy()
        p_mask = stages_poisoned["pkg_no"].isin(val_pkgs)
        for scol in fx.STAGE_43_COLS:
            stages_poisoned.loc[p_mask, scol] = pd.Timestamp("2099-12-31 00:00:00")

        core_poisoned = core.copy()
        core_poisoned.loc[val_mask, "sign_time"] = pd.Timestamp("2099-12-31 00:00:00")
        core_poisoned.loc[val_mask, "y_total_hours"] = 9999.0

        # Also test stripped validation rows (train_stages completely excludes validation pkg_nos)
        stages_stripped = stages.loc[~p_mask].copy().reset_index(drop=True)

        with fx.e2e_temp_dir("t3_06a_") as t1, fx.e2e_temp_dir("t3_06b_") as t2:
            (_, _, _, _), (X_val_stripped, _, _) = fx.call_build_fold_datasets(
                features, sp, t1, core, stages_stripped, cfg
            )
            (_, _, _, _), (X_val_poisoned, _, _) = fx.call_build_fold_datasets(
                features, sp, t2, core_poisoned, stages_poisoned, cfg
            )

        forbidden = set(fx.STAGE_43_COLS) | {"y_total_hours"}
        self.assertTrue(set(X_val_stripped.columns).isdisjoint(forbidden))
        pd.testing.assert_frame_equal(X_val_stripped, X_val_poisoned)

    def test_t3_07_runtime_predict_test_zero_stage_dependency(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, test_df = fx.generate_synthetic_raw_frames(n_train=500, n_test=80, seed=307)
        sp = _make_fold_spec(cv_split, "2026-09-21 00:00:00", "2026-09-21 00:00:00", "2026-09-30 00:00:00")
        t_cut = pd.Timestamp(fx.sp_get(sp, "t_cut"))

        # Append test rows (which have ONLY 23 cols — zero stage cols, zero sign_time/y_total_hours on test!)
        test_as_val = test_df.copy()
        test_as_val["sign_time"] = pd.Timestamp("2026-10-15 00:00:00")
        test_as_val["y_total_hours"] = 200.0
        combined = pd.concat([core, test_as_val], ignore_index=True)

        combined2 = combined.copy()
        val_or_test_mask = pd.to_datetime(combined2["pay_time"]) >= t_cut
        combined2.loc[val_or_test_mask, "sign_time"] = pd.Timestamp("2099-11-11 00:00:00")
        combined2.loc[val_or_test_mask, "y_total_hours"] = 1999.0

        with fx.e2e_temp_dir("t3_07a_") as t1, fx.e2e_temp_dir("t3_07b_") as t2:
            (X_tr1, _, _, _), (X_te1, _, _) = fx.call_build_fold_datasets(features, sp, t1, combined, stages, cfg)
            # Mutate stages on post-cutoff rows + val/test core labels/sign_time (zero effect on test features)
            stages2 = stages.copy()
            stages2.loc[pd.to_datetime(stages2["sign_time"]) >= t_cut, "pack_time"] = pd.Timestamp("2099-01-01")
            (X_tr2, _, _, _), (X_te2, _, _) = fx.call_build_fold_datasets(features, sp, t2, combined2, stages2, cfg)

        self.assertEqual(list(X_tr1.columns), list(X_te1.columns))
        self.assertEqual(len(X_te1), len(test_df))
        pd.testing.assert_frame_equal(X_te1, X_te2)
        self.assertTrue(np.isfinite(X_te1.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())

    def test_t3_08_combo_unseen_channel_city_post_with_carrier_constraint(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        cal = fx.import_target_src("src.calibrate")
        oracle = fx.F4ZipOracle()
        score_fn, _ = oracle.load_official_scorer()

        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=700, n_test=40, seed=308)
        sp = _make_fold_spec(cv_split, "2026-09-05 00:00:00", "2026-09-05 00:00:00", "2026-09-14 00:00:00")
        val_start = pd.Timestamp(fx.sp_get(sp, "val_start"))
        val_end = pd.Timestamp(fx.sp_get(sp, "val_end"))
        val_mask = (pd.to_datetime(core["pay_time"]) >= val_start) & (pd.to_datetime(core["pay_time"]) < val_end)
        core.loc[val_mask & (core["lgs_company_nm"] == "LSP_0001"), "shpp_chnl"] = "CH_0051"
        core.loc[val_mask & (core["lgs_company_nm"] == "LSP_0005"), "shpp_chnl"] = "CH_0032"
        core.loc[val_mask, "shpp_city_nm"] = "CT_UNSEEN_COMBO"
        core.loc[val_mask, "shpp_post_no"] = "PS_UNSEEN_COMBO"

        with fx.e2e_temp_dir("t3_08_") as tmp:
            (X_tr, y_tr, _, meta_tr), (X_val, y_val, meta_val) = fx.call_build_fold_datasets(
                features, sp, tmp, core, stages, cfg
            )
        self.assertTrue(np.isfinite(X_val.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())

        taus = np.array([0.10, 0.50, 0.90, 0.97, 0.99])
        from scipy.stats import norm
        z = norm.ppf(taus)
        Q_tr = np.maximum(10.0, y_tr.mean() + 35.0 * z[None, :])
        Q_tr = np.repeat(Q_tr, len(meta_tr), axis=0)
        Q_val = np.repeat(np.maximum(10.0, y_tr.mean() + 35.0 * z[None, :]), len(meta_val), axis=0)

        T_pred = fx.call_calibrate_and_optimize(
            cal, Q_tr, taus, np.full(len(meta_tr), y_tr.mean()), meta_tr, y_tr,
            Q_val, np.full(len(meta_val), y_tr.mean()), meta_val, cfg,
        )
        self.assertTrue(np.isfinite(T_pred).all() and (T_pred > 0.0).all())
        res = score_fn(meta_val["lgs_company_nm"].to_numpy(), y_val, T_pred)
        self.assertTrue(np.isfinite(res["A"]))

    def test_t3_09_combo_censoring_weights_cutoff_and_anomaly_day(self):
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=600, n_test=30, seed=309)
        sp = _make_fold_spec(cv_split, "2026-09-02 00:00:00", "2026-09-02 00:00:00", "2026-09-11 00:00:00")
        with fx.e2e_temp_dir("t3_09_") as tmp:
            (X_tr, _, w_tr, _), (X_val, _, _) = fx.call_build_fold_datasets(features, sp, tmp, core, stages, cfg)
        self.assertEqual(len(w_tr), len(X_tr))
        self.assertTrue(np.isfinite(w_tr).all() and (w_tr > 0.0).all())
        self.assertTrue(np.isfinite(X_tr.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())
        self.assertTrue(np.isfinite(X_val.select_dtypes(include=[np.number]).to_numpy(dtype=float)).all())

    def test_t3_10_combo_quantile_cdf_monotonicity_and_bounds(self):
        cal = fx.import_target_src("src.calibrate")
        cfg = fx.import_target_src("src.config")
        taus = np.array([0.05, 0.25, 0.50, 0.75, 0.90, 0.97])
        Q_cross = np.repeat(np.array([[90.0, 140.0, 130.0, 160.0, 210.0, 195.0]]), 60, axis=0)
        ev = fx.make_cdf_evaluator(cal, Q_cross, taus)
        t_grid = np.array([10.0, 100.0, 135.0, 180.0, 250.0, 500.0])
        vals = np.column_stack([ev(np.full(60, t)) for t in t_grid])
        self.assertTrue(((vals >= 0.0) & (vals <= 1.0)).all())
        self.assertTrue((np.diff(vals, axis=1) >= -1e-12).all())

        meta = pd.DataFrame({"pkg_no": [f"PKG_{i:012X}" for i in range(60)], "lgs_company_nm": ["LSP_0006"] * 60})
        y = np.linspace(80.0, 210.0, 60)
        T = fx.call_calibrate_and_optimize(
            cal, Q_cross, taus, np.full(60, 145.0), meta, y,
            Q_cross, np.full(60, 145.0), meta, cfg,
        )
        self.assertTrue(np.isfinite(T).all() and (T > 0.0).all())

    def test_t3_11_combo_small_vs_large_carrier_asymmetric_sla(self):
        cal = fx.import_target_src("src.calibrate")
        cfg = fx.import_target_src("src.config")
        oracle = fx.F4ZipOracle()
        score_fn, _ = oracle.load_official_scorer()

        rng = np.random.default_rng(311)
        counts = {"LSP_0006": 500, "LSP_0002": 200, "LSP_0007": 180, "LSP_0003": 100,
                  "LSP_0004": 60, "LSP_0001": 50, "LSP_0005": 40, "LSP_0008": 35}
        sds = {"LSP_0006": 28.0, "LSP_0002": 30.0, "LSP_0007": 25.0, "LSP_0003": 26.0,
               "LSP_0004": 110.0, "LSP_0001": 22.0, "LSP_0005": 28.0, "LSP_0008": 45.0}
        taus = np.array([0.05, 0.25, 0.50, 0.75, 0.90, 0.97, 0.99])
        from scipy.stats import norm
        z = norm.ppf(taus)

        g_list, y_list, Q_list, mu_list = [], [], [], []
        for g, n_g in counts.items():
            mu_g = 220.0 if g == "LSP_0004" else 160.0
            sd_g = sds[g]
            y_g = np.maximum(20.0, mu_g + rng.normal(0.0, sd_g, size=n_g))
            Q_g = np.maximum(15.0, mu_g + sd_g * z[None, :])
            g_list.extend([g] * n_g)
            y_list.append(y_g)
            Q_list.append(np.repeat(Q_g, n_g, axis=0))
            mu_list.extend([mu_g] * n_g)

        g_arr = np.array(g_list)
        y_arr = np.concatenate(y_list)
        Q_arr = np.vstack(Q_list)
        mu_arr = np.array(mu_list)
        meta = pd.DataFrame({"pkg_no": [f"PKG_{i:012X}" for i in range(len(y_arr))], "lgs_company_nm": g_arr})

        T_opt = fx.call_calibrate_and_optimize(
            cal, Q_arr, taus, mu_arr, meta, y_arr,
            Q_arr, mu_arr, meta, cfg,
        )
        res_opt = score_fn(g_arr, y_arr, T_opt)
        res_mean = score_fn(g_arr, y_arr, mu_arr)
        self.assertLess(res_opt["A"], res_mean["A"])
        self.assertLessEqual(res_opt["pen_ontime"] + res_opt["pen_severe"], 15.0)

    def test_t3_12_cross_check_oof_vs_score_py_and_ledger(self):
        ctx = fx.get_context()
        oracle = fx.F4ZipOracle()
        ledger_path = ctx.target_root / "experiments" / "ledger.csv"
        art_dir = ctx.target_root / "experiments" / "artifacts"
        self.assertTrue(ledger_path.exists(), f"Missing ledger.csv: {ledger_path}")
        ledger = pd.read_csv(ledger_path)
        truth_df, pred_df = fx.discover_oof_artifacts(art_dir)

        with fx.e2e_temp_dir("t3_12_") as tmp:
            t_csv = tmp / "truth.csv"
            p_csv = tmp / "pred.csv"
            truth_df.to_csv(t_csv, index=False)
            pred_df.to_csv(p_csv, index=False)
            rc, out, err, metrics = oracle.run_score_py_cli(t_csv, p_csv)
        self.assertEqual(rc, 0, f"tools/score.py failed: {out} {err}")

        # Match against Final row (or minimum-A row if final is best)
        final_row = ledger.iloc[-1]
        best_idx = pd.to_numeric(ledger["A"]).idxmin()
        best_row = ledger.loc[best_idx]
        matches_final = abs(float(final_row["A"]) - metrics["A"]) < 1e-2
        matches_best = abs(float(best_row["A"]) - metrics["A"]) < 1e-2
        self.assertTrue(
            matches_final or matches_best,
            f"OOF score.py A={metrics['A']} does not match ledger final={final_row['A']} or best={best_row['A']}",
        )
        self.assertLess(abs(metrics["B"] - (metrics["ME"] + metrics["pen_ontime"])), 1e-3)
        self.assertLess(abs(metrics["A"] - (metrics["B"] + metrics["pen_severe"])), 1e-3)

    def test_t3_13_cross_check_submission_vs_test_202609_covariates(self):
        ctx = fx.get_context()
        sub_path = ctx.target_root / "outputs" / "submission.csv"
        self.assertTrue(sub_path.exists(), f"Missing submission.csv: {sub_path}")
        sub_df = pd.read_csv(sub_path, dtype={"pkg_no": str})
        test_meta, _ = fx.F4ZipOracle().get_test_ids_and_carriers()
        merged = test_meta.merge(sub_df, on="pkg_no", how="inner")
        self.assertEqual(len(merged), fx.EXPECTED_TEST_ROW_COUNT)

        carrier_counts = merged["lgs_company_nm"].value_counts().to_dict()
        self.assertEqual(carrier_counts, fx.EXPECTED_TEST_CARRIER_COUNTS)
        for g in fx.CARRIERS_8:
            g_vals = pd.to_numeric(merged.loc[merged["lgs_company_nm"] == g, "pred_hours"]).to_numpy(dtype=float)
            self.assertTrue(np.isfinite(g_vals).all() and (g_vals > 0.0).all())
            self.assertGreater(float(np.std(g_vals)), 1.0, f"Constant predictions for {g}")

        for ch, (expected_carrier, expected_cnt) in fx.UNSEEN_TEST_CHANNELS.items():
            ch_df = merged.loc[merged["shpp_chnl"] == ch]
            self.assertEqual(len(ch_df), expected_cnt)
            self.assertEqual(set(ch_df["lgs_company_nm"]), {expected_carrier})
            ch_vals = pd.to_numeric(ch_df["pred_hours"]).to_numpy(dtype=float)
            self.assertTrue(np.isfinite(ch_vals).all() and (ch_vals > 0.0).all())
            self.assertGreater(float(np.std(ch_vals)), 0.01)

        m4 = float(merged.loc[merged["lgs_company_nm"] == "LSP_0004", "pred_hours"].mean())
        m1 = float(merged.loc[merged["lgs_company_nm"] == "LSP_0001", "pred_hours"].mean())
        self.assertGreater(m4, m1, f"Expected LSP_0004 mean ({m4}) > LSP_0001 mean ({m1})")

    def test_t3_14_combo_schema_parity_pay_issue_lag_and_target_identity(self):
        ctx = fx.get_context()
        proc = ctx.target_root / "data" / "processed"
        core_cols, _ = fx.read_parquet_schema_and_count(proc / "train_core.parquet")
        test_cols, _ = fx.read_parquet_schema_and_count(proc / "test.parquet")

        self.assertEqual(list(test_cols), list(fx.SHARED_23_COLS))
        self.assertTrue(set(test_cols).isdisjoint(set(fx.STAGE_43_COLS) | {"y_total_hours"}))
        self.assertTrue(set(fx.SHARED_23_COLS).issubset(set(core_cols)))
        self.assertIn("sign_time", core_cols)
        self.assertIn("y_total_hours", core_cols)

        core = fx.read_table_auto(
            proc / "train_core.parquet",
            columns=["pay_time", "issue_time", "sign_time", "y_total_hours"],
            max_rows=20_000,
        )
        pay = pd.to_datetime(core["pay_time"])
        issue = pd.to_datetime(core["issue_time"])
        sign = pd.to_datetime(core["sign_time"])
        y = pd.to_numeric(core["y_total_hours"]).to_numpy(dtype=float)
        self.assertTrue((issue >= pay).all())
        self.assertTrue(((y > 0.0) & (y < 2160.0)).all())
        calc_h = (sign - pay).dt.total_seconds().to_numpy(dtype=float) / 3600.0
        self.assertLess(float(np.max(np.abs(y - calc_h))), 1e-2)
