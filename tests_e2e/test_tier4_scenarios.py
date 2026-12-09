"""Tier 4 E2E Real-World Application & Deliverable Acceptance Scenarios (7 scenarios)."""
from __future__ import annotations

import ast
import shutil
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import e2e_fixtures as fx
from test_tier1_features import _make_fold_spec


class TestTier4Scenarios(unittest.TestCase):
    TIER = 4
    FEATURE = "T4_Scenarios"

    def test_t4_01_scenario_1_e2e_validation_and_score_py_consistency(self):
        ctx = fx.get_context()
        oracle = fx.F4ZipOracle()
        official_score_fn, score_py_src = oracle.load_official_scorer()

        score_candidates: list[Path] = []
        try:
            cfg_mod = fx.import_target_src("src.config")
            cfg_score = getattr(cfg_mod, "SCORE_SCRIPT_PATH", None)
            if cfg_score is not None:
                p_cfg = Path(cfg_score)
                if ctx.target_root.resolve() in p_cfg.resolve().parents:
                    score_candidates.append(p_cfg)
        except Exception:
            pass
        score_candidates.extend([
            ctx.target_root / "data" / "raw" / "F4_包裹何时到_资料包" / "tools" / "score.py",
            ctx.target_root / "data" / "raw" / "tools" / "score.py",
        ])
        raw_dir = ctx.target_root / "data" / "raw"
        if raw_dir.exists():
            for found in sorted(raw_dir.rglob("score.py")):
                if found not in score_candidates:
                    score_candidates.append(found)

        extracted_score = next((p for p in score_candidates if p.exists()), None)
        if extracted_score is not None:
            self.assertEqual(
                extracted_score.read_text(encoding="utf-8").replace("\r\n", "\n"),
                score_py_src.replace("\r\n", "\n"),
                f"Extracted tools/score.py at {extracted_score} differs from F4.zip",
            )
        elif ctx.mode == "full":
            self.fail(f"Missing extracted official scorer; checked {[str(p) for p in score_candidates]}")

        art_dir = ctx.target_root / "experiments" / "artifacts"
        ledger_path = ctx.target_root / "experiments" / "ledger.csv"
        self.assertTrue(ledger_path.exists(), f"Missing ledger.csv: {ledger_path}")
        ledger = pd.read_csv(ledger_path)
        truth_df, pred_df = fx.discover_oof_artifacts(art_dir)

        with fx.e2e_temp_dir("t4_01_") as tmp:
            t_csv = tmp / "oof_truth.csv"
            p_csv = tmp / "oof_pred.csv"
            truth_df.to_csv(t_csv, index=False)
            pred_df.to_csv(p_csv, index=False)
            rc, out, err, cli_metrics = oracle.run_score_py_cli(t_csv, p_csv)

            self.assertEqual(rc, 0, f"tools/score.py failed: {out} {err}")
            merged = truth_df.merge(pred_df, on="pkg_no")
            py_metrics = official_score_fn(merged["lgs_company_nm"], merged["y_total_hours"], merged["pred_hours"])
            for k in ("ME", "pen_ontime", "pen_severe", "B", "A"):
                self.assertAlmostEqual(cli_metrics[k], float(py_metrics[k]), delta=1e-2)

            final_row = ledger.iloc[-1]
            best_idx = int(pd.to_numeric(ledger["A"]).idxmin())
            best_row = ledger.loc[best_idx]
            matched_row = (
                final_row
                if abs(cli_metrics["A"] - float(final_row["A"])) < 1e-2
                else (best_row if abs(cli_metrics["A"] - float(best_row["A"])) < 1e-2 else None)
            )
            self.assertIsNotNone(
                matched_row,
                f"score.py A={cli_metrics['A']} mismatched ledger final={float(final_row['A'])}/best={float(best_row['A'])}",
            )
            for k in ("ME", "pen_ontime", "pen_severe", "B", "A"):
                self.assertAlmostEqual(cli_metrics[k], float(matched_row[k]), delta=1e-2)

            # Negative control: score.py CLI must exit 1 on duplicate pkg_no / zero pred_hours
            bad_csv = tmp / "bad_pred.csv"
            bad_df = pred_df.iloc[:5].copy()
            bad_df.iloc[1, 0] = bad_df.iloc[0, 0]
            bad_df.iloc[0, 1] = 0.0
            bad_df.to_csv(bad_csv, index=False)
            bad_rc, _, _, _ = oracle.run_score_py_cli(t_csv, bad_csv)
            self.assertEqual(bad_rc, 1)

    def test_t4_02_scenario_2_ledger_convergence_and_lower_bound_audit(self):
        ctx = fx.get_context()
        ledger_path = ctx.target_root / "experiments" / "ledger.csv"
        self.assertTrue(ledger_path.exists(), f"Missing ledger.csv: {ledger_path}")
        df = pd.read_csv(ledger_path)
        ok, errs = fx.validate_ledger_df(df, min_rows=3)
        self.assertTrue(ok, f"Ledger validation failed: {errs}")

        a = pd.to_numeric(df["A"]).to_numpy(dtype=float)
        pen_total = (pd.to_numeric(df["pen_ontime"]) + pd.to_numeric(df["pen_severe"])).to_numpy(dtype=float)
        self.assertLess(a[-1], a[0])
        self.assertLessEqual(pen_total[-1], pen_total[0])

        bounds = fx.import_target_src("src.bounds_analysis")
        audit_now = bounds.audit_convergence(df)
        self.assertFalse(audit_now["converged"])
        self.assertFalse(audit_now["optimality_proven"])
        self.assertIn("ledger_stable", audit_now)

        # Verify bounds_analysis and artifacts convergence evidence exist
        art_dir = ctx.target_root / "experiments" / "artifacts"
        bounds_py = ctx.target_root / "src" / "bounds_analysis.py"
        self.assertTrue(bounds_py.exists(), f"Missing src/bounds_analysis.py: {bounds_py}")
        self.assertTrue(any(art_dir.iterdir()), f"Missing convergence artifacts in {art_dir}")

        if ctx.mode == "preflight":
            bad_ledger = pd.DataFrame([
                {"exp_id": "base", "ME": 10.0, "pen_ontime": 10.0, "pen_severe": 5.0, "B": 20.0, "A": 25.0},
                {"exp_id": "mid", "ME": 15.0, "pen_ontime": 10.0, "pen_severe": 5.0, "B": 25.0, "A": 30.0},
                {"exp_id": "final", "ME": 20.0, "pen_ontime": 10.0, "pen_severe": 5.0, "B": 30.0, "A": 35.0},
            ])
            self.assertFalse(fx.validate_ledger_df(bad_ledger, min_rows=3)[0])

    def test_t4_03_scenario_3_reproducibility_and_zero_leakage_pipeline(self):
        ctx = fx.get_context()
        src_dir = ctx.target_root / "src"
        for mod_file in ("data_prep.py", "run_baseline.py", "train_pipeline.py", "predict_test.py"):
            p = src_dir / mod_file
            self.assertTrue(p.exists(), f"Missing entry point: {p}")
            ast.parse(p.read_text(encoding="utf-8"), filename=str(p))
            proc = fx.run_cli(["-m", f"src.{p.stem}", "--help"])
            self.assertEqual(proc.returncode, 0, proc.stderr)

        ok_ast, violations = fx.scan_src_antileakage(src_dir)
        self.assertTrue(ok_ast, f"AST anti-leakage violations: {violations}")

        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        cal = fx.import_target_src("src.calibrate")
        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=600, n_test=40, seed=4030)
        sp = _make_fold_spec(cv_split, "2026-09-05 00:00:00", "2026-09-05 00:00:00", "2026-09-14 00:00:00")

        def _run_once(tmp_dir: Path):
            (X_tr, y_tr, w_tr, meta_tr), (X_val, y_val, meta_val) = fx.call_build_fold_datasets(
                features, sp, tmp_dir, core, stages, cfg
            )
            taus = np.array([0.10, 0.50, 0.90, 0.97])
            from scipy.stats import norm
            z = norm.ppf(taus)
            Q_tr = np.repeat(np.maximum(10.0, y_tr.mean() + 30.0 * z[None, :]), len(meta_tr), axis=0)
            Q_val = np.repeat(np.maximum(10.0, y_tr.mean() + 30.0 * z[None, :]), len(meta_val), axis=0)
            T_pred = fx.call_calibrate_and_optimize(
                cal, Q_tr, taus, np.full(len(meta_tr), y_tr.mean()), meta_tr, y_tr,
                Q_val, np.full(len(meta_val), y_tr.mean()), meta_val, cfg,
            )
            return X_tr, X_val, w_tr, T_pred

        with fx.e2e_temp_dir("t4_03a_") as t1, fx.e2e_temp_dir("t4_03b_") as t2:
            X_tr1, X_val1, w1, T1 = _run_once(t1)
            X_tr2, X_val2, w2, T2 = _run_once(t2)

        pd.testing.assert_frame_equal(X_tr1, X_tr2)
        pd.testing.assert_frame_equal(X_val1, X_val2)
        np.testing.assert_array_equal(w1, w2)
        np.testing.assert_array_equal(T1, T2)

    def test_t4_04_scenario_4_unseen_category_and_small_carrier_sla_protection(self):
        ctx = fx.get_context()
        oracle = fx.F4ZipOracle()
        sub_path = ctx.target_root / "outputs" / "submission.csv"
        self.assertTrue(sub_path.exists(), f"Missing submission.csv: {sub_path}")
        sub_df = pd.read_csv(sub_path, dtype={"pkg_no": str})
        test_meta, _ = oracle.get_test_ids_and_carriers()
        merged = test_meta.merge(sub_df, on="pkg_no", how="inner")
        self.assertEqual(len(merged), fx.EXPECTED_TEST_ROW_COUNT)

        for ch, (exp_carrier, exp_cnt) in fx.UNSEEN_TEST_CHANNELS.items():
            sub_ch = merged.loc[merged["shpp_chnl"] == ch]
            self.assertEqual(len(sub_ch), exp_cnt)
            self.assertEqual(set(sub_ch["lgs_company_nm"]), {exp_carrier})
            vals = pd.to_numeric(sub_ch["pred_hours"]).to_numpy(dtype=float)
            self.assertTrue(np.isfinite(vals).all() and (vals > 0.0).all())
            self.assertGreater(float(np.std(vals)), 0.01)

        m4 = float(merged.loc[merged["lgs_company_nm"] == "LSP_0004", "pred_hours"].mean())
        m1 = float(merged.loc[merged["lgs_company_nm"] == "LSP_0001", "pred_hours"].mean())
        self.assertGreater(m4, m1)

        # Evaluate final OOF per-carrier SLA protection across ALL 8 carriers
        truth_df, pred_df = fx.discover_oof_artifacts(ctx.target_root / "experiments" / "artifacts")
        oof_m = truth_df.merge(pred_df, on="pkg_no")
        self.assertEqual(set(oof_m["lgs_company_nm"]), fx.CARRIERS_8_SET)
        for g in fx.CARRIERS_8:
            grp = oof_m.loc[oof_m["lgs_company_nm"] == g]
            r_g = float((grp["y_total_hours"] <= grp["pred_hours"]).mean())
            s_g = float(((grp["y_total_hours"] - grp["pred_hours"]) > 24.0).mean())
            self.assertGreaterEqual(r_g, 0.85, f"Carrier {g} suffered severe on-time collapse: r_g={r_g}")
            self.assertLessEqual(s_g, 0.08, f"Carrier {g} suffered severe tail collapse: s_g={s_g}")

    def test_t4_05_scenario_5_complete_competition_deliverables_gate(self):
        ctx = fx.get_context()
        oracle = fx.F4ZipOracle()

        # 1. submission.csv
        sub_path = ctx.target_root / "outputs" / "submission.csv"
        self.assertTrue(sub_path.exists(), f"Missing submission.csv: {sub_path}")
        sub_df = pd.read_csv(sub_path, dtype={"pkg_no": str})
        ok_sub, sub_errs = oracle.validate_submission_oracle(sub_df)
        self.assertTrue(ok_sub, f"submission.csv failed oracle: {sub_errs}")
        self.assertGreater(float(pd.to_numeric(sub_df["pred_hours"]).std()), 1.0)

        # 2. <=10-page PDF + source
        ok_pdf, pdf_errs, _ = fx.validate_report_deliverable(ctx.target_root / "report")
        self.assertTrue(ok_pdf, f"Report deliverable gate failed: {pdf_errs}")

        # 3. Required PROJECT.md src modules
        src_dir = ctx.target_root / "src"
        for req in ("config.py", "data_prep.py", "cv_split.py", "metrics.py", "stage_stats.py",
                    "censoring.py", "features.py", "calibrate.py", "run_baseline.py",
                    "train_pipeline.py", "predict_test.py"):
            self.assertTrue((src_dir / req).exists(), f"Missing src/{req}")

        if ctx.mode == "preflight":
            # Negative controls: 11-page PDF and 911,414-row CSV must fail
            with fx.e2e_temp_dir("t4_05_neg_") as tmp:
                bad_rep = tmp / "bad_rep"
                bad_rep.mkdir()
                fx.build_mock_pdf(bad_rep / "F4_solution_report.pdf", 11, ["《作品说明单》"] * 11)
                (bad_rep / "src.tex").write_text("source", encoding="utf-8")
                self.assertFalse(fx.validate_report_deliverable(bad_rep)[0])
                self.assertFalse(oracle.validate_submission_oracle(sub_df.iloc[:-1])[0])

    def test_t4_06_scenario_6_synthetic_holdout_e2e_smoke_and_negative_controls(self):
        ctx = fx.get_context()
        oracle = fx.F4ZipOracle()
        score_fn, _ = oracle.load_official_scorer()
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        cal = fx.import_target_src("src.calibrate")
        model_mods = fx.discover_model_modules(ctx.target_root)
        self.assertGreaterEqual(
            len(model_mods),
            1,
            f"No quantile model modules exposing fit_predict_quantiles/predict_quantiles found in {ctx.target_root / 'src' / 'models'}",
        )
        _, primary_model = model_mods[0]

        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=900, n_test=60, seed=4060)
        sp = _make_fold_spec(cv_split, "2026-09-04 00:00:00", "2026-09-04 00:00:00", "2026-09-13 00:00:00")

        # Strip stage cols from validation rows in train_stages so zero leakage is enforced end-to-end
        val_start = pd.Timestamp(fx.sp_get(sp, "val_start"))
        val_end = pd.Timestamp(fx.sp_get(sp, "val_end"))
        val_pkgs = set(core.loc[
            (pd.to_datetime(core["pay_time"]) >= val_start) & (pd.to_datetime(core["pay_time"]) < val_end),
            "pkg_no",
        ])
        stages_no_val = stages.loc[~stages["pkg_no"].isin(val_pkgs)].copy().reset_index(drop=True)

        with fx.e2e_temp_dir("t4_06_smoke_") as tmp:
            (X_tr, y_tr, w_tr, meta_tr), (X_val, y_val, meta_val) = fx.call_build_fold_datasets(
                features, sp, tmp, core, stages_no_val, cfg
            )
            self.assertGreater(len(X_tr), 0)
            self.assertGreater(len(X_val), 0)
            self.assertTrue(set(X_val.columns).isdisjoint(set(fx.STAGE_43_COLS) | {"y_total_hours"}))

            taus = np.array([0.10, 0.25, 0.50, 0.75, 0.90, 0.97, 0.99])
            Q_val = fx.call_fit_predict_quantiles(primary_model, X_tr, y_tr, w_tr, X_val, tau_grid=taus, seed=42)
            Q_tr = fx.call_fit_predict_quantiles(primary_model, X_tr, y_tr, w_tr, X_tr, tau_grid=taus, seed=42)
            self.assertEqual(Q_val.shape, (len(X_val), len(taus)))
            self.assertEqual(Q_tr.shape, (len(X_tr), len(taus)))
            self.assertTrue(np.isfinite(Q_val).all() and (Q_val > 0.0).all())
            self.assertTrue(np.isfinite(Q_tr).all() and (Q_tr > 0.0).all())

            med_idx = int(np.argmin(np.abs(taus - 0.50)))
            T_pred = fx.call_calibrate_and_optimize(
                cal, Q_tr, taus, Q_tr[:, med_idx], meta_tr, y_tr,
                Q_val, Q_val[:, med_idx], meta_val, cfg,
            )
            self.assertTrue(np.isfinite(T_pred).all() and (T_pred > 0.0).all())
            res = score_fn(meta_val["lgs_company_nm"].to_numpy(), y_val, T_pred)
            self.assertTrue(np.isfinite(res["A"]) and res["A"] >= res["B"])

            # 3 Active Adversarial Negative-Control Canaries (runs in both preflight & full inside temp dir)
            # Canary 1: Leaky sign_time <= t_cut fails strict < t_cut check
            t_cut = pd.Timestamp("2026-09-05 00:00:00")
            eq_df = pd.DataFrame({"sign_time": [t_cut]})
            self.assertFalse((pd.to_datetime(eq_df["sign_time"]) < t_cut).all())

            # Canary 2: AST scanner rejects leaky pack_time usage in features.py
            bad_src = tmp / "bad_src"
            bad_src.mkdir()
            (bad_src / "features.py").write_text('def f(df):\n    return df["pack_time"]\n', encoding="utf-8")
            ok_bad, _ = fx.scan_src_antileakage(bad_src)
            self.assertFalse(ok_bad)

            # Canary 3: Broken 11-page PDF deliverable rejected
            bad_rep = tmp / "bad_rep"
            bad_rep.mkdir()
            fx.build_mock_pdf(bad_rep / "F4_solution_report.pdf", 11, ["《作品说明单》"] * 11)
            (bad_rep / "src.tex").write_text("src", encoding="utf-8")
            self.assertFalse(fx.validate_report_deliverable(bad_rep)[0])

    def test_t4_07_scenario_7_multimodel_ensemble_drift_and_bounds_audit(self):
        ctx = fx.get_context()
        oracle = fx.F4ZipOracle()
        score_fn, _ = oracle.load_official_scorer()
        cfg = fx.import_target_src("src.config")
        cv_split = fx.import_target_src("src.cv_split")
        features = fx.import_target_src("src.features")
        cal = fx.import_target_src("src.calibrate")
        bounds = fx.import_target_src("src.bounds_analysis")

        base_models = fx.discover_model_modules(ctx.target_root, include_ensemble=False)
        all_models = fx.discover_model_modules(ctx.target_root, include_ensemble=True)
        self.assertGreaterEqual(len(all_models), 1, "No quantile models found under src/models/")
        if ctx.mode == "preflight":
            self.assertGreaterEqual(len(base_models), 2, "Expected >= 2 distinct model families in preflight")

        core, stages, _ = fx.generate_synthetic_raw_frames(n_train=900, n_test=60, seed=4070)
        sp = _make_fold_spec(cv_split, "2026-09-04 00:00:00", "2026-09-04 00:00:00", "2026-09-13 00:00:00")
        val_start = pd.Timestamp(fx.sp_get(sp, "val_start"))
        val_end = pd.Timestamp(fx.sp_get(sp, "val_end"))
        val_mask = (pd.to_datetime(core["pay_time"]) >= val_start) & (pd.to_datetime(core["pay_time"]) < val_end)

        # Simulate LSP_0001 3.23x volume surge + unseen CH_0051 channel drift in validation
        lsp1_val = core.loc[val_mask & (core["lgs_company_nm"] == "LSP_0001")].copy()
        if len(lsp1_val) > 0:
            surge_copies = []
            for rep in range(3):
                cp = lsp1_val.copy().reset_index(drop=True)
                cp["pkg_no"] = [f"PKG_SRG{rep:02d}{i:07X}" for i in range(len(cp))]
                cp["shpp_chnl"] = "CH_0051"
                surge_copies.append(cp)
            core = pd.concat([core, *surge_copies], ignore_index=True)

        with fx.e2e_temp_dir("t4_07_drift_") as tmp:
            (X_tr, y_tr, w_tr, meta_tr), (X_val, y_val, meta_val) = fx.call_build_fold_datasets(
                features, sp, tmp, core, stages, cfg
            )
            self.assertGreater(len(X_tr), 0)
            self.assertGreater(len(X_val), 0)

            taus = np.array([0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.97, 0.99])
            chosen = base_models[:3] if base_models else all_models[:1]
            Q_tr_list = [fx.call_fit_predict_quantiles(m, X_tr, y_tr, w_tr, X_tr, tau_grid=taus, seed=42) for _, m in chosen]
            Q_val_list = [fx.call_fit_predict_quantiles(m, X_tr, y_tr, w_tr, X_val, tau_grid=taus, seed=42) for _, m in chosen]

            ens_mods = [m for name, m in all_models if "ensemble" in name and hasattr(m, "blend_quantiles")]
            if ens_mods:
                Q_tr_ens = np.asarray(ens_mods[0].blend_quantiles(Q_tr_list), dtype=float)
                Q_val_ens = np.asarray(ens_mods[0].blend_quantiles(Q_val_list), dtype=float)
            else:
                Q_tr_ens = np.sort(np.mean(Q_tr_list, axis=0), axis=1)
                Q_val_ens = np.sort(np.mean(Q_val_list, axis=0), axis=1)

            self.assertTrue(np.isfinite(Q_val_ens).all() and (Q_val_ens > 0.0).all())
            self.assertTrue((np.diff(Q_val_ens, axis=1) >= -1e-9).all())

            med_idx = int(np.argmin(np.abs(taus - 0.50)))
            T_pred = fx.call_calibrate_and_optimize(
                cal, Q_tr_ens, taus, Q_tr_ens[:, med_idx], meta_tr, y_tr,
                Q_val_ens, Q_val_ens[:, med_idx], meta_val, cfg,
            )
            self.assertTrue(np.isfinite(T_pred).all() and (T_pred > 0.0).all())

            g_val = meta_val["lgs_company_nm"].to_numpy()
            res_ens = score_fn(g_val, y_val, T_pred)
            res_mean = score_fn(g_val, y_val, np.maximum(1.0, Q_val_ens[:, med_idx]))
            self.assertLess(res_ens["A"], res_mean["A"])

            # Verify LSP_0001 under 3.23x surge + CH_0051 drift retains SLA protection
            lsp1_mask = g_val == "LSP_0001"
            if lsp1_mask.any():
                r1 = float((y_val[lsp1_mask] <= T_pred[lsp1_mask]).mean())
                s1 = float(((y_val[lsp1_mask] - T_pred[lsp1_mask]) > 24.0).mean())
                self.assertGreaterEqual(r1, 0.85, f"LSP_0001 surge SLA collapse: r_1={r1}")
                self.assertLessEqual(s1, 0.08, f"LSP_0001 surge tail collapse: s_1={s1}")

            # Fixed-model quantile reference; not a theoretical global lower bound
            q90 = Q_val_ens[:, int(np.argmin(np.abs(taus - 0.90)))]
            q97 = Q_val_ens[:, int(np.argmin(np.abs(taus - 0.97)))]
            T_min_val = np.maximum(q90, q97 - 24.0)
            lb = fx.call_compute_empirical_lower_bound(bounds, y_val, T_min_val, g=g_val)
            me_lb = float(lb["me_lower_bound"])
            self.assertTrue(np.isfinite(me_lb) and me_lb >= 0.0)
            self.assertAlmostEqual(me_lb, max(0.0, float(np.mean(T_min_val)-np.mean(y_val))), places=6)
            self.assertFalse(lb["is_global_lower_bound"])

            ledger_path = ctx.target_root / "experiments" / "ledger.csv"
            if ledger_path.exists() and hasattr(bounds, "audit_convergence"):
                conv = bounds.audit_convergence(pd.read_csv(ledger_path))
                self.assertFalse(conv["converged"])
                self.assertFalse(conv["optimality_proven"])
                self.assertIn("ledger_stable", conv)
