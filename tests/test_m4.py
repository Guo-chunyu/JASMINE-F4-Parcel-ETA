from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src import bounds_analysis, calibrate, config, metrics
from src.models import ensemble


def test_ensemble_blend_quantiles_nan_zero_weight_fix() -> None:
    q_good = np.array([[100.0, 140.0, 190.0], [110.0, 150.0, 210.0]], dtype=np.float64)
    q_corrupt = np.array([[np.nan, 120.0, np.inf], [np.nan, 130.0, -np.inf]], dtype=np.float64)
    w_1d = [1.0, 0.0]
    res_1d = ensemble.blend_quantiles([q_good, q_corrupt], weights=w_1d, enforce_monotone=True)
    np.testing.assert_allclose(res_1d, q_good)

    w_2d = np.array([[1.0, 0.5, 1.0], [0.0, 0.5, 0.0]], dtype=np.float64)
    res_2d = ensemble.blend_quantiles([q_good, q_corrupt], weights=w_2d, enforce_monotone=True)
    assert np.isfinite(res_2d).all()
    np.testing.assert_allclose(res_2d[:, 0], q_good[:, 0])
    np.testing.assert_allclose(res_2d[:, 2], q_good[:, 2])


def test_monotone_cdf_evaluator_crossing_near_zero_and_gpd_tail() -> None:
    taus = np.array([0.02, 0.50, 0.90, 0.97], dtype=np.float64)
    Q_cross = np.array(
        [
            [220.0, 150.0, 180.0, 170.0],
            [0.05, 5.0, 12.0, 18.0],
        ],
        dtype=np.float64,
    )
    ev = calibrate.build_monotone_cdf_evaluator(Q_cross, taus)

    # Scalar, 1D broadcast, 1D per-row, and 2D queries
    s_out = ev(160.0)
    assert s_out.shape == (2,)
    assert np.all((s_out >= 0.0) & (s_out <= 1.0))

    grid = np.array([0.01, 1.0, 10.0, 100.0, 175.0, 300.0, 800.0])
    vals = ev(grid)
    assert vals.shape == (2, len(grid))
    assert ((vals >= 0.0) & (vals <= 1.0)).all()
    assert (np.diff(vals, axis=1) >= -1e-12).all()

    # Near-zero row keeps small scale (< 1.0) in ppf and positive cdf at 0.05; strict-knot roundtrip exact
    assert float(ev.cdf(np.array([0.05, 0.05]))[1]) > 0.01
    p_round = ev.cdf(ev.ppf(np.array([0.10, 0.50, 0.99])))
    # Row 0 collapses via PAVA to constant 180.0 (step jump to 0.97 at t=180)
    assert p_round[0, 0] >= 0.97 - 1e-6 and abs(p_round[0, 2] - 0.99) < 1e-4
    # Row 1 has strictly increasing knots -> exact CDF(PPF(p)) == p
    np.testing.assert_allclose(p_round[1], np.array([0.10, 0.50, 0.99]), atol=1e-4)

    # Per-row 1D query when len(t) == N
    per_row = ev(np.array([175.0, 12.0]))
    assert per_row.shape == (2,)
    assert np.all((per_row >= 0.0) & (per_row <= 1.0))


def test_calibrate_and_optimize_determinism_regime2_and_small_carrier_protection() -> None:
    taus = np.array([0.10, 0.50, 0.90, 0.97, 0.99], dtype=np.float64)
    z = norm.ppf(taus)

    # 1. Small carrier protection (LSP_0008 n=50 vs LSP_0006 n=750) + determinism
    n8, n6 = 50, 750
    y8 = 170.0 + 30.0 * norm.ppf(np.linspace(0.005, 0.995, n8))
    y6 = 170.0 + 30.0 * norm.ppf(np.linspace(0.005, 0.995, n6))
    g_oof = np.array(["LSP_0008"] * n8 + ["LSP_0006"] * n6)
    y_oof = np.concatenate([y8, y6])
    Q_oof = np.repeat((170.0 + 30.0 * z)[None, :], n8 + n6, axis=0)
    oof_meta = pd.DataFrame({"pkg_no": [f"PKG_{i:012X}" for i in range(n8 + n6)], "lgs_company_nm": g_oof})
    tgt_meta = pd.DataFrame({"pkg_no": ["PKG_A1", "PKG_A2"], "lgs_company_nm": ["LSP_0008", "LSP_0006"]})
    Q_tgt = np.repeat((170.0 + 30.0 * z)[None, :], 2, axis=0)

    T1 = calibrate.calibrate_and_optimize(
        {"Q": Q_oof, "tau_grid": taus, "mu_hat": np.full(n8 + n6, 170.0)},
        oof_meta,
        y_oof,
        {"Q": Q_tgt, "tau_grid": taus, "mu_hat": np.full(2, 170.0)},
        tgt_meta,
    )
    T2 = calibrate.calibrate_and_optimize(
        {"Q": Q_oof, "tau_grid": taus, "mu_hat": np.full(n8 + n6, 170.0)},
        oof_meta,
        y_oof,
        {"Q": Q_tgt, "tau_grid": taus, "mu_hat": np.full(2, 170.0)},
        tgt_meta,
    )
    np.testing.assert_array_equal(T1, T2)
    assert T1[0] >= T1[1]

    # 2. Callable CDF input & None OOF fallback
    ev_tgt = calibrate.build_monotone_cdf_evaluator(Q_tgt, taus)
    T_no_oof = calibrate.calibrate_and_optimize(None, None, None, ev_tgt, tgt_meta)
    assert T_no_oof.shape == (2,) and np.isfinite(T_no_oof).all() and (T_no_oof > 0.0).all()

    # 3. Regime 2 slack allocation upward
    taus4 = np.array([0.10, 0.50, 0.90, 0.97])
    n_r2 = 100
    y_r2 = np.array([100.0] * 90 + [120.0] * 7 + [2000.0] * 3)
    Q_r2 = np.repeat(np.array([[100.0, 100.0, 100.0, 120.0]]), n_r2, axis=0)
    meta_r2 = pd.DataFrame({"pkg_no": [f"PKG_R2_{i}" for i in range(n_r2)], "lgs_company_nm": ["LSP_0006"] * n_r2})
    T_r2 = calibrate.calibrate_and_optimize(
        {"Q": Q_r2, "tau_grid": taus4, "mu_hat": np.full(n_r2, y_r2.mean())},
        meta_r2,
        y_r2,
        {"Q": Q_r2, "tau_grid": taus4, "mu_hat": np.full(n_r2, y_r2.mean())},
        meta_r2,
    )
    assert float(np.mean(T_r2)) >= float(np.mean(y_r2)) - 5.0


def test_calibrate_surge_lsp0001_and_no_false_trigger_lsp0008() -> None:
    rng = np.random.default_rng(4242)
    taus = np.array([0.05, 0.10, 0.25, 0.50, 0.70, 0.85, 0.90, 0.95, 0.97, 0.99])
    z = norm.ppf(taus)
    n_g = 400
    g_arr = np.array(["LSP_0001"] * n_g + ["LSP_0008"] * n_g)
    vol_oof = np.where(g_arr == "LSP_0001", 889.0, 405.0)
    mu = np.where(g_arr == "LSP_0001", 136.0, 175.0)
    sd = np.where(g_arr == "LSP_0001", 40.0, 42.0)
    y_oof = np.maximum(20.0, mu + rng.normal(0.0, 1.0, size=2 * n_g) * sd)
    Q_oof = np.maximum(10.0, mu[:, None] + sd[:, None] * z[None, :])

    oof_meta = pd.DataFrame(
        {"pkg_no": [f"P_{i}" for i in range(2 * n_g)], "lgs_company_nm": g_arr, "causal_carrier_prev24h_vol": vol_oof}
    )
    # Test: LSP_0001 surges 2.83x (2516), LSP_0008 stays 1.09x (443)
    vol_tgt_base = np.where(g_arr == "LSP_0001", 889.0, 405.0)
    vol_tgt_surge = np.where(g_arr == "LSP_0001", 2516.0, 443.0)
    tgt_meta_base = pd.DataFrame(
        {"pkg_no": [f"T_{i}" for i in range(2 * n_g)], "lgs_company_nm": g_arr, "causal_carrier_prev24h_vol": vol_tgt_base}
    )
    tgt_meta_surge = pd.DataFrame(
        {"pkg_no": [f"T_{i}" for i in range(2 * n_g)], "lgs_company_nm": g_arr, "causal_carrier_prev24h_vol": vol_tgt_surge}
    )

    T_base = calibrate.calibrate_and_optimize({"Q": Q_oof, "tau_grid": taus, "mu_hat": mu}, oof_meta, y_oof, {"Q": Q_oof, "tau_grid": taus, "mu_hat": mu}, tgt_meta_base)
    T_surge = calibrate.calibrate_and_optimize({"Q": Q_oof, "tau_grid": taus, "mu_hat": mu}, oof_meta, y_oof, {"Q": Q_oof, "tau_grid": taus, "mu_hat": mu}, tgt_meta_surge)

    # Surging LSP_0001 receives extra protection, while non-surging LSP_0008 (1.09x) is unchanged
    assert float(np.mean(T_surge[g_arr == "LSP_0001"])) > float(np.mean(T_base[g_arr == "LSP_0001"])) + 1.0
    np.testing.assert_allclose(T_surge[g_arr == "LSP_0008"], T_base[g_arr == "LSP_0008"], atol=1e-6)


def test_bounds_analysis_lower_bound_and_convergence_audit() -> None:
    y = np.full(100, 150.0)
    lb1 = bounds_analysis.compute_empirical_lower_bound(y, np.full(100, 185.0))
    assert abs(lb1["me_lower_bound"] - 35.0) < 1e-6 and lb1["regime"] == 1

    lb2 = bounds_analysis.compute_empirical_lower_bound(y, np.full(100, 130.0))
    assert abs(lb2["me_lower_bound"]) < 1e-6 and lb2["regime"] == 2

    div_df = pd.DataFrame(
        [
            {"exp_id": "base", "ME": 20.0, "pen_ontime": 40.0, "pen_severe": 40.0, "B": 60.0, "A": 100.0},
            {"exp_id": "mid", "ME": 15.0, "pen_ontime": 35.0, "pen_severe": 40.0, "B": 50.0, "A": 90.0},
            {"exp_id": "osc", "ME": 10.0, "pen_ontime": 25.0, "pen_severe": 25.0, "B": 35.0, "A": 60.0},
            {"exp_id": "div", "ME": 30.0, "pen_ontime": 50.0, "pen_severe": 40.0, "B": 80.0, "A": 120.0},
        ]
    )
    assert bounds_analysis.audit_convergence(div_df)["converged"] is False
    assert bounds_analysis.audit_convergence(div_df)["ledger_stable"] is False

    conv_df = pd.DataFrame(
        [
            {"exp_id": "base", "split_name": "pooled_oof", "ME": 50.0, "pen_ontime": 100.0, "pen_severe": 150.0, "B": 150.0, "A": 300.0},
            {"exp_id": "m3", "split_name": "pooled_oof", "ME": 75.0, "pen_ontime": 8.0, "pen_severe": 67.0, "B": 83.0, "A": 150.0},
            {"exp_id": "m4_1", "split_name": "pooled_oof", "ME": 60.0, "pen_ontime": 1.0, "pen_severe": 50.0, "B": 61.0, "A": 111.0},
            {"exp_id": "m4_2", "split_name": "pooled_oof", "ME": 60.0, "pen_ontime": 0.5, "pen_severe": 49.0, "B": 60.5, "A": 109.5},
        ]
    )
    stable = bounds_analysis.audit_convergence(conv_df)
    assert stable["converged"] is False and stable["optimality_proven"] is False
    assert stable["ledger_stable"] is True


def test_predict_test_cli_help_and_ast_compliance(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "src.predict_test", "--help"],
        cwd=str(tmp_path),
        env=config.get_w_subprocess_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--output" in proc.stdout
    assert "--t-cut" in proc.stdout

    sys.path.insert(0, str(config.ROOT_DIR / "tests_e2e"))
    import e2e_fixtures as fx

    ok, errs = fx.scan_src_antileakage(config.ROOT_DIR / "src")
    assert ok, f"AST anti-leakage violations: {errs}"


def test_blend_quantiles_rejects_nonfinite_weights() -> None:
    q1 = np.array([[100.0, 140.0, 190.0], [110.0, 150.0, 210.0]], dtype=np.float64)
    q2 = np.array([[105.0, 145.0, 195.0], [115.0, 155.0, 215.0]], dtype=np.float64)
    for bad_w in ([np.nan, 1.0], [np.inf, 1.0], [[1.0, np.nan, 0.5], [0.0, 0.5, 0.5]]):
        with pytest.raises(ValueError, match="finite"):
            ensemble.blend_quantiles([q1, q2], weights=bad_w)


def test_monotone_cdf_ppf_nan_deterministic_and_blackbox_above_1200() -> None:
    dummy = np.full((1, 2), 123.456)
    del dummy
    ev = calibrate.build_monotone_cdf_evaluator(
        np.array([[10.0, 50.0, 100.0, 200.0, 300.0]]),
        [0.02, 0.10, 0.50, 0.90, 0.97],
    )
    c_nan = ev.cdf(np.array([np.nan, -np.inf, np.inf]))
    assert c_nan.shape == (1, 3)
    assert np.isnan(c_nan[0, 0]) and c_nan[0, 1] == 0.0 and c_nan[0, 2] == 1.0
    p_nan = ev.ppf(np.array([np.nan, 0.50, np.nan]))
    assert p_nan.shape == (1, 3)
    assert np.isnan(p_nan[0, 0]) and np.isfinite(p_nan[0, 1]) and np.isnan(p_nan[0, 2])

    bb = lambda t: np.clip(
        1.0 - np.power(1.0 + np.maximum(np.asarray(t, float) - 200.0, 0.0) / 300.0, -1.5),
        0.0,
        1.0,
    )
    T_bb = calibrate.calibrate_and_optimize(
        None,
        None,
        None,
        bb,
        pd.DataFrame({"pkg_no": ["A1"], "lgs_company_nm": ["LSP_0004"]}),
    )
    assert T_bb.shape == (1,) and np.isfinite(T_bb[0]) and T_bb[0] > 1200.0


def test_y_oof_and_fold_idx_nan_sanitization() -> None:
    import warnings

    taus = np.asarray(config.TAU_GRID, dtype=np.float64)
    Q_sm = np.tile(np.linspace(100.0, 300.0, len(taus)), (100, 1))
    y_sm = np.full(100, 180.0)
    y_sm[0] = np.nan
    y_sm[1] = np.inf
    cs = calibrate._fit_asymmetric_cqr_and_drift(
        Q_sm,
        taus,
        y_sm,
        np.array(["LSP_0006"] * 100),
        None,
        None,
        damp_pos=0.55,
        damp_neg=0.15,
        m0=1000.0,
        recent_fold_weight=0.95,
        surge_alpha=0.08,
        surge_thresh=1.35,
    )
    assert np.isfinite(cs["delta_glob"]).all()

    meta_nan = pd.DataFrame(
        {
            "pkg_no": [f"PKG_{i:06d}" for i in range(100)],
            "lgs_company_nm": ["LSP_0006"] * 100,
            "fold_idx": [np.nan] * 40 + [0] * 30 + [1] * 30,
        }
    )
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        T_nan = calibrate.calibrate_and_optimize(
            {"Q": Q_sm, "tau_grid": taus, "mu_hat": np.full(100, 180.0)},
            meta_nan,
            y_sm,
            {"Q": Q_sm, "tau_grid": taus, "mu_hat": np.full(100, 180.0)},
            meta_nan.drop(columns=["fold_idx"]),
        )
    assert np.isfinite(T_nan).all() and (T_nan > 0.0).all()
    assert not any("invalid value encountered in cast" in str(w.message) for w in wrec)


def test_calibrate_permutation_invariance_above_40k_and_oof() -> None:
    rng = np.random.default_rng(2026)
    taus = np.array([0.10, 0.50, 0.90, 0.97, 0.99], dtype=np.float64)
    z = norm.ppf(taus)

    n_oof = 1_200
    sd_oof = rng.uniform(20.0, 50.0, size=n_oof)
    Q_oof = np.maximum(5.0, 160.0 + sd_oof[:, None] * z[None, :])
    y_oof = np.maximum(5.0, 165.0 + rng.normal(0.0, 1.0, size=n_oof) * sd_oof)
    mu_oof = np.full(n_oof, 160.0)
    meta_oof = pd.DataFrame(
        {
            "pkg_no": [f"PKG_O_{i:08X}" for i in range(n_oof)],
            "lgs_company_nm": np.where(np.arange(n_oof) % 5 == 0, "LSP_0002", "LSP_0006"),
            "fold_idx": np.where(np.arange(n_oof) < 600, 0, 1),
        }
    )

    n_tgt = 42_000
    sd_tgt = rng.uniform(18.0, 55.0, size=n_tgt)
    Q_tgt = np.maximum(5.0, 155.0 + sd_tgt[:, None] * z[None, :])
    mu_tgt = np.full(n_tgt, 155.0)
    meta_tgt = pd.DataFrame(
        {
            "pkg_no": [f"PKG_T_{i:08X}" for i in range(n_tgt)],
            "lgs_company_nm": ["LSP_0006"] * n_tgt,
        }
    )

    T1 = calibrate.calibrate_and_optimize(
        {"Q": Q_oof, "tau_grid": taus, "mu_hat": mu_oof},
        meta_oof,
        y_oof,
        {"Q": Q_tgt, "tau_grid": taus, "mu_hat": mu_tgt},
        meta_tgt,
    )
    perm_t = rng.permutation(n_tgt)
    perm_o = rng.permutation(n_oof)
    T2 = calibrate.calibrate_and_optimize(
        {"Q": Q_oof[perm_o], "tau_grid": taus, "mu_hat": mu_oof[perm_o]},
        meta_oof.iloc[perm_o].reset_index(drop=True),
        y_oof[perm_o],
        {"Q": Q_tgt[perm_t], "tau_grid": taus, "mu_hat": mu_tgt[perm_t]},
        meta_tgt.iloc[perm_t].reset_index(drop=True),
    )
    diff = np.abs(T2[np.argsort(perm_t)] - T1)
    assert float(diff.max()) == 0.0


def test_audit_convergence_multisplit_valid_and_diverging() -> None:
    df_multi_ok = pd.DataFrame(
        [
            {"exp_id": "base", "split_name": "roll_aug25", "ME": 40.0, "pen_ontime": 40.0, "pen_severe": 30.0, "B": 80.0, "A": 110.0},
            {"exp_id": "base", "split_name": "hold_sep12", "ME": 40.0, "pen_ontime": 35.0, "pen_severe": 25.0, "B": 75.0, "A": 100.0},
            {"exp_id": "base", "split_name": "pooled_oof", "ME": 40.0, "pen_ontime": 40.0, "pen_severe": 30.0, "B": 80.0, "A": 110.0},
            {"exp_id": "m4", "split_name": "roll_aug25", "ME": 40.0, "pen_ontime": 30.0, "pen_severe": 30.0, "B": 70.0, "A": 100.0},
            {"exp_id": "m4", "split_name": "hold_sep12", "ME": 40.0, "pen_ontime": 25.0, "pen_severe": 25.0, "B": 65.0, "A": 90.0},
            {"exp_id": "m4", "split_name": "pooled_oof", "ME": 40.0, "pen_ontime": 30.0, "pen_severe": 30.0, "B": 70.0, "A": 100.0},
        ]
    )
    res_ok = bounds_analysis.audit_convergence(df_multi_ok)
    assert res_ok["converged"] is False and res_ok["ledger_stable"] is True
    assert res_ok["optimality_proven"] is False

    df_multi_div = pd.DataFrame(
        [
            {"exp_id": "base", "split_name": "pooled_oof", "ME": 40.0, "pen_ontime": 30.0, "pen_severe": 30.0, "B": 70.0, "A": 100.0},
            {"exp_id": "m2", "split_name": "pooled_oof", "ME": 30.0, "pen_ontime": 30.0, "pen_severe": 30.0, "B": 60.0, "A": 90.0},
            {"exp_id": "m3", "split_name": "pooled_oof", "ME": 20.0, "pen_ontime": 20.0, "pen_severe": 20.0, "B": 40.0, "A": 60.0},
            {"exp_id": "m4", "split_name": "pooled_oof", "ME": 40.0, "pen_ontime": 40.0, "pen_severe": 40.0, "B": 80.0, "A": 120.0},
        ]
    )
    assert bounds_analysis.audit_convergence(df_multi_div)["converged"] is False
    assert bounds_analysis.audit_convergence(df_multi_div)["ledger_stable"] is False
