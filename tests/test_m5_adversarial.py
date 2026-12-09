from __future__ import annotations

import os
import sys
import zlib
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy.stats import norm

from src import bounds_analysis, calibrate, censoring, config, cv_split, features, metrics, stage_stats
from src.models import ensemble, hgbr, linear_quantile, torch_nn
from tests.test_m2 import _make_synthetic_data

_E2E_DIR = str(config.ROOT_DIR / "tests_e2e")
if _E2E_DIR not in sys.path:
    sys.path.insert(0, _E2E_DIR)
import e2e_fixtures as fx  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Calibrator & MonotoneCDFEvaluator Edge Cases (Tests 1-7)
# ---------------------------------------------------------------------------

def test_cdf_nan_on_constant_and_collapsed_rows() -> None:
    taus = np.array([0.02, 0.50, 0.90, 0.97], dtype=np.float64)
    Q = np.array(
        [
            [180.0, 180.0, 180.0, 180.0],
            [220.0, 150.0, 180.0, 170.0],
            [10.0, 50.0, 100.0, 200.0],
        ],
        dtype=np.float64,
    )
    ev = calibrate.build_monotone_cdf_evaluator(Q, taus)
    vals = ev.cdf(np.array([np.nan, -np.inf, np.inf, 180.0]))
    assert vals.shape == (3, 4)
    assert np.isnan(vals[:, 0]).all()
    np.testing.assert_array_equal(vals[:, 1], np.array([0.0, 0.0, 0.0]))
    np.testing.assert_array_equal(vals[:, 2], np.array([1.0, 1.0, 1.0]))
    assert np.all(np.isfinite(vals[:, 3])) and np.all((vals[:, 3] >= 0.0) & (vals[:, 3] <= 1.0))

    p_vals = ev.ppf(np.array([np.nan, -np.inf, np.inf, 0.5]))
    assert p_vals.shape == (3, 4)
    assert np.isnan(p_vals[:, 0]).all()
    assert np.isfinite(p_vals[:, 1:]).all()


def test_cdf_ppf_k1_grid() -> None:
    ev = calibrate.build_monotone_cdf_evaluator(np.array([[180.0]]), np.array([0.50]))
    c = ev.cdf(np.array([np.nan, -np.inf, np.inf, 180.0]))
    assert c.shape == (1, 4)
    assert np.isnan(c[0, 0])
    assert c[0, 1] == 0.0
    assert c[0, 2] == 1.0
    assert np.isfinite(c[0, 3])
    p = ev.ppf(np.array([np.nan, 0.50]))
    assert np.isnan(p[0, 0]) and np.isfinite(p[0, 1])


def test_canonical_sort_dup_pkg_2d_extra() -> None:
    Q = np.array([[100.0, 200.0], [100.0, 200.0]], dtype=np.float64)
    pkg_nos = np.array(["P1", "P1"], dtype=str)
    extra = np.array([[200.0], [100.0]], dtype=np.float64)
    order = calibrate._canonical_sort_order(Q, pkg_nos=pkg_nos, extra=extra)
    assert list(order) == [1, 0]


def test_calibrate_opt_dup_pkg_2d_mu() -> None:
    taus = np.array([0.10, 0.50, 0.90, 0.97], dtype=np.float64)
    Q_oof = np.array([[100.0, 150.0, 220.0, 280.0], [110.0, 160.0, 230.0, 290.0]], dtype=np.float64)
    meta_oof = pd.DataFrame({"pkg_no": ["P1", "P1"], "lgs_company_nm": ["LSP_0006", "LSP_0006"]})
    y_oof = np.array([140.0, 180.0], dtype=np.float64)

    Q_tgt = np.array([[105.0, 155.0, 225.0, 285.0], [115.0, 165.0, 235.0, 295.0]], dtype=np.float64)
    meta_tgt = pd.DataFrame({"pkg_no": ["T1", "T1"], "lgs_company_nm": ["LSP_0006", "LSP_0006"]})

    T_pred = calibrate.calibrate_and_optimize(
        {"Q": Q_oof, "tau_grid": taus, "mu_hat": np.array([[155.0], [165.0]])},
        meta_oof,
        y_oof,
        {"Q": Q_tgt, "tau_grid": taus, "mu_hat": np.array([[170.0], [160.0]])},
        meta_tgt,
    )
    assert T_pred.shape == (2,)
    assert np.isfinite(T_pred).all() and (T_pred > 0.0).all()


def test_calibrate_opt_degenerate_counts_and_nan() -> None:
    taus = np.array([0.10, 0.50, 0.90, 0.97], dtype=np.float64)
    Q_1 = np.array([[100.0, 150.0, 220.0, 280.0]], dtype=np.float64)
    meta_1 = pd.DataFrame({"pkg_no": ["T1"], "lgs_company_nm": ["LSP_0006"], "causal_carrier_prev24h_vol": [0.0]})

    # n_tgt == 0
    T0 = calibrate.calibrate_and_optimize(
        None, None, None,
        {"Q": np.empty((0, 4)), "tau_grid": taus},
        pd.DataFrame({"pkg_no": pd.Series(dtype=str), "lgs_company_nm": pd.Series(dtype=str)}),
    )
    assert T0.shape == (0,)

    # n_tgt == 1, n_oof == 1, vol <= 0
    T1 = calibrate.calibrate_and_optimize(
        {"Q": Q_1, "tau_grid": taus, "mu_hat": np.array([150.0])},
        meta_1,
        np.array([160.0]),
        {"Q": Q_1, "tau_grid": taus, "mu_hat": np.array([150.0])},
        meta_1,
    )
    assert T1.shape == (1,) and np.isfinite(T1).all() and (T1 > 0.0).all()

    # all-NaN / Inf y_oof
    T_nan_oof = calibrate.calibrate_and_optimize(
        {"Q": np.repeat(Q_1, 2, axis=0), "tau_grid": taus, "mu_hat": np.array([150.0, 150.0])},
        pd.DataFrame({"pkg_no": ["O1", "O2"], "lgs_company_nm": ["LSP_0006", "LSP_0006"]}),
        np.array([np.nan, np.inf]),
        {"Q": Q_1, "tau_grid": taus, "mu_hat": np.array([150.0])},
        meta_1,
    )
    assert T_nan_oof.shape == (1,) and np.isfinite(T_nan_oof).all() and (T_nan_oof > 0.0).all()

    # k == 1 grid
    T_k1 = calibrate.calibrate_and_optimize(
        None,
        None,
        None,
        {"Q": np.array([[180.0], [200.0]]), "tau_grid": np.array([0.50])},
        pd.DataFrame({"pkg_no": ["A", "B"], "lgs_company_nm": ["LSP_0006", "LSP_0008"]}),
    )
    assert T_k1.shape == (2,) and np.isfinite(T_k1).all() and (T_k1 > 0.0).all()


def test_calibrate_opt_q_oof_mismatch_raises() -> None:
    taus = np.array([0.10, 0.50, 0.90, 0.97], dtype=np.float64)
    Q_oof_bad = np.array([[100.0, 150.0, 220.0, 280.0]], dtype=np.float64)  # 1 row
    meta_oof = pd.DataFrame({"pkg_no": ["O1", "O2"], "lgs_company_nm": ["LSP_0006", "LSP_0006"]})
    y_oof = np.array([150.0, 170.0], dtype=np.float64)  # 2 rows

    Q_tgt = np.array([[100.0, 150.0, 220.0, 280.0]], dtype=np.float64)
    meta_tgt = pd.DataFrame({"pkg_no": ["T1"], "lgs_company_nm": ["LSP_0006"]})

    with pytest.raises(ValueError, match="Q rows"):
        calibrate.calibrate_and_optimize(
            {"Q": Q_oof_bad, "tau_grid": taus},
            meta_oof,
            y_oof,
            {"Q": Q_tgt, "tau_grid": taus},
            meta_tgt,
        )


def test_calibrate_from_oof_artifacts_no_vol_col(tmp_path: Path) -> None:
    taus = np.array([0.10, 0.50, 0.90, 0.97], dtype=np.float64)
    n_oof = 60
    Q_oof = np.tile(np.array([[90.0, 150.0, 230.0, 300.0]]), (n_oof, 1))
    np.savez(tmp_path / "m3_oof_quantiles.npz", Q_raw=Q_oof, tau_grid=taus)

    meta_oof = pd.DataFrame(
        {
            "pkg_no": [f"OOF_{i:04d}" for i in range(n_oof)],
            "lgs_company_nm": ["LSP_0006" if i % 2 == 0 else "LSP_0008" for i in range(n_oof)],
            "fold_idx": [0 if i < 20 else (1 if i < 40 else 2) for i in range(n_oof)],
            "y_total_hours": np.linspace(110.0, 260.0, n_oof),
        }
    )
    pq.write_table(pa.Table.from_pandas(meta_oof, preserve_index=False), tmp_path / "m3_oof_meta.parquet")

    Q_tgt = np.tile(np.array([[95.0, 155.0, 235.0, 305.0]]), (4, 1))
    meta_tgt = pd.DataFrame({"pkg_no": [f"T_{i}" for i in range(4)], "lgs_company_nm": ["LSP_0006", "LSP_0008", "LSP_0001", "LSP_0004"]})
    T_pred, info = calibrate.calibrate_from_oof_artifacts(
        Q_tgt, taus, np.full(4, 160.0), meta_tgt, artifacts_dir=tmp_path
    )
    assert info["used_oof"] is True
    assert T_pred.shape == (4,)
    assert np.isfinite(T_pred).all() and (T_pred > 0.0).all()


# ---------------------------------------------------------------------------
# 2. Bounds Analysis Edge Cases (Tests 8-10)
# ---------------------------------------------------------------------------

def test_bounds_rejects_nonfinite_and_2d() -> None:
    for y_bad, t_bad in [
        (np.array([150.0, np.nan]), np.array([200.0, 200.0])),
        (np.array([150.0, np.inf]), np.array([200.0, 200.0])),
        (np.array([150.0, 160.0]), np.array([200.0, -np.inf])),
        (np.array([[150.0, 160.0], [170.0, 180.0]]), np.array([[200.0, 200.0], [200.0, 200.0]])),
        (np.array([]), np.array([])),
        (np.array([150.0, 160.0]), np.array([200.0])),
    ]:
        with pytest.raises(ValueError):
            bounds_analysis.compute_empirical_lower_bound(y_bad, t_bad)


def test_bounds_g_with_nan_mixed() -> None:
    y = np.array([150.0, 170.0, 190.0], dtype=np.float64)
    t_min = np.array([180.0, 200.0, 220.0], dtype=np.float64)
    g = np.array(["LSP_1", np.nan, None], dtype=object)
    res = bounds_analysis.compute_empirical_lower_bound(y, t_min, g=g)
    assert res["regime"] == 1
    assert "LSP_1" in res["per_carrier"]
    assert "<MISSING>" in res["per_carrier"]
    assert res["per_carrier"]["<MISSING>"]["N_g"] == 2


def test_audit_convergence_adversarial_ledgers() -> None:
    cases = [
        pd.DataFrame(columns=["exp_id", "ME", "pen_ontime", "pen_severe", "B", "A"]),
        pd.DataFrame([{"exp_id": "only", "ME": 10.0, "pen_ontime": 5.0, "pen_severe": 5.0, "B": 15.0, "A": 20.0}]),
        pd.DataFrame([
            {"exp_id": "a", "ME": 10.0, "pen_ontime": 5.0, "pen_severe": 5.0, "B": 15.0, "A": 20.0},
            {"exp_id": "b", "ME": np.nan, "pen_ontime": 5.0, "pen_severe": 5.0, "B": 15.0, "A": 20.0},
        ]),
        pd.DataFrame([
            {"exp_id": "a", "ME": -1.0, "pen_ontime": 10.0, "pen_severe": 5.0, "B": 9.0, "A": 14.0},
            {"exp_id": "b", "ME": 1.0, "pen_ontime": 5.0, "pen_severe": 5.0, "B": 6.0, "A": 11.0},
        ]),
        pd.DataFrame([
            {"exp_id": "a", "ME": 10.0, "pen_ontime": 10.0, "pen_severe": 5.0, "B": 99.0, "A": 104.0},
            {"exp_id": "b", "ME": 10.0, "pen_ontime": 5.0, "pen_severe": 5.0, "B": 15.0, "A": 20.0},
        ]),
        pd.DataFrame([
            {"exp_id": "a", "ME": 10.0, "pen_ontime": 10.0, "pen_severe": 5.0, "B": 20.0, "A": 25.0},
            {"exp_id": "b", "ME": 10.0, "pen_ontime": 10.0, "pen_severe": 5.0, "B": 20.0, "A": 25.0},
        ]),
        pd.DataFrame([
            {"exp_id": "a", "split_name": "s1", "ME": 10.0, "pen_ontime": 10.0, "pen_severe": 5.0, "B": 20.0, "A": 25.0},
            {"exp_id": "b", "split_name": "s2", "ME": 8.0, "pen_ontime": 5.0, "pen_severe": 5.0, "B": 13.0, "A": 18.0},
        ]),
    ]
    for df_bad in cases:
        res = bounds_analysis.audit_convergence(df_bad)
        assert res["converged"] is False


# ---------------------------------------------------------------------------
# 3. Base Models & Ensemble Hardening (Tests 11-18)
# ---------------------------------------------------------------------------

def _make_small_xy(n_tr: int = 40, n_ev: int = 5, seed: int = 501) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    X_tr = pd.DataFrame({
        "carrier_id": rng.integers(2, 6, size=n_tr, dtype=np.int32),
        "f1": rng.normal(size=n_tr).astype(np.float32),
        "f2": rng.uniform(0.0, 5.0, size=n_tr).astype(np.float32),
    })
    y_tr = np.clip(120.0 + 15.0 * X_tr["f1"].to_numpy() + rng.exponential(30.0, size=n_tr), 10.0, 600.0)
    w_tr = np.ones(n_tr, dtype=np.float64)
    X_ev = pd.DataFrame({
        "carrier_id": rng.integers(2, 6, size=n_ev, dtype=np.int32),
        "f1": rng.normal(size=n_ev).astype(np.float32),
        "f2": rng.uniform(0.0, 5.0, size=n_ev).astype(np.float32),
    })
    return X_tr, y_tr, w_tr, X_ev


@pytest.mark.parametrize("family_mod", [hgbr, linear_quantile, torch_nn])
def test_models_nan_inf_weights_and_y(family_mod: object, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("F4_SKIP_GPU", "1")
    X_tr, y_tr, w_tr, X_ev = _make_small_xy(n_tr=45, n_ev=6, seed=511)
    taus = [0.10, 0.50, 0.90]

    w_bad = w_tr.copy()
    w_bad[0] = np.nan
    w_bad[1] = np.inf
    w_bad[2] = -np.inf

    y_bad = y_tr.copy()
    y_bad[0] = np.nan
    y_bad[1] = np.inf
    y_bad[2] = -np.inf

    for yy, ww in [(y_tr, w_bad), (y_bad, w_tr), (y_bad, w_bad)]:
        out = family_mod.fit_predict_quantiles(X_tr, yy, ww, X_ev, tau_grid=taus, seed=42, return_aux=True)
        for key in ("Q", "mu_hat", "sigma_hat"):
            arr = out[key]
            assert np.isfinite(arr).all(), f"{family_mod} {key} non-finite"
            assert (arr > 0.0).all(), f"{family_mod} {key} non-positive"
        if "mu_log" in out:
            assert np.isfinite(out["mu_log"]).all() and np.isfinite(out["sigma_log"]).all()


@pytest.mark.parametrize("family_mod", [hgbr, linear_quantile, torch_nn])
def test_models_zero_eval_rows(family_mod: object, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("F4_SKIP_GPU", "1")
    X_tr, y_tr, w_tr, X_ev = _make_small_xy(n_tr=40, n_ev=5, seed=512)
    X_ev0 = X_ev.iloc[:0].copy()
    taus = [0.10, 0.50, 0.90]

    Q0 = family_mod.fit_predict_quantiles(X_tr, y_tr, w_tr, X_ev0, tau_grid=taus, seed=42)
    assert Q0.shape == (0, 3)

    aux0 = family_mod.fit_predict_quantiles(X_tr, y_tr, w_tr, X_ev0, tau_grid=taus, seed=42, return_aux=True)
    assert aux0["Q"].shape == (0, 3)
    assert aux0["mu_hat"].shape == (0,)
    assert aux0["sigma_hat"].shape == (0,)


@pytest.mark.parametrize("family_mod", [hgbr, linear_quantile, torch_nn])
def test_models_zero_and_tiny_train_rows(family_mod: object, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("F4_SKIP_GPU", "1")
    X_tr, y_tr, w_tr, X_ev = _make_small_xy(n_tr=10, n_ev=4, seed=513)
    taus = [0.10, 0.50, 0.90]

    # n_tr == 0: either ValueError or finite positive (n_ev, K)
    try:
        Q_z = family_mod.fit_predict_quantiles(X_tr.iloc[:0], y_tr[:0], w_tr[:0], X_ev, tau_grid=taus, seed=42)
        assert Q_z.shape == (4, 3) and np.isfinite(Q_z).all() and (Q_z > 0.0).all()
    except ValueError:
        pass

    for k_tr in (1, 3):
        Q_t = family_mod.fit_predict_quantiles(X_tr.iloc[:k_tr], y_tr[:k_tr], w_tr[:k_tr], X_ev, tau_grid=taus, seed=42)
        assert Q_t.shape == (4, 3)
        assert np.isfinite(Q_t).all() and (Q_t > 0.0).all()
        assert (np.diff(Q_t, axis=1) >= -1e-9).all()


@pytest.mark.parametrize("family_mod", [hgbr, linear_quantile, torch_nn])
def test_models_weird_and_huge_category_ids(family_mod: object, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("F4_SKIP_GPU", "1")
    X_tr, y_tr, w_tr, X_ev = _make_small_xy(n_tr=40, n_ev=5, seed=514)
    X_tr_huge = X_tr.copy()
    X_tr_huge.iloc[0, X_tr_huge.columns.get_loc("carrier_id")] = 10**8
    X_ev_weird = X_ev.copy()
    X_ev_weird["carrier_id"] = np.array([-5, 0, 250, 300, 10**7], dtype=np.int64)
    taus = [0.10, 0.50, 0.90]

    Q = family_mod.fit_predict_quantiles(X_tr_huge, y_tr, w_tr, X_ev_weird, tau_grid=taus, seed=42)
    assert Q.shape == (5, 3)
    assert np.isfinite(Q).all() and (Q > 0.0).all()
    assert (np.diff(Q, axis=1) >= -1e-9).all()


@pytest.mark.parametrize("family_mod", [linear_quantile, torch_nn])
def test_models_df_train_ndarray_eval_alignment(family_mod: object, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("F4_SKIP_GPU", "1")
    rng = np.random.default_rng(515)
    n_tr, n_ev = 80, 6
    X_tr = pd.DataFrame({
        "carrier_id": rng.integers(2, 6, size=n_tr, dtype=np.int32),
        "f_signal": rng.normal(0.0, 2.0, size=n_tr).astype(np.float32),
    })
    y_tr = np.clip(160.0 + 35.0 * X_tr["f_signal"].to_numpy() + rng.normal(0.0, 5.0, size=n_tr), 20.0, 500.0)
    w_tr = np.ones(n_tr, dtype=np.float64)
    X_ev_df = pd.DataFrame({
        "carrier_id": np.array([2, 3, 4, 5, 2, 3], dtype=np.int32),
        "f_signal": np.array([-2.0, -1.0, 0.0, 1.0, 2.0, 3.0], dtype=np.float32),
    })
    X_ev_np = X_ev_df.to_numpy(dtype=np.float32)
    taus = [0.10, 0.50, 0.90]

    Q_df = family_mod.fit_predict_quantiles(X_tr, y_tr, w_tr, X_ev_df, tau_grid=taus, seed=42)
    Q_np = family_mod.fit_predict_quantiles(X_tr, y_tr, w_tr, X_ev_np, tau_grid=taus, seed=42)
    np.testing.assert_allclose(Q_np, Q_df, atol=1e-3, rtol=1e-3)


def test_ensemble_cqr_yref_nan_filtered() -> None:
    taus = np.array([0.10, 0.50, 0.97], dtype=np.float64)
    Q_ref = np.tile(np.array([[80.0, 150.0, 260.0]]), (20, 1))
    y_ref = np.full(20, 175.0)
    y_ref[0] = np.nan
    y_ref[5] = np.inf
    w_ref = np.ones(20, dtype=np.float64)
    w_ref[1] = np.nan
    carriers = np.array(["LSP_0001"] * 10 + ["LSP_0006"] * 10, dtype=object)

    cal = ensemble.fit_conformal_drift_calibrator(Q_ref, y_ref, carriers, tau_grid=taus, sample_weight=w_ref)
    assert np.isfinite(cal["delta_glob"]).all()
    for c_k, d_g in cal["carrier_deltas"].items():
        assert np.isfinite(d_g).all(), f"Non-finite delta for {c_k}"
    for c_k, k_g in cal["carrier_kappa"].items():
        assert np.isfinite(k_g), f"Non-finite kappa for {c_k}"


def test_ensemble_fit_blend_edge_cases() -> None:
    taus3 = np.array([0.10, 0.50, 0.90], dtype=np.float64)
    # n == 0
    w0 = ensemble.fit_quantile_blend_weights([np.empty((0, 3)), np.empty((0, 3))], np.empty(0), tau_grid=taus3)
    assert w0.shape == (2, 3)
    np.testing.assert_allclose(w0, np.full((2, 3), 0.5))

    # NaN in Q_oof / y_oof / w
    q1 = np.tile(np.array([[100.0, 150.0, 220.0]]), (10, 1))
    q2 = np.tile(np.array([[110.0, 160.0, 230.0]]), (10, 1))
    q1[0, 0] = np.nan
    y = np.full(10, 155.0)
    y[1] = np.nan
    w = np.ones(10, dtype=np.float64)
    w[2] = np.nan
    w_nan = ensemble.fit_quantile_blend_weights([q1, q2], y, tau_grid=taus3, sample_weight=w)
    assert np.isfinite(w_nan).all()
    np.testing.assert_allclose(w_nan.sum(axis=0), np.ones(3), atol=1e-6)

    # m == 1 and k == 1
    w_m1 = ensemble.fit_quantile_blend_weights([q1[3:]], y[3:], tau_grid=taus3)
    assert w_m1.shape == (1, 3) and np.allclose(w_m1, 1.0)
    w_k1 = ensemble.fit_quantile_blend_weights([q1[3:, :1], q2[3:, :1]], y[3:], tau_grid=[0.50])
    assert w_k1.shape == (2, 1) and np.allclose(w_k1.sum(axis=0), 1.0)


def test_ensemble_blend_nan_times_zero_and_neg() -> None:
    q_good = np.array([[100.0, 150.0], [120.0, 180.0]], dtype=np.float64)
    q_nan = np.array([[np.nan, 140.0], [np.nan, 170.0]], dtype=np.float64)
    out = ensemble.blend_quantiles([q_nan, q_good], weights=[0.0, 1.0], enforce_monotone=True)
    np.testing.assert_allclose(out, q_good)

    out_neg = ensemble.blend_quantiles([q_good, q_good + 10.0], weights=[-1.0, 2.0], enforce_monotone=True)
    assert np.isfinite(out_neg).all() and (np.diff(out_neg, axis=1) >= 0.0).all()

    with pytest.raises(ValueError, match="2D"):
        ensemble.blend_quantiles([np.array([10.0, 20.0])])


# ---------------------------------------------------------------------------
# 4. Pipeline Modules: stage_stats, censoring, features, cv_split, metrics (Tests 19-26)
# ---------------------------------------------------------------------------

def test_stage_stats_dup_pkg_no_and_inversions() -> None:
    core, stages, _ = _make_synthetic_data(n_train=40, seed=519)
    t_cut = pd.Timestamp("2026-09-25 00:00:00")
    core_dup = pd.concat([core, core.iloc[:2]], ignore_index=True)
    st_sub = stages.iloc[:20].copy()  # len(st_sub) != len(core_dup)
    res = stage_stats.compute_causal_stage_stats(core_dup, st_sub, t_cut)
    assert len(res["carrier_stats"]) > 0

    # All stage timestamps inverted (< issue_time)
    st_inv = stages.copy()
    for col in stage_stats.DEFAULT_SIGNAL_STAGE_COLS:
        if col in st_inv.columns:
            st_inv[col] = core["issue_time"] - pd.Timedelta(hours=12)
    res_inv = stage_stats.compute_causal_stage_stats(core, st_inv, t_cut)
    assert np.allclose(res_inv["carrier_stats"]["hist_stage_inv_rate"].to_numpy(), 1.0)

    # All stage timestamps >= t_cut
    st_fut = stages.copy()
    for col in stage_stats.DEFAULT_SIGNAL_STAGE_COLS:
        if col in st_fut.columns:
            st_fut[col] = t_cut + pd.Timedelta(hours=1)
    res_fut = stage_stats.compute_causal_stage_stats(core, st_fut, t_cut)
    assert np.isfinite(res_fut["global_mean"]) and res_fut["global_mean"] > 0.0


def test_censoring_single_nat_pay_time_isolated() -> None:
    t_cut = pd.Timestamp("2026-09-15 00:00:00")
    n = 10
    pay_times = pd.to_datetime([pd.Timestamp("2026-08-05") + pd.Timedelta(days=i * 4) for i in range(n)])
    pay_times_nat = pay_times.copy()
    pay_times_nat.values[0] = np.datetime64("NaT")
    df = pd.DataFrame({
        "pkg_no": [f"P_{i}" for i in range(n)],
        "lgs_company_nm": ["LSP_0006"] * n,
        "pay_time": pay_times_nat,
        "sign_time": [t_cut - pd.Timedelta(hours=1)] * n,
    })
    y_bad = np.array([100.0, np.nan, np.inf, -5.0, 120.0, 150.0, 180.0, 200.0, 250.0, 300.0])
    w = censoring.compute_ipcw_weights(df, t_cut, y_hours=y_bad)
    assert w.shape == (n,)
    assert np.isfinite(w).all() and (w > 0.0).all()
    assert float(np.std(w[1:])) > 0.01


def test_features_zero_row_cutoffs(tmp_path: Path) -> None:
    core, stages, test_df = _make_synthetic_data(n_train=60, n_test=8, seed=521)
    sp_empty_tr = cv_split.SplitSpec(
        name="empty_tr",
        t_cut=pd.Timestamp("2026-07-01 00:00:00"),
        val_start=pd.Timestamp("2026-08-05 00:00:00"),
        val_end=pd.Timestamp("2026-09-14 00:00:00"),
    )
    (X_tr0, y_tr0, w_tr0, _), (X_val1, _, _) = features.build_fold_datasets(
        sp_empty_tr, cfg=config, train_core_df=core, train_stages_df=stages
    )
    assert len(X_tr0) == 0 and len(y_tr0) == 0 and len(w_tr0) == 0
    assert len(X_val1) > 0 and list(X_tr0.columns) == list(X_val1.columns)

    sp_empty_val = cv_split.SplitSpec(
        name="empty_val",
        t_cut=pd.Timestamp("2026-09-05 00:00:00"),
        val_start=pd.Timestamp("2026-12-01 00:00:00"),
        val_end=pd.Timestamp("2026-12-10 00:00:00"),
    )
    (X_tr1, _, _, _), (X_val0, y_val0, _) = features.build_fold_datasets(
        sp_empty_val, cfg=config, train_core_df=core, train_stages_df=stages
    )
    assert len(X_tr1) > 0 and len(X_val0) == 0 and len(y_val0) == 0

    (X_t_full, _, _, _), (X_te0, _) = features.build_test_features(
        cfg=config, train_core_df=core, train_stages_df=stages, test_df=test_df.iloc[:0], t_cut=None
    )
    assert len(X_te0) == 0 and list(X_t_full.columns) == list(X_te0.columns)


def test_features_mixed_int32_train_str_test(tmp_path: Path) -> None:
    core, stages, test_df = _make_synthetic_data(n_train=120, n_test=15, seed=522)
    proc_dir = tmp_path / "data" / "processed"
    cat_maps = fx.write_synthetic_category_maps(core, proc_dir)
    core_int = fx.encode_df_with_category_maps(core, cat_maps, proc_dir)
    cfg_ns = fx.clone_config_with_paths(config, tmp_path)

    test_str = test_df.copy()
    test_str.loc[0, "shpp_chnl"] = "CH_0051_UNSEEN"
    test_str.loc[1, "shpp_city_nm"] = "CITY_UNSEEN"
    test_str.loc[2, "shpp_post_no"] = "POST_UNSEEN"

    (X_tr, _, _, _), (X_te, m_te) = features.build_test_features(
        cfg=cfg_ns, train_core_df=core_int, train_stages_df=stages, test_df=test_str
    )
    assert X_tr.shape[1] == X_te.shape[1] == 115
    assert list(X_tr.columns) == list(X_te.columns)
    assert np.isfinite(X_te.to_numpy(dtype=np.float64)).all()
    assert X_te.loc[0, "is_chnl_unk"] == 1.0
    assert X_te.loc[1, "is_city_unk"] == 1.0
    assert X_te.loc[2, "is_post_unk"] == 1.0
    assert set(m_te["lgs_company_nm"]).issubset(set(test_str["lgs_company_nm"]))


def test_features_pack2_pack3_no_21bit_collision() -> None:
    p2 = features._pack2(np.array([1, 1]), np.array([0, 2**21]))
    assert p2[0] != p2[1]
    p3 = features._pack3(np.array([1, 1]), np.array([0, 2**21]), np.array([3, 3]))
    assert p3[0] != p3[1]


def test_features_extreme_outliers_and_unseen_nulls() -> None:
    core, stages, _ = _make_synthetic_data(n_train=120, seed=523)
    sp = cv_split.SplitSpec(
        name="outliers",
        t_cut=pd.Timestamp("2026-09-05 00:00:00"),
        val_start=pd.Timestamp("2026-09-05 00:00:00"),
        val_end=pd.Timestamp("2026-09-14 00:00:00"),
    )
    vmask = (core["pay_time"] >= sp.val_start) & (core["pay_time"] < sp.val_end)
    v_idx = core.index[vmask]
    core.loc[v_idx[0], "weight"] = -100.0
    core.loc[v_idx[1], "weight"] = np.nan
    core.loc[v_idx[2], "weight"] = np.inf
    core.loc[v_idx[3], "weight"] = 1e15
    core.loc[v_idx[0], "pkg_goods_cnt"] = 0
    core.loc[v_idx[1], "pkg_goods_cnt"] = -5
    core.loc[v_idx[2], "issue_time"] = core.loc[v_idx[2], "pay_time"] - pd.Timedelta(hours=1)
    core.loc[v_idx[0], "shpp_chnl"] = "CH_UNSEEN_EXT"
    core.loc[v_idx[3], "lgs_company_nm"] = None

    (X_tr, _, w_tr, _), (X_val, _, _) = features.build_fold_datasets(
        sp, cfg=config, train_core_df=core, train_stages_df=stages
    )
    assert np.isfinite(X_tr.to_numpy(dtype=np.float64)).all()
    assert np.isfinite(X_val.to_numpy(dtype=np.float64)).all()
    assert np.isfinite(w_tr).all()
    assert X_val.iloc[0]["is_chnl_unk"] == 1.0
    assert X_val.iloc[2]["is_zero_or_neg_issue_lag"] == 1.0


def test_cv_split_nat_and_leakage_boundaries() -> None:
    core, _, _ = _make_synthetic_data(n_train=40, seed=524)
    t_cut = pd.Timestamp("2026-09-05 00:00:00")
    for col in ("sign_time", "pay_time", "issue_time"):
        bad_df = core.copy()
        bad_df.loc[0, col] = pd.NaT
        with pytest.raises(ValueError, match="NaT"):
            cv_split.filter_train_by_cutoff(bad_df, t_cut)

    with pytest.raises(ValueError, match="val_start"):
        cv_split.get_val_slice(core, t_cut, t_cut)

    tr = cv_split.filter_train_by_cutoff(core, t_cut)
    va = cv_split.get_val_slice(core, t_cut, pd.Timestamp("2026-09-14 00:00:00"))
    va_bad = va.copy()
    va_bad.iloc[0, va_bad.columns.get_loc("sign_time")] = t_cut - pd.Timedelta(hours=1)
    with pytest.raises(cv_split.LeakageError):
        cv_split.assert_no_leakage(tr, va_bad, t_cut)


def test_metrics_mixed_type_dup_pkg_no() -> None:
    bad_df = pd.DataFrame({"pkg_no": [1, "1"], "pred_hours": [10.0, 20.0]})
    with pytest.raises(ValueError, match="duplicate"):
        metrics.validate_submission_df(bad_df, ["1"])

    for bad_val in (0.0, -1.0, np.nan):
        bad_v = pd.DataFrame({"pkg_no": ["P1"], "pred_hours": [bad_val]})
        with pytest.raises(ValueError, match="finite"):
            metrics.validate_submission_df(bad_v, ["P1"])


# ---------------------------------------------------------------------------
# 5. PDF Parser & Deliverable Edge Cases (Tests 27-30)
# ---------------------------------------------------------------------------

def test_pure_python_pdf_type0_literal_tounicode(tmp_path: Path) -> None:
    cmap_stm = zlib.compress(
        b"/CIDInit /ProcSet findresource begin\n12 dict begin\nbegincmap\n"
        b"1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
        b"5 beginbfchar\n<0001> <4F5C>\n<0002> <54C1>\n<0003> <8BF4>\n<0004> <660E>\n<0005> <5355>\nendbfchar\n"
        b"endcmap\nend\nend\n"
    )
    cont_stm = zlib.compress(
        b"BT /F1 12 Tf 50 750 Td [ (\\000\\001\\000\\002\\000\\003) -20 (\\000\\004\\000\\005) ] TJ ET"
    )
    lit_pdf = tmp_path / "type0_literal.pdf"
    objs = [
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] /Resources << /Font << /F1 4 0 R >> >> /Contents 6 0 R >>\nendobj\n",
        b"4 0 obj\n<< /Type /Font /Subtype /Type0 /Encoding /Identity-H /ToUnicode 5 0 R >>\nendobj\n",
        f"5 0 obj\n<< /Length {len(cmap_stm)} /Filter /FlateDecode >>\nstream\n".encode("ascii") + cmap_stm + b"\nendstream\nendobj\n",
        f"6 0 obj\n<< /Length {len(cont_stm)} /Filter /FlateDecode >>\nstream\n".encode("ascii") + cont_stm + b"\nendstream\nendobj\n",
    ]
    lit_pdf.write_bytes(b"%PDF-1.4\n" + b"".join(objs) + b"trailer\n<< /Size 7 /Root 1 0 R >>\n%%EOF\n")
    info = fx._pure_python_inspect_pdf(lit_pdf)
    assert info["valid_pdf"] is True
    assert "作品说明单" in info["pages_text"][0]

    # Exercise the real fallback parser independently of installed PDF extras or
    # the current report's editorial length. Deliverable rules are tested by E2E.
    with mock.patch.dict(sys.modules, {"pypdf": None, "fitz": None}), mock.patch.dict(
        os.environ, {"F4_PDF_PYTHON": str(tmp_path / "nonexistent_py.exe")}
    ):
        rep_info = fx.inspect_pdf(lit_pdf)
    assert rep_info["valid_pdf"] is True
    assert rep_info["backend"] == "pure_python"
    assert rep_info["page_count"] == 1
    assert "作品说明单" in rep_info["pages_text"][0]


def test_validate_report_rejects_outline_stuffed_blank_pages(tmp_path: Path) -> None:
    rep_dir = tmp_path / "rep_outline"
    rep_dir.mkdir()
    fx.build_mock_pdf(
        rep_dir / "F4_solution_report.pdf",
        6,
        ["《作品说明单》", "   ", "   ", "   ", "   ", "   "],
        outlines=[
            "ME pen_ontime pen_severe 严格版 基线 Baseline 校准 quantile 防泄漏 sign_time"
            + " 补齐字数" * 150
        ],
    )
    (rep_dir / "src.tex").write_text("source", encoding="utf-8")
    ok, _, _ = fx.validate_report_deliverable(rep_dir)
    assert ok is False


def test_validate_report_rejects_replacement_char_mojibake(tmp_path: Path) -> None:
    rep_dir = tmp_path / "rep_moji"
    rep_dir.mkdir()
    fx.build_mock_pdf(
        rep_dir / "F4_solution_report.pdf",
        2,
        [
            "《作品说明单》 ME pen_ontime pen_severe 基线 校准 防泄漏 sign_time \ufffd " + "说明正文" * 150,
            "第二页正文" * 50,
        ],
    )
    (rep_dir / "src.tex").write_text("source", encoding="utf-8")
    ok, _, _ = fx.validate_report_deliverable(rep_dir)
    assert ok is False


def test_pure_python_pdf_objstm_and_truncated_eof(tmp_path: Path) -> None:
    obj_pdf = tmp_path / "objstm.pdf"
    fx.build_mock_pdf(obj_pdf, 3, ["《作品说明单》", "第二页", "第三页"], use_objstm=True)
    info = fx._pure_python_inspect_pdf(obj_pdf)
    assert info["valid_pdf"] is True and info["page_count"] == 3
    assert "作品说明单" in info["pages_text"][0]

    trunc_pdf = tmp_path / "trunc.pdf"
    fx.build_mock_pdf(trunc_pdf, 2, ["A", "B"], omit_eof=True)
    assert fx._pure_python_inspect_pdf(trunc_pdf)["valid_pdf"] is False

    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    assert fx.inspect_pdf(empty_pdf)["valid_pdf"] is False

    non_pdf = tmp_path / "bad.pdf"
    non_pdf.write_text("hello", encoding="utf-8")
    assert fx.inspect_pdf(non_pdf)["valid_pdf"] is False


# ---------------------------------------------------------------------------
# V4 regression tests: constant-column OOD safety, de-cliffed congestion,
# full-train recency decoupling, and V4 GBDT/tail_classifier contracts
# ---------------------------------------------------------------------------
def test_v4_torch_nn_and_linear_constant_unk_col_no_ood_explosion() -> None:
    """Zero-variance train cols (e.g. is_post_unk=0 on train, 1 on 47% of test) must NOT explode eval predictions."""
    from src.models import linear_quantile, torch_nn

    rng = np.random.default_rng(701)
    n_tr, n_ev = 240, 60
    X_tr = pd.DataFrame({
        "f1": rng.normal(0.0, 1.0, n_tr).astype(np.float32),
        "f2": rng.uniform(100.0, 220.0, n_tr).astype(np.float32),
        "is_post_unk": np.zeros(n_tr, dtype=np.float32),
        "carrier_id": rng.integers(2, 5, size=n_tr, dtype=np.int32),
    })
    y_tr = (150.0 + 15.0 * X_tr["f1"].to_numpy() + rng.exponential(20.0, n_tr)).astype(np.float64)
    w_tr = np.ones(n_tr, dtype=np.float64)

    X_ev0 = pd.DataFrame({
        "f1": rng.normal(0.0, 1.0, n_ev).astype(np.float32),
        "f2": rng.uniform(100.0, 220.0, n_ev).astype(np.float32),
        "is_post_unk": np.zeros(n_ev, dtype=np.float32),
        "carrier_id": rng.integers(2, 5, size=n_ev, dtype=np.int32),
    })
    X_ev1 = X_ev0.copy()
    X_ev1["is_post_unk"] = 1.0

    Q_nn0 = torch_nn.fit_predict_quantiles(X_tr, y_tr, w_tr, X_ev0, epochs=6, batch_size=64, use_gpu=False, seed=42)
    Q_nn1 = torch_nn.fit_predict_quantiles(X_tr, y_tr, w_tr, X_ev1, epochs=6, batch_size=64, use_gpu=False, seed=42)
    np.testing.assert_allclose(Q_nn0, Q_nn1, atol=1e-4)

    Q_lin0 = linear_quantile.fit_predict_quantiles(X_tr, y_tr, w_tr, X_ev0, seed=42)
    Q_lin1 = linear_quantile.fit_predict_quantiles(X_tr, y_tr, w_tr, X_ev1, seed=42)
    np.testing.assert_allclose(Q_lin0, Q_lin1, atol=1e-4)


def test_v4_gbdt_triad_and_catboost_ipcw_weight_sensitivity() -> None:
    """LightGBM, XGBoost-Q, and CatBoost-Q must return finite monotone quantiles and honor IPCW weights."""
    from src.models import catboost_q, lgbm, xgb_q

    rng = np.random.default_rng(702)
    n_tr, n_ev = 220, 40
    X_tr = pd.DataFrame({
        "te_c_wh_mean": rng.uniform(120.0, 220.0, n_tr).astype(np.float32),
        "log_weight": rng.normal(5.0, 1.0, n_tr).astype(np.float32),
        "carrier_id": rng.integers(2, 6, size=n_tr, dtype=np.int32),
    })
    y_tr = np.where(np.arange(n_tr) < n_tr // 2, 120.0, 260.0) + rng.normal(0.0, 8.0, n_tr)
    X_ev = X_tr.iloc[:n_ev].reset_index(drop=True)
    w_unif = np.ones(n_tr, dtype=np.float64)
    w_slow = np.where(np.arange(n_tr) < n_tr // 2, 0.2, 5.0)
    taus = np.asarray(config.TAU_GRID, dtype=np.float64)

    for fn, kw in (
        (lgbm.fit_predict_quantiles, dict(n_estimators=20, num_leaves=15, min_child_samples=10, max_bin=63)),
        (xgb_q.fit_predict_quantiles, dict(n_estimators=20, max_depth=4, min_child_weight=5.0, use_gpu=False)),
        (catboost_q.fit_predict_quantiles, dict(iterations=30, depth=4)),
    ):
        Q1 = fn(X_tr, y_tr, w_unif, X_ev, tau_grid=taus, seed=42, **kw)
        Q2 = fn(X_tr, y_tr, w_slow, X_ev, tau_grid=taus, seed=42, **kw)
        assert Q1.shape == (n_ev, len(taus)) and np.isfinite(Q1).all()
        assert (np.diff(Q1, axis=1) >= -1e-6).all()
        assert float(np.mean(Q2[:, 4])) > float(np.mean(Q1[:, 4])) + 15.0


def test_v4_tail_classifier_with_business_features_contract() -> None:
    """Stage-2 business-feature tail classifier returns calibrated finite probabilities in (0, 1)."""
    from src import tail_classifier

    rng = np.random.default_rng(703)
    taus = np.asarray(config.TAU_GRID, dtype=np.float64)
    n_fit, n_tgt = 400, 80
    base = np.linspace(90.0, 310.0, len(taus))
    Q_fit = np.tile(base, (n_fit, 1)) + rng.normal(0.0, 5.0, (n_fit, len(taus)))
    Q_fit = np.maximum.accumulate(Q_fit, axis=1)
    y_fit = Q_fit[:, 4] + rng.exponential(45.0, n_fit)
    c_fit = rng.choice(["LSP_0001", "LSP_0004", "LSP_0006"], size=n_fit)
    Q_tgt = np.tile(base, (n_tgt, 1)) + rng.normal(0.0, 5.0, (n_tgt, len(taus)))
    Q_tgt = np.maximum.accumulate(Q_tgt, axis=1)
    c_tgt = rng.choice(["LSP_0001", "LSP_0004", "LSP_0006"], size=n_tgt)
    ex_fit = pd.DataFrame({c: rng.uniform(0.5, 2.0, n_fit).astype(np.float32) for c in tail_classifier.TAIL_BUSINESS_FEATS})
    ex_tgt = pd.DataFrame({c: rng.uniform(0.5, 2.0, n_tgt).astype(np.float32) for c in tail_classifier.TAIL_BUSINESS_FEATS})

    res = tail_classifier.fit_predict_severe_tail_prob(
        Q_fit, y_fit, c_fit, Q_tgt, c_tgt, taus,
        extra_fit=ex_fit, extra_target=ex_tgt, seed=42,
    )
    p = res["p_severe_target"]
    assert p.shape == (n_tgt,) and np.isfinite(p).all()
    assert float(p.min()) >= 0.0 and float(p.max()) <= 1.0


def test_v4_full_train_recency_decoupling_and_additive_wh_prior() -> None:
    """build_test_features(use_full_train=True) retains all post-Sep21 signed rows while anchoring recency at Sep21."""
    core, stages, test_df = _make_synthetic_data(n_train=300, n_test=30, seed=704)
    # Mark some rows near Sep 18 as signed AFTER Sep 21 (slow parcels)
    late_mask = core["pay_time"] >= pd.Timestamp("2026-09-14 00:00:00")
    core.loc[late_mask, "sign_time"] = pd.Timestamp("2026-09-28 00:00:00")
    stages.loc[late_mask, "sign_time"] = pd.Timestamp("2026-09-28 00:00:00")

    (X_cens, y_cens, _, _), _ = features.build_test_features(
        cfg=config, train_core_df=core, train_stages_df=stages, test_df=test_df, use_full_train=False
    )
    (X_full, y_full, w_full, _), (X_te, _) = features.build_test_features(
        cfg=config, train_core_df=core, train_stages_df=stages, test_df=test_df, use_full_train=True
    )
    assert len(X_full) == len(core)
    assert len(X_full) > len(X_cens)
    assert X_full.shape[1] == X_te.shape[1] == 115
    assert np.isfinite(w_full).all() and float(w_full.max()) <= 1.5


def test_v4_1_drift_floor_ipcw_align_and_surge_right_tail_floor() -> None:
    """Verify V4.1 3-day block drift floor, IPCW baseline alignment, and surging-carrier right-tail spread floor."""
    rng = np.random.default_rng(711)
    taus = np.asarray(config.TAU_GRID, dtype=np.float64)
    i50 = int(np.argmin(np.abs(taus - 0.50)))
    i90 = int(np.argmin(np.abs(taus - 0.90)))

    n_per_c = 600
    days_c = np.tile(np.arange(18), n_per_c // 18 + 1)[:n_per_c]
    pay_c = pd.Timestamp("2026-09-03") + pd.to_timedelta(days_c, unit="D")
    fold_c = np.where(days_c < 9, 1, 2).astype(np.int32)

    base = np.linspace(110.0, 320.0, len(taus))
    Q_c1 = np.tile(base, (n_per_c, 1))
    # Carrier A: identical fold means (2-fold std ~ 0) but oscillating 3-day temporal blocks!
    shift_3d = np.where((days_c // 3) % 2 == 0, -25.0, +45.0)
    y_c1 = Q_c1[:, i50] + shift_3d + rng.exponential(35.0, n_per_c)
    Q_c2 = np.tile(base + 20.0, (n_per_c, 1))
    y_c2 = Q_c2[:, i50] + np.where(fold_c == 1, -10.0, +35.0) + rng.exponential(35.0, n_per_c)

    Q_oof = np.vstack([Q_c1, Q_c2])
    y_oof = np.concatenate([y_c1, y_c2])
    c_oof = np.array(["LSP_0001"] * n_per_c + ["LSP_0006"] * n_per_c, dtype=object)
    v_oof = np.full(len(y_oof), 100.0, dtype=np.float64)
    f_oof = np.concatenate([fold_c, fold_c])
    pt_oof = np.concatenate([pay_c.to_numpy(), pay_c.to_numpy()])

    st = calibrate._fit_asymmetric_cqr_and_drift(
        Q_oof, taus, y_oof, c_oof, v_oof, f_oof,
        damp_pos=0.31, damp_neg=0.08, m0=1000.0, recent_fold_weight=0.85,
        surge_alpha=0.14, surge_thresh=1.15, pay_time_oof=pt_oof,
        block_drift_scale=0.78, drift_floor_ratio=0.65, surge_tail_floor_w=1.0,
    )
    assert st["carrier_drift_r"]["LSP_0001"] >= 0.65 * st["drift_r_glob"] - 1e-12
    assert st["carrier_drift_s"]["LSP_0001"] >= 0.65 * st["drift_s_glob"] - 1e-12
    assert st["carrier_drift_r"]["LSP_0001"] > 0.005

    # Surging carrier (LSP_0001 vol=300 vs ref=100) with WH2 (lower q90, wide q995) vs WH5 (higher q90, compressed q995)
    n_t = 120
    Q_wh2 = np.tile(base, (n_t // 2, 1))
    Q_wh5 = np.tile(base + 30.0, (n_t // 2, 1))
    Q_wh5[:, taus > 0.90] = Q_wh5[:, i90 : i90 + 1] + 5.0  # artificially compressed extreme tail
    Q_tgt = np.vstack([Q_wh2, Q_wh5])
    c_tgt = np.array(["LSP_0001"] * n_t, dtype=object)
    v_tgt = np.full(n_t, 300.0, dtype=np.float64)
    Q_cal, _ = calibrate._apply_cqr_to_target(Q_tgt, taus, c_tgt, v_tgt, st, ipcw_align_alpha=0.0)
    # WH5 right tail must stay strictly above WH2 after surge_tail_floor_w=1.0
    assert float(Q_cal[n_t // 2 :, -1].mean()) > float(Q_cal[: n_t // 2, -1].mean()) + 15.0

    # IPCW baseline alignment compensates downward shift on Q_tgt < Q_oof_rec without exceeding cap
    Q_down = np.tile(base + 20.0 - 5.0, (100, 1))
    c_down = np.array(["LSP_0006"] * 100, dtype=object)
    Q_no_al, _ = calibrate._apply_cqr_to_target(Q_down, taus, c_down, None, st, ipcw_align_alpha=0.0)
    Q_al, _ = calibrate._apply_cqr_to_target(Q_down, taus, c_down, None, st, ipcw_align_alpha=1.0, ipcw_align_cap=6.0)
    assert float((Q_al[:, i50] - Q_no_al[:, i50]).mean()) == pytest.approx(5.0, abs=0.5)


def test_v4_1_te_c_wh_p312_additive_warehouse_prior_and_predict_test_delegation(tmp_path: Path) -> None:
    """te_c_wh_p312 inherits additive warehouse severe-tail prior on unseen carrier x wh; predict_test hints v2_pipeline."""
    import subprocess
    import sys

    core, stages, test_df = _make_synthetic_data(n_train=400, n_test=40, seed=712)
    c_col = "lgs_company_nm"
    w_col = "stk_cate_tp_nm"
    c_target = sorted(core[c_col].unique())[0]
    wh_vals = sorted(core[w_col].unique())
    wh_fast, wh_slow = wh_vals[0], wh_vals[-1]
    assert wh_fast != wh_slow
    # Make wh_slow globally very slow (>312h) for other carriers while c_target only uses wh_fast in train
    core.loc[core[c_col] == c_target, w_col] = wh_fast
    core.loc[core[w_col] == wh_fast, "y_total_hours"] = 120.0
    core.loc[core[w_col] == wh_slow, "y_total_hours"] = 360.0
    core["sign_time"] = core["pay_time"] + pd.to_timedelta(core["y_total_hours"], unit="h")
    stages["sign_time"] = core["sign_time"]

    te = test_df.iloc[:20].copy().reset_index(drop=True)
    te[c_col] = c_target
    te.loc[:9, w_col] = wh_fast
    te.loc[10:, w_col] = wh_slow

    _, (X_te, _) = features.build_test_features(
        cfg=config, train_core_df=core, train_stages_df=stages, test_df=te, use_full_train=True
    )
    p312_wh2 = float(X_te.loc[:9, "te_c_wh_p312"].mean())
    p312_wh5 = float(X_te.loc[10:, "te_c_wh_p312"].mean())
    assert p312_wh5 > p312_wh2 + 0.15

    proc = subprocess.run(
        [sys.executable, "-m", "src.predict_test", "--help"],
        cwd=str(tmp_path),
        env=config.get_w_subprocess_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "run_pipeline.py" in proc.stdout and "--legacy-v1" in proc.stdout


def test_v5_empirical_survival_ipcw_and_nonuniform_arrivals() -> None:
    """Empirical censoring survival G_hat_C(y_i) weights long durations strictly higher and handles non-uniform volume."""
    from src import censoring

    t_cut = pd.Timestamp("2026-09-12 00:00:00")
    # Skewed arrival distribution: 80 recent orders (1-3d before t_cut) + 20 older orders (12-16d before t_cut)
    pay_recent = pd.date_range("2026-09-09", periods=80, freq="40min")
    pay_old = pd.date_range("2026-08-27", periods=20, freq="4h")
    pay_all = pay_old.append(pay_recent)
    y_h = np.concatenate([np.full(20, 260.0), np.full(80, 36.0)])
    sign_all = pay_all + pd.to_timedelta(y_h, unit="h")
    # Ensure strict sign_time < t_cut
    valid = sign_all < t_cut
    df = pd.DataFrame({"pay_time": pay_all[valid], "sign_time": sign_all[valid], "y_total_hours": y_h[valid]})
    w = censoring.compute_ipcw_weights(df, t_cut, y_hours=df["y_total_hours"].to_numpy(), recency_boost=0.0)
    assert np.all(np.isfinite(w)) and np.all(w > 0.0)
    assert float(np.mean(w)) == pytest.approx(1.0, abs=1e-6)
    # 260h parcels only survive in the 20 older cohorts -> much smaller G_hat_C(260) -> higher IPCW weight than 36h!
    w_slow = float(np.mean(w[df["y_total_hours"] > 200.0]))
    w_fast = float(np.mean(w[df["y_total_hours"] < 100.0]))
    assert w_slow > 2.5 * w_fast


def test_v5_time_blocked_oof_te_and_heavy_postcode_shrinkage() -> None:
    """Time-blocked OOF TE prevents same-timestamp leakage and shrinks noisy postcodes strongly (alpha=200)."""
    n = 500
    # Create an isolated 1-hour anomaly burst (same timestamp!) inside block 4 (all in the final 100 rows)
    pay = pd.date_range("2026-08-01", periods=n, freq="2h")
    pay_arr = pay.to_numpy().copy()
    pay_arr[420:440] = pd.Timestamp("2026-09-10 12:00:00")
    y = np.full(n, 150.0, dtype=np.float64)
    y[420:440] = 600.0  # anomaly burst on a single carrier/channel
    ids = {
        "carrier_id": np.full(n, 2, dtype=np.int32),
        "wh_id": np.full(n, 2, dtype=np.int32),
        "chnl_id": np.where((np.arange(n) >= 420) & (np.arange(n) < 440), 3, 2).astype(np.int32),
        "prvn_id": np.full(n, 2, dtype=np.int32),
        "city_id": np.full(n, 2, dtype=np.int32),
        "post_id": np.where(np.arange(n) < 10, 5, 2).astype(np.int32),
        "mode_id": np.full(n, 2, dtype=np.int32),
        "biz_id": np.full(n, 2, dtype=np.int32),
        "op_id": np.full(n, 2, dtype=np.int32),
        "start_air_id": np.full(n, 2, dtype=np.int32),
        "end_air_id": np.full(n, 2, dtype=np.int32),
        "route_id": np.full(n, 2, dtype=np.int32),
    }
    ev_ids = {k: np.array([2, 5], dtype=np.int32) for k in ids}
    # Give post_id=5 an extreme outlier in train (only 10 rows -> heavily shrunk by alpha=200!)
    y[:10] = 750.0
    tr_te, ev_te = features._compute_hierarchical_oof_te(
        ids, ev_ids, y, np.ones(n, dtype=np.float64), tr_pay_time=pay_arr
    )
    # All 20 burst rows (420..439) fall inside contiguous time block 4 -> chnl_id=3 has ZERO out-of-block observations
    # so te_chnl_mean on rows 420..439 MUST NOT see the 600h burst (interleaved %5 would leak ~550h!)
    assert float(np.mean(tr_te["te_chnl_mean"][420:440])) < 250.0
    # Heavy alpha=200 shrinkage on 10-row postcode 5 keeps ev_te[1] close to city prior (~160h), well below 210h
    assert float(ev_te["te_post_mean"][1]) < 210.0


def test_v5_native_catboost_and_uncapped_gbdt_cat_ids() -> None:
    """Non-HGBR GBDTs preserve categorical IDs > 250 without truncation; CatBoost fits cleanly with native cat_features."""
    from src.models import catboost_q, hgbr

    rng = np.random.default_rng(55)
    n_tr, n_ev = 120, 30
    X_tr = pd.DataFrame(
        {
            "num_a": rng.normal(0.0, 1.0, n_tr).astype(np.float32),
            "carrier_id": rng.integers(2, 6, size=n_tr).astype(np.int32),
            "chnl_id": rng.integers(260, 320, size=n_tr).astype(np.int32),
        }
    )
    X_ev = pd.DataFrame(
        {
            "num_a": rng.normal(0.0, 1.0, n_ev).astype(np.float32),
            "carrier_id": rng.integers(2, 6, size=n_ev).astype(np.int32),
            "chnl_id": rng.integers(260, 320, size=n_ev).astype(np.int32),
        }
    )
    # HGBR caps at 250 by default; max_cat_id=None preserves 260..319 intact
    tr_cap = hgbr._prepare_frame(X_tr, max_cat_id=250)
    tr_uncap = hgbr._prepare_frame(X_tr, max_cat_id=None)
    cat_cols = [c for c in tr_uncap.columns if c in hgbr._CANDIDATE_CAT_COLS and pd.api.types.is_integer_dtype(tr_uncap[c])]
    assert int(tr_cap["chnl_id"].max()) == 0
    assert int(tr_uncap["chnl_id"].min()) >= 260
    assert "chnl_id" in cat_cols and "carrier_id" in cat_cols

    y_tr = (140.0 + 15.0 * X_tr["num_a"].to_numpy() + 0.2 * X_tr["chnl_id"].to_numpy()).astype(np.float64)
    Q_cb = catboost_q.fit_predict_quantiles(
        X_tr, y_tr, np.ones(n_tr), X_ev, tau_grid=(0.50, 0.90, 0.97), iterations=15, depth=4, seed=42
    )
    assert Q_cb.shape == (n_ev, 3)
    assert np.all(np.isfinite(Q_cb))
    assert np.all(np.diff(Q_cb, axis=1) >= -1e-9)


def test_v5_exact_invshare_and_overcomp_relaxation() -> None:
    """Exact inverse-share leaves major carriers (w_g >= 0.10) untouched at 1.0x and overcomp_relax trims over-conservative carriers."""
    taus = np.asarray(config.TAU_GRID, dtype=np.float64)
    rng = np.random.default_rng(77)
    n_big, n_med, n_small = 2000, 1000, 200
    n = n_big + n_med + n_small
    carriers = np.array(["LSP_0006"] * n_big + ["LSP_0003"] * n_med + ["LSP_0004"] * n_small, dtype=object)
    base = np.linspace(110.0, 260.0, len(taus))
    Q_oof = np.tile(base, (n, 1)) + rng.normal(0.0, 2.0, size=(n, len(taus)))
    Q_oof = np.maximum.accumulate(Q_oof, axis=1)
    # LSP_0003 is massively over-compliant on OOF (y way below Q), LSP_0006 normal, LSP_0004 tight
    y_oof = Q_oof[:, int(np.argmin(np.abs(taus - 0.50)))] + rng.normal(0.0, 35.0, size=n)
    y_oof[carriers == "LSP_0003"] = 120.0 + rng.normal(0.0, 8.0, size=n_med)
    meta_oof = pd.DataFrame(
        {
            "pkg_no": [f"O{i}" for i in range(n)],
            "lgs_company_nm": carriers,
            "pay_time": pd.date_range("2026-09-03", periods=n, freq="2min"),
            "fold_idx": np.ones(n, dtype=np.int32),
        }
    )
    meta_tgt = meta_oof.copy()
    meta_tgt["pkg_no"] = [f"T{i}" for i in range(n)]

    cfg_base = {"severe_buffer_scale": 1.0, "damp_neg": 0.08, "overcomp_relax_gain": 0.0, "closed_loop_sev_gain": 0.0}
    cfg_inv = {"severe_buffer_scale": 1.8, "damp_neg": 0.08, "overcomp_relax_gain": 0.0, "closed_loop_sev_gain": 0.0}
    cfg_oc = {"severe_buffer_scale": 1.8, "damp_neg": 0.25, "overcomp_relax_gain": 0.50, "closed_loop_sev_gain": 0.20}

    T_base = calibrate.calibrate_and_optimize({"Q": Q_oof, "tau_grid": taus}, meta_oof, y_oof, {"Q": Q_oof, "tau_grid": taus}, meta_tgt, config=cfg_base)
    T_inv = calibrate.calibrate_and_optimize({"Q": Q_oof, "tau_grid": taus}, meta_oof, y_oof, {"Q": Q_oof, "tau_grid": taus}, meta_tgt, config=cfg_inv)
    T_oc = calibrate.calibrate_and_optimize({"Q": Q_oof, "tau_grid": taus}, meta_oof, y_oof, {"Q": Q_oof, "tau_grid": taus}, meta_tgt, config=cfg_oc)

    # Major carrier LSP_0006 (w_g = 2000/3200 = 0.625 >= 0.10) has IDENTICAL predictions under severe_buffer_scale=1.0 vs 1.8!
    m6 = carriers == "LSP_0006"
    assert np.allclose(T_base[m6], T_inv[m6], atol=1e-6)
    # Small carrier LSP_0004 (w_g = 0.0625 < 0.10) gets strictly >= prediction under severe_buffer_scale=1.8!
    m4 = carriers == "LSP_0004"
    assert float(np.mean(T_inv[m4])) >= float(np.mean(T_base[m4])) - 1e-6
    # Over-compliant LSP_0003 gets strictly tighter (lower mean) when damp_neg=0.25 & overcomp_relax_gain=0.50!
    m3 = carriers == "LSP_0003"
    assert float(np.mean(T_oc[m3])) < float(np.mean(T_inv[m3])) - 2.0



