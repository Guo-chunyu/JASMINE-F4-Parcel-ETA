from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from scipy.stats import norm

from src import config, metrics
from src.models import ensemble, hgbr, linear_quantile, torch_nn
from src.train_pipeline import run_train_pipeline
from tests.test_m2 import _make_synthetic_data


def _make_model_xy(
    n_train: int = 240,
    n_eval: int = 40,
    seed: int = 42,
    include_cat_ids: bool = True,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X_tr_dict: dict[str, np.ndarray] = {
        "f_num1": rng.normal(0.0, 1.0, size=n_train).astype(np.float32),
        "f_num2": rng.uniform(0.0, 10.0, size=n_train).astype(np.float32),
        "te_c_wh_chnl_mean": rng.uniform(110.0, 220.0, size=n_train).astype(np.float32),
    }
    X_ev_dict: dict[str, np.ndarray] = {
        "f_num1": rng.normal(0.0, 1.0, size=n_eval).astype(np.float32),
        "f_num2": rng.uniform(0.0, 10.0, size=n_eval).astype(np.float32),
        "te_c_wh_chnl_mean": rng.uniform(110.0, 220.0, size=n_eval).astype(np.float32),
    }
    if include_cat_ids:
        X_tr_dict["carrier_id"] = rng.integers(2, 10, size=n_train, dtype=np.int32)
        X_tr_dict["wh_id"] = rng.integers(2, 7, size=n_train, dtype=np.int32)
        X_tr_dict["mode_id"] = rng.integers(2, 5, size=n_train, dtype=np.int32)
        X_ev_dict["carrier_id"] = rng.integers(2, 10, size=n_eval, dtype=np.int32)
        X_ev_dict["wh_id"] = rng.integers(2, 7, size=n_eval, dtype=np.int32)
        X_ev_dict["mode_id"] = rng.integers(2, 5, size=n_eval, dtype=np.int32)

    X_tr = pd.DataFrame(X_tr_dict)
    X_ev = pd.DataFrame(X_ev_dict)
    y_tr = np.clip(
        80.0
        + 15.0 * X_tr["f_num1"].to_numpy()
        + 0.4 * X_tr["te_c_wh_chnl_mean"].to_numpy()
        + rng.exponential(45.0, size=n_train),
        15.0,
        900.0,
    ).astype(np.float64)
    y_ev = np.clip(
        80.0
        + 15.0 * X_ev["f_num1"].to_numpy()
        + 0.4 * X_ev["te_c_wh_chnl_mean"].to_numpy()
        + rng.exponential(45.0, size=n_eval),
        15.0,
        900.0,
    ).astype(np.float64)
    w_tr = np.ones(n_train, dtype=np.float64)
    return X_tr, y_tr, w_tr, X_ev, y_ev


@pytest.mark.parametrize("family_mod", [hgbr, linear_quantile, torch_nn])
def test_base_models_contract_n1_determinism_monotone_and_aux(family_mod: object) -> None:
    X_tr, y_tr, w_tr, X_ev, _ = _make_model_xy(n_train=160, n_eval=20, seed=77, include_cat_ids=True)
    taus = np.asarray(config.TAU_GRID, dtype=np.float64)

    Q1 = family_mod.fit_predict_quantiles(X_tr, y_tr, w_tr, X_ev, tau_grid=taus, seed=42)
    Q2 = family_mod.fit_predict_quantiles(X_tr, y_tr, w_tr, X_ev, tau_grid=taus, seed=42)
    assert Q1.shape == (len(X_ev), len(taus))
    assert np.isfinite(Q1).all()
    assert (Q1 > 0.0).all()
    assert (np.diff(Q1, axis=1) >= -1e-9).all()
    np.testing.assert_allclose(Q1, Q2, rtol=1e-5, atol=1e-5)

    # n=1 evaluation + ndarray input + unseen category IDs (0 and 999)
    Q_one = family_mod.fit_predict_quantiles(X_tr, y_tr, w_tr, X_ev.iloc[:1], tau_grid=[0.02, 0.50, 0.995], seed=42)
    assert Q_one.shape == (1, 3)
    assert np.isfinite(Q_one).all() and (Q_one > 0.0).all()
    assert Q_one[0, 0] <= Q_one[0, 1] <= Q_one[0, 2]

    X_ev_unseen = X_ev.iloc[:5].copy()
    X_ev_unseen.loc[:, "carrier_id"] = np.array([0, 1, 999, -1, 2], dtype=np.int32)
    Q_unseen = family_mod.fit_predict_quantiles(X_tr, y_tr, w_tr, X_ev_unseen, tau_grid=taus, seed=42)
    assert Q_unseen.shape == (5, len(taus))
    assert np.isfinite(Q_unseen).all() and (Q_unseen > 0.0).all()

    # return_aux=True + fit/predict_quantiles adapter
    aux = family_mod.fit_predict_quantiles(X_tr, y_tr, w_tr, X_ev.iloc[:4], tau_grid=taus, seed=42, return_aux=True)
    assert set(["Q", "mu_hat", "sigma_hat", "tau_grid"]).issubset(aux.keys())
    assert aux["mu_hat"].shape == (4,) and np.isfinite(aux["mu_hat"]).all() and (aux["mu_hat"] > 0.0).all()
    assert aux["sigma_hat"].shape == (4,) and np.isfinite(aux["sigma_hat"]).all() and (aux["sigma_hat"] > 0.0).all()

    fitted = family_mod.fit(X_tr, y_tr, sample_weight=w_tr, seed=42)
    Q_fit = family_mod.predict_quantiles(fitted, X_ev.iloc[:3], tau_grid=[0.10, 0.50, 0.90])
    assert Q_fit.shape == (3, 3) and np.isfinite(Q_fit).all()


@pytest.mark.parametrize("family_mod", [hgbr, linear_quantile, torch_nn])
def test_base_models_right_skew_and_weight_sensitivity(family_mod: object) -> None:
    rng = np.random.default_rng(123)
    n_tr, n_ev = 180, 40
    X_tr = pd.DataFrame({"f1": rng.normal(size=n_tr), "f2": rng.uniform(size=n_tr), "f3": rng.normal(size=n_tr)})
    X_ev = pd.DataFrame({"f1": rng.normal(size=n_ev), "f2": rng.uniform(size=n_ev), "f3": rng.normal(size=n_ev)})
    y_tr = np.clip(80.0 + rng.exponential(65.0, size=n_tr), 10.0, 900.0)
    w_unif = np.ones(n_tr, dtype=np.float64)

    Q_skew = family_mod.fit_predict_quantiles(X_tr, y_tr, w_unif, X_ev, tau_grid=[0.10, 0.50, 0.97], seed=42)
    upper_spread = float(np.mean(Q_skew[:, 2] - Q_skew[:, 1]))
    lower_spread = float(np.mean(Q_skew[:, 1] - Q_skew[:, 0]))
    assert upper_spread > lower_spread

    # Sample weight sensitivity: upweight high targets strongly
    w_hi = np.where(y_tr > np.median(y_tr), 15.0, 0.2)
    Q_unif = family_mod.fit_predict_quantiles(X_tr, y_tr, w_unif, X_ev, tau_grid=[0.50, 0.90], seed=42)
    Q_shift = family_mod.fit_predict_quantiles(X_tr, y_tr, w_hi, X_ev, tau_grid=[0.50, 0.90], seed=42)
    assert float(np.mean(Q_shift[:, 0])) > float(np.mean(Q_unif[:, 0])) + 5.0


def test_torch_nn_cuda_ipc_and_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    X_tr, y_tr, w_tr, X_ev, _ = _make_model_xy(n_train=260, n_eval=15, seed=99, include_cat_ids=True)
    taus = [0.10, 0.50, 0.90, 0.97]

    # GPU_PYTHON CUDA IPC path (n_train >= 200)
    res_gpu = torch_nn.fit_predict_distributional(
        X_tr, y_tr, w_tr, X_ev, tau_grid=taus, seed=42, epochs=6, batch_size=64, use_gpu=True
    )
    assert res_gpu["Q"].shape == (15, 4)
    assert np.isfinite(res_gpu["Q"]).all() and (res_gpu["Q"] > 0.0).all()
    assert (np.diff(res_gpu["Q"], axis=1) >= -1e-9).all()

    # CPU fallback via F4_SKIP_GPU=1
    monkeypatch.setenv("F4_SKIP_GPU", "1")
    Q_cpu = torch_nn.fit_predict_quantiles(X_tr, y_tr, w_tr, X_ev, tau_grid=taus, seed=42, epochs=6)
    assert Q_cpu.shape == (15, 4)
    assert np.isfinite(Q_cpu).all() and (Q_cpu > 0.0).all()


def test_ensemble_pava_blending_moments_and_conformal_drift() -> None:
    # 1. Exact PAVA monotonicity
    Q_cross = np.array([[100.0, 90.0, 120.0, 110.0], [50.0, 80.0, 90.0, 95.0]])
    Q_mono = ensemble.enforce_monotone_quantiles(Q_cross)
    assert (np.diff(Q_mono, axis=1) >= 0.0).all()
    assert np.allclose(Q_mono[0], [95.0, 95.0, 115.0, 115.0])

    # 2. Blend weights + 1-arg blend_quantiles
    rng = np.random.default_rng(55)
    n = 300
    taus = np.asarray(config.TAU_GRID, dtype=np.float64)
    z = norm.ppf(taus)[None, :]
    y = 160.0 + 40.0 * rng.normal(size=n)
    y = np.clip(y, 10.0, 1000.0)
    Q_good = np.clip(160.0 + 40.0 * z + rng.normal(0.0, 1.0, size=(n, len(taus))), 1.0, 2000.0)
    Q_bad = np.clip(220.0 + 70.0 * z + rng.normal(0.0, 5.0, size=(n, len(taus))), 1.0, 2000.0)

    Q_unif = ensemble.blend_quantiles([Q_good, Q_bad])
    assert Q_unif.shape == (n, len(taus))
    assert (np.diff(Q_unif, axis=1) >= -1e-9).all()

    w_mat = ensemble.fit_quantile_blend_weights([Q_good, Q_bad], y, tau_grid=taus, seed=42)
    assert w_mat.shape == (2, len(taus))
    assert (w_mat >= -1e-9).all()
    np.testing.assert_allclose(w_mat.sum(axis=0), np.ones(len(taus)), atol=1e-6)
    assert float(np.mean(w_mat[0])) > float(np.mean(w_mat[1]))

    # 3. quantiles_to_moments
    mu_hat, sig_hat = ensemble.quantiles_to_moments(Q_good, taus)
    assert abs(float(np.mean(mu_hat)) - 160.0) < 10.0
    assert abs(float(np.mean(sig_hat)) - 40.0) < 15.0

    # 4. Causal Conformal + Volume-Surge Drift Calibration
    Q_under = Q_good - 25.0
    carriers = np.array(["LSP_0001"] * (n // 2) + ["LSP_0006"] * (n - n // 2), dtype=object)
    vol_ref = np.full(n, 100.0, dtype=np.float64)
    cal = ensemble.fit_conformal_drift_calibrator(Q_under, y, carriers, tau_grid=taus, vol_ref=vol_ref)
    vol_ev = np.where(carriers == "LSP_0001", 320.0, 100.0)
    res_cal = ensemble.apply_conformal_drift_calibration(Q_under, cal, carriers_eval=carriers, vol_eval=vol_ev)
    Q_c = res_cal["Q"]
    assert (np.diff(Q_c, axis=1) >= -1e-9).all()
    # Surging LSP_0001 gets extra upper-tail spread relative to Q_under
    idx_97 = int(np.argmin(np.abs(taus - 0.97)))
    assert float(np.mean(Q_c[carriers == "LSP_0001", idx_97] - Q_under[carriers == "LSP_0001", idx_97])) > 10.0

    # 5. Direct ensemble.fit_predict_quantiles adapter
    X_tr, y_tr, w_tr, X_ev, _ = _make_model_xy(n_train=100, n_eval=5, seed=11)
    Q_ens = ensemble.fit_predict_quantiles(X_tr, y_tr, w_tr, X_ev, tau_grid=[0.10, 0.50, 0.90], seed=42)
    assert Q_ens.shape == (5, 3) and np.isfinite(Q_ens).all()


def test_train_pipeline_cli_help_and_smoke(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "src.train_pipeline", "--help"],
        cwd=str(config.ROOT_DIR),
        env=config.get_w_subprocess_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--splits" in proc.stdout and "--models" in proc.stdout

    core, stages, _ = _make_synthetic_data(n_train=720, seed=321)
    sys.path.insert(0, str(config.ROOT_DIR / "tests_e2e"))
    import e2e_fixtures as fx

    proc_dir = tmp_path / "data" / "processed"
    cat_maps = fx.write_synthetic_category_maps(core, proc_dir)
    core_int = fx.encode_df_with_category_maps(core, cat_maps, proc_dir)
    pq.write_table(pa.Table.from_pandas(core_int, preserve_index=False), proc_dir / "train_core.parquet")
    pq.write_table(pa.Table.from_pandas(stages, preserve_index=False), proc_dir / "train_stages.parquet")

    cfg_ns = fx.clone_config_with_paths(config, tmp_path)
    ledger_p = tmp_path / "experiments" / "ledger.csv"
    art_dir = tmp_path / "experiments" / "artifacts"

    out = run_train_pipeline(
        splits=["roll_aug25", "hold_sep12"],
        models=["hgbr", "torch_nn", "linear_quantile"],
        hgbr_max_iter=15,
        nn_epochs=4,
        nn_batch_size=64,
        skip_gpu=True,
        log=True,
        cfg=cfg_ns,
        ledger_path=ledger_p,
        artifacts_dir=art_dir,
    )

    ledger = pd.read_csv(ledger_p)
    assert ledger["exp_id"].iloc[-1] == "m3_iter5_ensemble_cal_oof"
    assert ledger["split_name"].iloc[-1] == "pooled_oof"
    assert (art_dir / "m3_oof_quantiles.npz").exists()
    assert (art_dir / "m3_oof_hgbr.npz").exists()
    assert (art_dir / "m3_oof_torch_nn.npz").exists()
    assert (art_dir / "m3_oof_linear_quantile.npz").exists()
    assert (art_dir / "m3_oof_meta.parquet").exists()
    assert (art_dir / "m3_oof_predictions.csv").exists()
    assert (art_dir / "m3_metrics_summary.json").exists()

    oof_df = pd.read_csv(out["oof_pred_path"])
    assert list(oof_df.columns) == ["pkg_no", "lgs_company_nm", "y_total_hours", "pred_hours"]
    scored = metrics.evaluate_predictions(
        oof_df[["pkg_no", "lgs_company_nm", "y_total_hours"]],
        oof_df[["pkg_no", "pred_hours"]],
        log=False,
    )
    assert abs(float(scored["A"]) - float(ledger["A"].iloc[-1])) < 1e-4

    with open(art_dir / "m3_metrics_summary.json", encoding="utf-8") as fh:
        summ = json.load(fh)
    assert "ensemble_cal" in summ and "crps_trapz" in summ["ensemble_cal"]["probabilistic"]


def test_src_passes_e2e_ast_antileakage_scanner() -> None:
    sys.path.insert(0, str(config.ROOT_DIR / "tests_e2e"))
    import e2e_fixtures as fx

    ok, errs = fx.scan_src_antileakage(config.ROOT_DIR / "src")
    assert ok, f"AST anti-leakage violations: {errs}"
