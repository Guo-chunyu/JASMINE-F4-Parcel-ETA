"""Regression coverage for versioned, atomic V5 orchestration (no full training)."""
from __future__ import annotations

import importlib
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import zipfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from scripts import run_pipeline as pipeline
from src import config, metrics
from tests.test_m2 import _make_synthetic_data


def _io():
    assert importlib.util.find_spec("src.artifact_io") is not None, "Atomic versioned artifact I/O is missing"
    return importlib.import_module("src.artifact_io")


def test_fingerprint_changes_for_every_reproducibility_input(tmp_path):
    io = _io()
    payload = {"source": "a", "data": "b", "seed": 42, "t_cut": "2026-09-21", "models": ["a", "b"], "taus": [.5, .9], "params": {"depth": 6}}
    first = io.fingerprint(payload)
    for key, replacement in [("source", "c"), ("data", "c"), ("seed", 43), ("t_cut", "2026-09-22"), ("models", ["b", "a"]), ("taus", [.5, .95]), ("params", {"depth": 7})]:
        assert io.fingerprint({**payload, key: replacement}) != first
    assert io.fingerprint(dict(reversed(list(payload.items())))) == first


def test_atomic_npy_failure_preserves_previous_artifact(tmp_path, monkeypatch):
    io = _io()
    path = tmp_path / "prediction.npy"
    np.save(path, np.array([13.0]))
    before = path.read_bytes()
    def fail_after_partial_write(fh, value, **kwargs):
        fh.write(b"partial")
        raise OSError("simulated disk failure")
    monkeypatch.setattr(np, "save", fail_after_partial_write)
    with pytest.raises(OSError, match="simulated disk"):
        io.atomic_save_npy(path, np.array([14.0]))
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


@pytest.mark.parametrize("bad", [np.ones((1, 2)), np.array([[1., np.nan], [1., 2.]])])
def test_prediction_validation_rejects_corruption_and_wrong_shape(bad):
    io = _io()
    with pytest.raises(ValueError):
        io.validate_prediction(bad, n_rows=2, n_taus=2)


def test_row_identity_validation_rejects_same_rows_in_wrong_order():
    io = _io()
    with pytest.raises(ValueError, match="identity|order"):
        io.validate_row_ids(["P1", "P2"], ["P2", "P1"])


def test_run_cannot_publish_complete_after_source_changes_mid_training(tmp_path):
    io = _io()
    source = tmp_path / "source.py"
    output = tmp_path / "pred.npy"
    source.write_text("first version", encoding="utf-8")
    np.save(output, np.array([5.]))
    identity = {"fingerprint": "f", "source_root": str(tmp_path),
                "source_hashes": {"source.py": io.sha256_file(source)}, "input_hashes": {}}
    manifest = tmp_path / "run.json"
    started = io.begin_run(manifest, identity, tmp_path / "cache")
    source.write_text("changed during run", encoding="utf-8")
    with pytest.raises(ValueError, match="source|changed|drift"):
        io.complete_run(manifest, started, [output], tmp_path)
    assert json.loads(manifest.read_text())["status"] == "running"


def test_stack_metadata_rejects_order_and_grid_mismatch(tmp_path):
    io = _io()
    path = tmp_path / "stack.npz"
    np.savez(path, model_names=np.array(["a", "b"]), taus=np.array([.5, .9]), W_global=np.full((2, 2), .5))
    with pytest.raises(ValueError, match="model"):
        io.load_stack_weights(path, ["b", "a"], np.array([.5, .9]))
    with pytest.raises(ValueError, match="tau|quantile"):
        io.load_stack_weights(path, ["a", "b"], np.array([.5, .95]))


@pytest.fixture
def small_pipeline(tmp_path, monkeypatch):
    """Use real feature engineering/scoring/stack/calibration, fake only costly model fits."""
    root = tmp_path / "project"
    data = root / "data"
    art = root / "experiments" / "artifacts"
    data.mkdir(parents=True)
    art.mkdir(parents=True)
    cfg = SimpleNamespace(**{k: getattr(config, k) for k in dir(config) if k.isupper()})
    cfg.ROOT_DIR = root
    cfg.ARTIFACTS_DIR = art
    cfg.LEDGER_PATH = root / "experiments" / "ledger.csv"
    cfg.SUBMISSION_PATH = root / "outputs" / "submission.csv"
    cfg.TRAIN_CORE_PARQUET = data / "train_core.parquet"
    cfg.TRAIN_STAGES_PARQUET = data / "train_stages.parquet"
    cfg.TEST_PARQUET = data / "test.parquet"
    cfg.CATEGORY_MAPS_PATH = data / "category_maps.json"
    cfg.SHPP_POST_NO_MAP_PATH = data / "shpp_post_no_map.parquet"
    cfg.ZIP_PATH = root / "F4.zip"
    cfg.ensure_project_dirs = lambda: None
    core, stages, test = _make_synthetic_data(n_train=640, n_test=16, seed=77)
    for frame, target in [(core, cfg.TRAIN_CORE_PARQUET), (stages, cfg.TRAIN_STAGES_PARQUET), (test, cfg.TEST_PARQUET)]:
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), target)
    # Use the actual bundled competition scorer, never a mock of its formula.
    archive_candidates = [Path(config.ZIP_PATH), *(p / "F4.zip" for p in Path(__file__).resolve().parents)]
    original_zip = next((p for p in archive_candidates if p.is_file()), None)
    if original_zip is None:
        pytest.fail("The original F4.zip is required for the independent official scorer")
    with zipfile.ZipFile(original_zip) as zf:
        scorer = zf.read(next(n for n in zf.namelist() if n.endswith("tools/score.py")))
    score_path = root / "score.py"
    score_path.write_bytes(scorer)
    cfg.SCORE_SCRIPT_PATH = score_path
    monkeypatch.setattr(config, "SCORE_SCRIPT_PATH", score_path)
    with zipfile.ZipFile(cfg.ZIP_PATH, "w") as zf:
        zf.writestr("data/test_202609.csv", test.to_csv(index=False))
    fit_calls = []
    def fast_fit(name, X_tr, y_tr, w_tr, X_ev, taus, *, seed, skip_gpu=False, importance_out=None):
        fit_calls.append((name, len(X_tr), len(X_ev), seed))
        # Valid predictive distribution. Keep all 14 taus, all six families.
        offset = float(pipeline.V5_MODELS.index(name)) * .25
        base = 75.0 + .4 * X_ev["issue_lag_hours"].to_numpy(dtype=float)
        return (base[:, None] + 100.0 * np.asarray(taus)[None, :] + offset).astype(np.float32)
    monkeypatch.setattr(pipeline, "_fit_predict_one_family", fast_fit)
    # The worker's real read/validate/atomic-write path runs inline instead of spawning.
    monkeypatch.setattr(pipeline, "_launch_worker", pipeline._run_model_worker)
    return cfg, core, test, fit_calls


def test_real_v5_orchestration_cold_warm_cache_and_provenance(small_pipeline):
    cfg, core, test, calls = small_pipeline
    # A previous V5 experiment must survive a new run.
    old = {k: 0 for k in metrics.LEDGER_COLUMNS}
    old.update(exp_id="v5_previous_run", split_name="pooled_oof", timestamp_utc="2026-01-01T00:00:00Z", notes="retain me")
    pd.DataFrame([old]).to_csv(cfg.LEDGER_PATH, index=False)
    pipeline.run_v5_oof(cfg=cfg, seed=42, skip_gpu=True, log=True)
    assert "v5_previous_run" in pd.read_csv(cfg.LEDGER_PATH)["exp_id"].tolist()
    manifest_path = cfg.ARTIFACTS_DIR / "oof_run_manifest.json"
    assert manifest_path.exists(), "Successful OOF run must publish provenance"
    first = json.loads(manifest_path.read_text())
    assert first["status"] == "complete" and first["models"] == list(pipeline.V5_MODELS)
    assert len(calls) == 21  # 3 outer folds x 6 families + 3 inner families.
    pipeline.run_v5_test_predict(cfg=cfg, seed=42, skip_gpu=True)
    before = cfg.SUBMISSION_PATH.read_bytes()
    cold_count = len(calls)
    assert cold_count == 27
    submission = pd.read_csv(cfg.SUBMISSION_PATH)
    metrics.validate_submission_df(submission, test["pkg_no"])
    assert submission["pkg_no"].tolist() == test["pkg_no"].tolist()
    test_manifest = json.loads((cfg.ARTIFACTS_DIR / "test_run_manifest.json").read_text())
    assert test_manifest["oof_fingerprint"] == first["fingerprint"]
    assert test_manifest["output_hashes"] and test_manifest["source_hashes"]
    pipeline.run_v5_oof(cfg=cfg, seed=42, skip_gpu=True, log=False)
    pipeline.run_v5_test_predict(cfg=cfg, seed=42, skip_gpu=True)
    assert len(calls) == cold_count, "Warm cache should not retrain any family"
    assert cfg.SUBMISSION_PATH.read_bytes() == before
    # Corruption of a valid fingerprint's cached family must rebuild, not crash/reuse.
    cache_dir = Path(first["cache_dir"])
    (cache_dir / "oof_hold_sep12_lgbm.npy").write_bytes(b"truncated")
    pipeline.run_v5_oof(cfg=cfg, seed=42, skip_gpu=True, log=False)
    assert len(calls) == cold_count + 6
    assert np.isfinite(np.load(cache_dir / "oof_hold_sep12_lgbm.npy")).all()
    # A new seed is a new identity, even with use_cache=True.
    pipeline.run_v5_oof(cfg=cfg, seed=43, skip_gpu=True, log=False)
    changed = json.loads(manifest_path.read_text())
    assert changed["fingerprint"] != first["fingerprint"]
    assert len(calls) == cold_count + 6 + 21


def test_test_stage_rejects_unproven_legacy_oof_before_training(small_pipeline):
    cfg, _, _, calls = small_pipeline
    with pytest.raises(ValueError, match="manifest|provenance|OOF"):
        pipeline.run_v5_test_predict(cfg=cfg, skip_gpu=True)
    assert not calls


def test_runtime_identity_covers_actual_worker_dependencies(small_pipeline):
    cfg, _, _, _ = small_pipeline
    cfg.GPU_PYTHON = Path(sys.executable)
    identity = pipeline._run_identity(cfg, list(pipeline.V5_MODELS), np.asarray(config.TAU_GRID),
                                      seed=42, skip_gpu=False, t_cut="2026-09-21", stage="oof")
    assert identity["runtime"].get("gpu_runtime", {}).get("dependencies", {}).get("torch"), "GPU worker dependency versions are not bound"


def test_test_manifest_records_effective_calibration_parameters(small_pipeline):
    cfg, _, _, _ = small_pipeline
    identity = pipeline._run_identity(cfg, list(pipeline.V5_MODELS), np.asarray(config.TAU_GRID),
                                      seed=42, skip_gpu=True, t_cut="2026-09-21", stage="test")
    assert identity["cal_cfg"]["recent_fold_weight"] == .85
    assert identity["cal_cfg"]["ipcw_align_alpha"] == 1.0
    assert identity["cal_cfg"]["ipcw_align_cap"] == 6.0


def _scanner():
    e2e_dir = str(Path(__file__).resolve().parents[1] / "tests_e2e")
    if e2e_dir not in sys.path:
        sys.path.insert(0, e2e_dir)
    return importlib.import_module("e2e_fixtures").scan_src_antileakage


def test_scanner_allows_only_availability_helper_not_arbitrary_sign_reads(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    helper = src / "temporal_validation.py"
    helper.write_text('def get_label_available_time(meta_df):\n    return meta_df["sign_time"]\n', encoding="utf-8")
    ok, problems = _scanner()(src)
    assert ok, problems
    helper.write_text(helper.read_text() + '\ndef steal(df):\n    return df["sign_time"]\n', encoding="utf-8")
    assert not _scanner()(src)[0]


def test_scanner_rejects_stage_poison_in_current_pipeline_scripts(tmp_path):
    src = tmp_path / "src"
    scripts = tmp_path / "scripts"
    src.mkdir()
    scripts.mkdir()
    (src / "__init__.py").write_text("", encoding="utf-8")
    for name in ("run_pipeline.py", "run_v5_ablation_and_ci.py"):
        p = scripts / name
        p.write_text('def leak(df):\n    return df["pack_time"]\n', encoding="utf-8")
        ok, problems = _scanner()(src)
        assert not ok and any(name in entry for entry in problems), problems
        p.unlink()


def test_outer_meta_fits_only_observe_labels_available_at_each_cutoff(small_pipeline, monkeypatch):
    cfg, core, _, _ = small_pipeline
    observed = []
    real_calibrate = pipeline.calibrate.calibrate_and_optimize
    def traced_calibrate(oof, meta, y, target, target_meta, **kwargs):
        observed.append((meta.copy(), np.array(y, copy=True), target_meta.copy()))
        return real_calibrate(oof, meta, y, target, target_meta, **kwargs)
    monkeypatch.setattr(pipeline.calibrate, "calibrate_and_optimize", traced_calibrate)
    stack_labels = []
    real_stack = pipeline.ensemble.fit_carrier_quantile_stack_weights
    def traced_stack(q, y, carriers, **kwargs):
        stack_labels.append(np.array(y, copy=True))
        return real_stack(q, y, carriers, **kwargs)
    monkeypatch.setattr(pipeline.ensemble, "fit_carrier_quantile_stack_weights", traced_stack)
    audit = pipeline.run_v5_oof(cfg=cfg, seed=42, skip_gpu=True, log=False)
    assert audit["convergence_audit"]["converged"] is False, "An unlogged run cannot certify convergence"
    assert audit.get("optimality_proven") is False
    assert len(observed) == 3
    cuts = [pd.Timestamp("2026-08-25"), pd.Timestamp("2026-09-03"), pd.Timestamp("2026-09-12")]
    for (meta, y, target), cutoff in zip(observed, cuts):
        signs = pd.to_datetime(meta["pay_time"]) + pd.to_timedelta(y, unit="h")
        assert (signs < cutoff).all()
        assert (pd.to_datetime(meta["issue_time"]) < cutoff).all()
        assert (pd.to_datetime(target["pay_time"]) >= cutoff).all()
    label_to_sign = dict(zip(core["y_total_hours"], core["sign_time"]))
    for labels, cutoff in zip(stack_labels[:2], cuts[1:]):
        assert all(label_to_sign[float(y)] < cutoff for y in labels)
    # Final competition stack is permitted to retain complete supplied labels.
    assert len(stack_labels[-1]) > len(stack_labels[0])

