"""Regression tests for truthful reporting and score-consistent uncertainty."""
import importlib.util
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from scripts.run_v5_ablation_and_ci import _bootstrap_ci_for_df
from src.bounds_analysis import compute_empirical_lower_bound, audit_convergence


def test_bootstrap_sums_all_carrier_penalties_not_average():
    df = pd.DataFrame({"lgs_company_nm": ["a", "a", "b", "b"],
                       "y_total_hours": [100.] * 4, "pred_hours": [10.] * 4,
                       "pay_time": ["2026-09-01"] * 4})
    got = _bootstrap_ci_for_df(df, n_boot=20, seed=4)
    for kind in ("package_stratified_ci95", "day_block_ci95"):
        assert got[kind]["A"]["mean"] == pytest.approx(1960.)
        assert got[kind]["pen_ontime"]["mean"] == pytest.approx(900.)
        assert got[kind]["pen_severe"]["mean"] == pytest.approx(970.)


def test_package_bootstrap_joint_residuals_preserve_loss_dependence():
    df = pd.DataFrame({"lgs_company_nm": ["a", "a"],
                       "y_total_hours": [100., 100.], "pred_hours": [70., 110.],
                       "pay_time": ["2026-09-01", "2026-09-02"]})
    got = _bootstrap_ci_for_df(df, n_boot=200, seed=7, return_draws=True)
    # Two empirical draws: both -30 => 965, mixed => 445, both +10 => 10.
    assert set(np.round(got["draws"]["package_A"], 8)) <= {965., 445., 10.}
    assert got["method"]["package"] == "joint_carrier_stratified_empirical_resampling"


def test_bootstrap_singleton_carriers_and_invalid_input():
    df = pd.DataFrame({"lgs_company_nm": ["a", "b"],
                       "y_total_hours": [100., 100.], "pred_hours": [10., 10.],
                       "pay_time": ["2026-09-01", "2026-09-01"]})
    got = _bootstrap_ci_for_df(df, n_boot=2)
    assert got["package_stratified_ci95"]["A"]["mean"] == 1960.
    with pytest.raises(ValueError):
        _bootstrap_ci_for_df(df.iloc[:0], n_boot=2)
    with pytest.raises(ValueError):
        _bootstrap_ci_for_df(df, n_boot=0)


def test_model_reference_never_claims_global_lower_bound():
    got = compute_empirical_lower_bound(np.array([10., 20.]), np.array([30., 40.]))
    assert got["is_global_lower_bound"] is False
    assert got["reference_scope"] == "fixed_model_quantile_policy"
    assert got["mean_excess_reference"] == 20.
    assert got["a_lower_bound"] == 20.  # compatibility alias, not proof


def test_weak_baseline_does_not_certify_convergence():
    df = pd.DataFrame({"ME": [2340., 167., 88.], "pen_ontime": [0.,0.,0.],
                       "pen_severe": [0.,0.,0.], "A": [2340.,167.,88.], "B": [2340.,167.,88.]})
    got = audit_convergence(df)
    assert got["converged"] is False
    assert got["optimality_proven"] is False


def _status_module():
    p = Path(__file__).resolve().parents[1] / "report" / "artifact_status.py"
    assert p.exists(), "artifact report status gate not implemented"
    spec = importlib.util.spec_from_file_location("artifact_status_test", p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_report_missing_manifest_is_stale_without_current_metrics(tmp_path):
    module = _status_module()
    got = module.load_report_evidence(tmp_path)
    assert got["status"] == "STALE"
    assert got["bounds"] is None
    assert got["test_diagnostics"] is None


def test_manifest_checks_source_and_artifact_hashes(tmp_path):
    module = _status_module()
    (tmp_path / "code.py").write_text("x = 1")
    (tmp_path / "result.json").write_text("{}")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = {"schema_version":1,"status":"complete","fingerprint":"abc",
                "source_hashes":{"code.py":sha(tmp_path / "code.py")},
                "input_hashes":{},"output_hashes":{"result.json":sha(tmp_path / "result.json")}}
    p = tmp_path / "manifest.json"; p.write_text(json.dumps(manifest))
    assert module.validate_run_manifest(tmp_path, p)["status"] == "CURRENT"
    (tmp_path / "code.py").write_text("x = 2")
    assert module.validate_run_manifest(tmp_path, p)["status"] == "STALE"


def test_prior_calibration_filters_every_aligned_array_at_cutoff():
    import scripts.run_v5_ablation_and_ci as script
    assert hasattr(script, "_available_calibration_history")
    meta = pd.DataFrame({"pkg_no": ["known", "late"],
                         "pay_time": pd.to_datetime(["2026-08-31", "2026-08-31"]),
                         "sign_time": pd.to_datetime(["2026-09-02", "2026-09-03"]),
                         "y_total_hours": [48.,72.]})
    kept, arrays = script._available_calibration_history(
        meta, "2026-09-03", Q=np.array([[1.,2.],[9.,9.]]),
        extra=pd.DataFrame({"value":[4,8]}), weight=np.array([.5,2.]), absent=None)
    assert kept.pkg_no.tolist() == ["known"]
    assert arrays["Q"].tolist() == [[1.,2.]]
    assert arrays["extra"].value.tolist() == [4]
    assert arrays["weight"].tolist() == [.5]
    assert arrays["absent"] is None


def test_oof_metadata_join_uses_package_identity_not_row_order():
    import scripts.run_v5_ablation_and_ci as script
    assert hasattr(script, "_join_oof_metadata")
    pred = pd.DataFrame({"pkg_no":["b","a"],"pred_hours":[2.,1.]})
    meta = pd.DataFrame({"pkg_no":["a","b"],"pay_time":["day1","day2"],"split_name":["f1","f2"]})
    out = script._join_oof_metadata(pred, meta)
    assert out.pay_time.tolist() == ["day2","day1"]
    with pytest.raises(ValueError):
        script._join_oof_metadata(pred, meta.iloc[:1])


def test_stale_report_sections_do_not_relabel_historical_scores_current():
    from report import generate_report as script
    assert hasattr(script, "build_report_sections")
    data = {"status":"STALE","oof":{"status":"STALE","reasons":["missing manifest"]},
            "test":{"status":"STALE","reasons":[]},"bounds":None,"probability":None,
            "test_diagnostics":None,"ablation":None}
    pages = script.build_report_sections(data)
    text = str(pages)
    assert "STALE" in text
    assert "待重训" in text
    assert "88.87" not in text
    assert len(pages) <= 10


def test_current_report_includes_actual_ablation_and_ci_not_just_claim():
    from report import generate_report as script
    data = {"status":"CURRENT","oof":{"status":"CURRENT","reasons":[]},
        "test":{"status":"CURRENT","reasons":[]},
        "bounds":{"splits":{},"pooled_oof_achieved":{"A":70.,"B":65.,"ME":65.,"pen_ontime":0.,"pen_severe":5.}},
        "probability":{}, "test_diagnostics":{"n_rows":2,"global":{"mean":200.,"min":190.,"max":210.}},
        "ablation":{"ablations":[{"name":"A6_full_v5_grandmaster","splits":{"hold_sep12":{"A":71.2345},"pooled_oof":{"A":70.}}}],
                    "bootstrap_95ci":{"hold_sep12":{"day_block_ci95":{"A":{"ci95_lo":65.4321,"ci95_hi":78.1234}},
                        "package_stratified_ci95":{"A":{"ci95_lo":69.,"ci95_hi":73.}},"n_days":9,"n_boot":200}}}}
    pages = script.build_report_sections(data)
    text = str(pages)
    assert "71.2345" in text
    assert "65.4321" in text
    assert len(pages) <= 10


def test_submission_report_gate_rejects_stale_status(tmp_path):
    from tests_e2e import e2e_fixtures as fx
    body = "严格版 标准版 ME pen_ontime pen_severe 90% 基线 迭代 校准 分位数 sign_time 防泄漏 " * 20
    fx.build_mock_pdf(tmp_path/"F4_solution_report.pdf", 3, ["作品说明单"+body,"作品说明单"+body,body])
    (tmp_path/"report.tex").write_text("editable source")
    (tmp_path/"report_status.json").write_text(json.dumps({"artifact_state":"STALE","submission_ready":False}))
    ok, errors, _ = fx.validate_report_deliverable(tmp_path, require_current=True)
    assert not ok
    assert any("STALE" in x for x in errors)


def test_ablation_cli_rejects_nonpositive_bootstrap_count_without_traceback():
    import subprocess, sys
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, str(root/"scripts/run_v5_ablation_and_ci.py"), "--n-bootstrap", "0"],
                            cwd=root, capture_output=True, text=True)
    assert result.returncode == 2
    assert "--n-bootstrap must be positive" in result.stderr
    assert "Traceback" not in result.stderr


def test_report_readiness_requires_valid_team_size_and_roles():
    from report import generate_report as script
    assert hasattr(script, "team_information_complete")
    assert not script.team_information_complete({"team_name":"真实队伍","member_count":5,"member_roles":["开发"]*5})
    assert not script.team_information_complete({"team_name":"待用户填写","member_count":1,"member_roles":["开发"]})
    assert not script.team_information_complete({"team_name":"真实队伍","member_count":2,"member_roles":["开发"]})
    assert script.team_information_complete({"team_name":"真实队伍","member_count":1,"member_roles":["建模、验证与交付"]})


def test_manifest_honors_recorded_separate_source_root(tmp_path):
    module = _status_module()
    source = tmp_path/"source"; source.mkdir()
    data = tmp_path/"data"; data.mkdir()
    (source/"code.py").write_text("x=1")
    (data/"out.json").write_text("{}")
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    m = {"schema_version":1,"status":"complete","fingerprint":"separate",
         "source_root":str(source),"source_hashes":{"code.py":sha(source/"code.py")},
         "input_hashes":{},"output_hashes":{"out.json":sha(data/"out.json")}}
    path=data/"run.json";path.write_text(json.dumps(m))
    assert module.validate_run_manifest(data,path)["status"] == "CURRENT"
