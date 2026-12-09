"""Regression tests for label availability, arrival-cohort IPCW, and stable sampling."""
from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from src import censoring, cv_split, features
from src.models import ensemble


def _temporal():
    assert importlib.util.find_spec("src.temporal_validation") is not None, "missing shared label availability guard"
    return importlib.import_module("src.temporal_validation")


def test_label_mask_excludes_equal_future_and_not_yet_issued_rows():
    meta = pd.DataFrame({
        "pay_time": pd.to_datetime(["2026-09-01"] * 4),
        "issue_time": pd.to_datetime(["2026-09-01", "2026-09-01", "2026-09-01", "2026-09-03"]),
        "y_total_hours": [24., 48., 72., 24.],
    }, index=[5, 8, 1, 2])
    np.testing.assert_array_equal(_temporal().label_available_mask(meta, "2026-09-03"), [True, False, False, False])


def test_explicit_sign_time_is_authoritative_and_empty_is_supported():
    meta = pd.DataFrame({"sign_time": pd.to_datetime(["2026-09-02", "2026-09-04"])})
    np.testing.assert_array_equal(_temporal().label_available_mask(meta, "2026-09-03"), [True, False])
    assert _temporal().label_available_mask(meta.iloc[:0], "2026-09-03").dtype == bool


@pytest.mark.parametrize("meta", [pd.DataFrame({"pay_time": ["2026-09-01"]}),
    pd.DataFrame({"pay_time": ["2026-09-01"], "y_total_hours": [float("nan")]}),
    pd.DataFrame({"pay_time": ["2026-09-01"], "y_total_hours": [-1.]}),
    pd.DataFrame({"sign_time": [None]})])
def test_invalid_label_availability_fails_closed(meta):
    with pytest.raises(ValueError):
        _temporal().label_available_mask(meta, "2026-09-03")


def _weight_fixture():
    cut = pd.Timestamp("2026-09-10")
    train = pd.DataFrame({"pay_time": [cut - pd.Timedelta(hours=100)] * 2,
                          "sign_time": [cut - pd.Timedelta(hours=80), cut - pd.Timedelta(hours=20)]})
    arrivals = cut - pd.to_timedelta(np.arange(10., 101., 10.), unit="h")
    return cut, train, arrivals


def test_ipcw_uses_all_arrivals_including_unsigned_and_strict_horizon():
    cut, train, arrivals = _weight_fixture()
    # For durations 20 and 80 hours, strict C > y counts are 8 and 2.
    w = censoring.compute_ipcw_weights(train, cut, y_hours=np.array([20., 80.]),
        arrival_pay_times=arrivals, recency_boost=0., min_surv=.001, max_weight=100.)
    np.testing.assert_allclose(w, [5./11., 17./11.], rtol=1e-12)


def test_ipcw_ignores_arrivals_at_or_after_cutoff_without_reading_labels():
    cut, train, arrivals = _weight_fixture()
    a = censoring.compute_ipcw_weights(train, cut, y_hours=np.array([20., 80.]),
        arrival_pay_times=arrivals, recency_boost=0.)
    b = censoring.compute_ipcw_weights(train, cut, y_hours=np.array([20., 80.]),
        arrival_pay_times=pd.DatetimeIndex(list(arrivals) + [cut, cut + pd.Timedelta(days=3)]), recency_boost=0.)
    np.testing.assert_array_equal(a, b)


def test_missing_arrival_cohort_is_explicitly_approximate():
    cut, train, _ = _weight_fixture()
    with pytest.warns(RuntimeWarning, match="arrival_pay_times"):
        w = censoring.compute_ipcw_weights(train, cut, y_hours=np.array([20., 80.]), recency_boost=0.)
    assert np.isfinite(w).all()


def test_feature_builder_uses_unsigned_arrivals_for_weights():
    # Full feature construction is exercised, not a forwarding mock.
    helpers = importlib.import_module("tests.test_m2")
    core, stages, _ = helpers._make_synthetic_data(n_train=80, seed=831)
    split = cv_split.SplitSpec("repair", pd.Timestamp("2026-09-05"), pd.Timestamp("2026-09-05"), pd.Timestamp("2026-09-12"))
    trained, _ = features.build_fold_datasets(split, train_core_df=core, train_stages_df=stages)
    selected = cv_split.filter_train_by_cutoff(core, split.t_cut).reset_index(drop=True)
    expected = censoring.compute_ipcw_weights(selected, split.t_cut,
        y_hours=selected.y_total_hours.to_numpy(), arrival_pay_times=core.pay_time)
    np.testing.assert_allclose(trained[2], expected, rtol=1e-12)


def test_unavailable_labels_cannot_change_weights_with_fixed_payment_cohort():
    helpers = importlib.import_module("tests.test_m2")
    core, stages, _ = helpers._make_synthetic_data(n_train=80, seed=834)
    split = cv_split.SplitSpec("repair", pd.Timestamp("2026-09-05"), pd.Timestamp("2026-09-05"), pd.Timestamp("2026-09-12"))
    unavailable = (core.pay_time < split.t_cut) & (core.sign_time >= split.t_cut)
    assert unavailable.any()
    poisoned = core.copy()
    # Only outcomes unavailable at the simulated fit instant are altered.
    poisoned.loc[unavailable, "y_total_hours"] = 2100.
    poisoned.loc[unavailable, "sign_time"] = pd.Timestamp("2026-12-01")
    first, val_first = features.build_fold_datasets(split, train_core_df=core, train_stages_df=stages)
    second, val_second = features.build_fold_datasets(split, train_core_df=poisoned, train_stages_df=stages)
    pd.testing.assert_frame_equal(first[0], second[0])
    np.testing.assert_array_equal(first[1], second[1])
    np.testing.assert_array_equal(first[2], second[2])
    pd.testing.assert_frame_equal(val_first[0], val_second[0])
    np.testing.assert_array_equal(val_first[1], val_second[1])


def test_stack_sampling_is_stable_across_hash_randomization():
    assert hasattr(ensemble, "_stable_carrier_seed"), "Python hash() must not seed carrier sampling"
    code = """
import json
import numpy as np
from src.models.ensemble import _stable_carrier_seed, fit_carrier_quantile_stack_weights
rng = np.random.default_rng(319)
y = rng.normal(100, 20, 120)
q1 = (y + rng.normal(-5, 10, len(y)))[:, None]
q2 = (y + rng.normal(5, 10, len(y)))[:, None]
fitted = fit_carrier_quantile_stack_weights(
    [q1, q2], y, np.full(len(y), 'LSP_0006', dtype=object), tau_grid=[.9],
    max_fit_rows_per_carrier=45, eb_m0=5., seed=42)
print(json.dumps({'seed': _stable_carrier_seed(42, 'LSP_0006'),
                  'weights': fitted['per_carrier']['LSP_0006'].tolist()}))
"""
    outputs = []
    for salt in ["1", "987654"]:
        env = dict(os.environ, PYTHONHASHSEED=salt, PYTHONDONTWRITEBYTECODE="1", F4_AUTO_CONFIGURE_ENV="0")
        outputs.append(subprocess.check_output([sys.executable, "-B", "-c", code], cwd=Path(__file__).resolve().parents[1], env=env, text=True).strip())
    assert outputs[0] == outputs[1]
    assert ensemble._stable_carrier_seed(42, "LSP_0006") != ensemble._stable_carrier_seed(43, "LSP_0006")
