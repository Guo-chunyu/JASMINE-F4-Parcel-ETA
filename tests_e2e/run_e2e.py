"""Unified opaque-box E2E test runner for F4 Package Arrival Prediction.

Usage:
  python w:\\SHEIN\\tests_e2e\\run_e2e.py --tier <1|2|3|4|all> [--mode <full|preflight>] [--workspace w:\\SHEIN] [--json-out <path>] [-v|--verbose]
"""
from __future__ import annotations

import argparse
import atexit
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
from collections import defaultdict
from pathlib import Path


TIER_MODULES: dict[str, str] = {
    "1": "test_tier1_features",
    "2": "test_tier2_boundaries",
    "3": "test_tier3_antileakage",
    "4": "test_tier4_scenarios",
}


def _extract_meta(test: unittest.TestCase) -> tuple[str, str]:
    tier = getattr(test, "TIER", None)
    feature = getattr(test, "FEATURE", None)
    method_name = getattr(test, "_testMethodName", str(test))
    if tier is None:
        m = re.search(r"test_t([1-4])_", method_name)
        tier = m.group(1) if m else "?"
    if feature is None:
        mf = re.search(r"test_t[12]_f(\d+)_", method_name)
        if mf:
            feature = f"F{mf.group(1)}"
        elif str(tier) == "3":
            feature = "T3_AntiLeakage"
        elif str(tier) == "4":
            feature = "T4_Scenarios"
        else:
            feature = "General"
    return str(tier), str(feature)


class E2ETestResult(unittest.TestResult):
    def __init__(self, verbose: bool = False) -> None:
        super().__init__()
        self.verbose = verbose
        self.records: list[dict] = []
        self._start_times: dict[str, float] = {}
        self.tier_stats: dict[str, dict[str, int]] = defaultdict(
            lambda: {"run": 0, "passed": 0, "failed": 0, "errored": 0, "skipped": 0}
        )
        self.feature_stats: dict[str, dict[str, int]] = defaultdict(
            lambda: {"run": 0, "passed": 0, "failed": 0, "errored": 0, "skipped": 0}
        )

    def startTest(self, test: unittest.TestCase) -> None:
        super().startTest(test)
        self._start_times[test.id()] = time.perf_counter()

    def _record(self, test: unittest.TestCase, status: str, detail: str = "") -> None:
        elapsed = time.perf_counter() - self._start_times.pop(test.id(), time.perf_counter())
        tier, feature = _extract_meta(test)
        self.tier_stats[tier]["run"] += 1
        self.tier_stats[tier][status] += 1
        self.feature_stats[feature]["run"] += 1
        self.feature_stats[feature][status] += 1
        rec = {
            "id": test.id(),
            "name": getattr(test, "_testMethodName", str(test)),
            "tier": tier,
            "feature": feature,
            "status": status,
            "elapsed_s": round(elapsed, 4),
            "detail": detail,
        }
        self.records.append(rec)
        if self.verbose:
            tag = status.upper()
            print(f"[{tag:7s}] [T{tier}|{feature}] {rec['name']} ({elapsed:.3f}s)", flush=True)
            if detail and status in {"failed", "errored"}:
                print(detail, flush=True)

    def addSuccess(self, test: unittest.TestCase) -> None:
        super().addSuccess(test)
        self._record(test, "passed")

    def addFailure(self, test: unittest.TestCase, err) -> None:
        super().addFailure(test, err)
        self._record(test, "failed", self._exc_info_to_string(err, test))

    def addError(self, test: unittest.TestCase, err) -> None:
        super().addError(test, err)
        self._record(test, "errored", self._exc_info_to_string(err, test))

    def addSkip(self, test: unittest.TestCase, reason: str) -> None:
        super().addSkip(test, reason)
        self._record(test, "skipped", reason)


def _norm_exe(p: str | Path) -> str:
    return os.path.normcase(str(Path(p).resolve()))


def _in_process_imports_ok() -> bool:
    try:
        import numpy  # noqa: F401
        import pandas  # noqa: F401
        import pyarrow  # noqa: F401
        import scipy  # noqa: F401
        import sklearn  # noqa: F401
        return True
    except ImportError:
        return False


def _cleanup_dir(path: Path) -> None:
    if not path.exists():
        return
    for attempt in range(5):
        gc.collect()
        try:
            shutil.rmtree(path)
            return
        except (PermissionError, OSError):
            time.sleep(0.05 * (attempt + 1))
    shutil.rmtree(path, ignore_errors=True)


def _prune_stale_temp_dirs(base_tmp: Path, prefix: str = "e2e_run_", max_age_seconds: float = 7200.0) -> None:
    if not base_tmp.exists():
        return
    now = time.time()
    try:
        for entry in base_tmp.iterdir():
            if not entry.is_dir() or not entry.name.startswith(prefix):
                continue
            try:
                age = now - entry.stat().st_mtime
                if age > max_age_seconds:
                    _cleanup_dir(entry)
            except OSError:
                continue
    except OSError:
        pass


def _maybe_reexec_venv(workspace: Path) -> None:
    if os.environ.get("F4_E2E_REEXEC") == "1":
        return
    candidates: list[Path] = [
        workspace / ".venv" / "Scripts" / "python.exe",
        Path(os.environ.get("F4_PRIMARY_PYTHON", r"W:\alpha101\.venv\Scripts\python.exe")),
    ]
    cur_exe = _norm_exe(sys.executable)

    # First check if cur_exe matches any candidate AND imports all core deps in-process
    for cand in candidates:
        if not cand.exists():
            continue
        if cur_exe == _norm_exe(cand) and _in_process_imports_ok():
            return

    # Otherwise probe candidates with a fast find_spec check (no heavy DLL cold load)
    probe_code = (
        "import importlib.util, sys; "
        "mods=('numpy','pandas','pyarrow','scipy','sklearn'); "
        "sys.exit(0 if all(importlib.util.find_spec(m) is not None for m in mods) else 1)"
    )
    for cand in candidates:
        if not cand.exists():
            continue
        if cur_exe == _norm_exe(cand):
            continue
        try:
            probe = subprocess.run(
                [str(cand), "-c", probe_code],
                capture_output=True,
                timeout=60,
            )
        except (subprocess.TimeoutExpired, OSError):
            continue
        if probe.returncode != 0:
            continue
        env = os.environ.copy()
        env["F4_E2E_REEXEC"] = "1"
        proc = subprocess.run([str(cand), str(Path(__file__).resolve()), *sys.argv[1:]], env=env)
        raise SystemExit(proc.returncode)


def _feature_sort_key(feat: str) -> tuple[int, int, str]:
    m = re.match(r"^F(\d+)$", feat)
    if m:
        return (0, int(m.group(1)), feat)
    return (1, 0, feat)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="F4 Opaque-Box E2E Test Suite Runner")
    ap.add_argument("--tier", choices=["1", "2", "3", "4", "all"], default="all")
    ap.add_argument("--mode", choices=["full", "preflight"], default="full")
    ap.add_argument("--workspace", default=r"w:\SHEIN")
    ap.add_argument("--json-out", default=None)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    workspace = Path(args.workspace).resolve()
    _maybe_reexec_venv(workspace)

    tests_dir = Path(__file__).resolve().parent
    if str(tests_dir) not in sys.path:
        sys.path.insert(0, str(tests_dir))

    base_tmp = workspace / ".tmp"
    created_base_tmp = not base_tmp.exists()
    base_tmp.mkdir(parents=True, exist_ok=True)
    _prune_stale_temp_dirs(base_tmp, prefix="e2e_run_", max_age_seconds=7200.0)
    try:
        temp_root = base_tmp / f"e2e_run_{uuid.uuid4().hex[:10]}"
        temp_root.mkdir(parents=True, exist_ok=True)
    except OSError:
        # Avoid falling back to C:\ when W:\ temp is writable via mkdtemp in base_tmp
        temp_root = Path(tempfile.mkdtemp(prefix="e2e_run_", dir=str(base_tmp)))

    mpl_dir = temp_root / "mpl_cache"
    joblib_dir = temp_root / "joblib"
    polars_dir = temp_root / "polars"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    joblib_dir.mkdir(parents=True, exist_ok=True)
    polars_dir.mkdir(parents=True, exist_ok=True)

    os.environ["MPLCONFIGDIR"] = str(mpl_dir)
    os.environ["TMP"] = str(temp_root)
    os.environ["TEMP"] = str(temp_root)
    os.environ["TMPDIR"] = str(temp_root)
    os.environ["JOBLIB_TEMP_FOLDER"] = str(joblib_dir)
    os.environ["POLARS_TEMP_DIR"] = str(polars_dir)
    tempfile.tempdir = str(temp_root)
    os.environ.setdefault("F4_AUTO_CONFIGURE_ENV", "0")
    os.environ["F4_E2E_MODE"] = args.mode
    os.environ["F4_E2E_REAL_WORKSPACE"] = str(workspace)
    os.environ["F4_E2E_TEMP_ROOT"] = str(temp_root)
    os.environ["F4_E2E_REAL_F4_ZIP"] = str(workspace / "F4.zip")
    os.environ["F4_E2E_PYTHON"] = sys.executable

    atexit.register(_cleanup_dir, temp_root)

    t0 = time.perf_counter()
    try:
        import e2e_fixtures

        if args.mode == "preflight":
            target_root = e2e_fixtures.create_preflight_workspace(temp_root)
        else:
            target_root = workspace
        os.environ["F4_E2E_TARGET_ROOT"] = str(target_root)

        tiers_to_run = ["1", "2", "3", "4"] if args.tier == "all" else [args.tier]
        loader = unittest.TestLoader()
        suite = unittest.TestSuite()
        for t in tiers_to_run:
            mod = __import__(TIER_MODULES[t])
            suite.addTests(loader.loadTestsFromModule(mod))

        result = E2ETestResult(verbose=args.verbose)
        suite.run(result)
        elapsed = time.perf_counter() - t0

        total_run = result.testsRun
        passed = sum(1 for r in result.records if r["status"] == "passed")
        failed = len(result.failures)
        errored = len(result.errors)
        skipped = len(result.skipped)

        print("\n" + "=" * 72)
        print(f"F4 E2E TEST SUMMARY | mode={args.mode} | tier={args.tier} | elapsed={elapsed:.2f}s")
        print("=" * 72)
        print("By Tier:")
        for t in sorted(result.tier_stats.keys()):
            st = result.tier_stats[t]
            print(
                f"  Tier {t}: run={st['run']:3d}  pass={st['passed']:3d}  "
                f"fail={st['failed']:2d}  err={st['errored']:2d}  skip={st['skipped']:2d}"
            )
        print("By Feature:")
        for feat in sorted(result.feature_stats.keys(), key=_feature_sort_key):
            st = result.feature_stats[feat]
            print(
                f"  {feat:15s}: run={st['run']:3d}  pass={st['passed']:3d}  "
                f"fail={st['failed']:2d}  err={st['errored']:2d}  skip={st['skipped']:2d}"
            )
        print("-" * 72)
        print(
            f"TOTAL: run={total_run}  pass={passed}  fail={failed}  error={errored}  skip={skipped}"
        )

        if not args.verbose and (failed > 0 or errored > 0):
            print("\nFailures / Errors:")
            for r in result.records:
                if r["status"] in {"failed", "errored"}:
                    print(f"  - [{r['status'].upper()}] {r['id']}: {r['detail'].splitlines()[-1] if r['detail'] else ''}")

        summary_payload = {
            "mode": args.mode,
            "tier": args.tier,
            "workspace": str(workspace),
            "target_root": str(target_root),
            "elapsed_s": round(elapsed, 4),
            "total_run": total_run,
            "passed": passed,
            "failed": failed,
            "errored": errored,
            "skipped": skipped,
            "by_tier": dict(result.tier_stats),
            "by_feature": dict(result.feature_stats),
            "records": result.records,
        }
        if args.json_out:
            jp = Path(args.json_out)
            jp.parent.mkdir(parents=True, exist_ok=True)
            jp.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        ok = total_run > 0 and failed == 0 and errored == 0 and (args.mode != "full" or skipped == 0)
        return 0 if ok else 1
    finally:
        e2e_fixtures_mod = sys.modules.get("e2e_fixtures")
        if e2e_fixtures_mod is not None:
            e2e_fixtures_mod.clear_src_modules()
        _cleanup_dir(temp_root)
        if created_base_tmp and base_tmp.exists():
            try:
                if not any(base_tmp.iterdir()):
                    base_tmp.rmdir()
            except OSError:
                pass


if __name__ == "__main__":
    raise SystemExit(main())
