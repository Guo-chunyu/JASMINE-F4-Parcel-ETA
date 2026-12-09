"""Pytest session isolation for direct `pytest` runs on `tests_e2e/`."""
from __future__ import annotations

import atexit
import gc
import os
import shutil
import sys
import tempfile
import time
import uuid
from pathlib import Path

_TESTS_E2E_DIR = Path(__file__).resolve().parent
if str(_TESTS_E2E_DIR) not in sys.path:
    sys.path.insert(0, str(_TESTS_E2E_DIR))

_SESSION_TEMP_ROOT: Path | None = None
_OWNS_TEMP_ROOT = False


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


def _prune_stale_pytest_dirs(base_tmp: Path, max_age_seconds: float = 7200.0) -> None:
    if not base_tmp.exists():
        return
    now = time.time()
    try:
        for entry in base_tmp.iterdir():
            if not entry.is_dir() or not entry.name.startswith("e2e_pytest_"):
                continue
            try:
                if now - entry.stat().st_mtime > max_age_seconds:
                    _cleanup_dir(entry)
            except OSError:
                continue
    except OSError:
        pass


def _ensure_session_isolation() -> None:
    global _SESSION_TEMP_ROOT, _OWNS_TEMP_ROOT
    if _SESSION_TEMP_ROOT is not None:
        return

    real_ws = Path(os.environ.get("F4_E2E_REAL_WORKSPACE", str(_TESTS_E2E_DIR.parent))).resolve()
    os.environ.setdefault("F4_E2E_REAL_WORKSPACE", str(real_ws))
    os.environ.setdefault("F4_E2E_REAL_F4_ZIP", str(real_ws / "F4.zip"))
    os.environ.setdefault("F4_E2E_PYTHON", sys.executable)
    os.environ.setdefault("F4_AUTO_CONFIGURE_ENV", "0")

    existing_temp = os.environ.get("F4_E2E_TEMP_ROOT")
    if existing_temp:
        _SESSION_TEMP_ROOT = Path(existing_temp).resolve()
        _SESSION_TEMP_ROOT.mkdir(parents=True, exist_ok=True)
        _OWNS_TEMP_ROOT = False
        return

    base_tmp = real_ws / ".tmp"
    base_tmp.mkdir(parents=True, exist_ok=True)
    _prune_stale_pytest_dirs(base_tmp)

    temp_root = base_tmp / f"e2e_pytest_{uuid.uuid4().hex[:10]}"
    temp_root.mkdir(parents=True, exist_ok=True)
    mpl_dir = temp_root / "mpl_cache"
    joblib_dir = temp_root / "joblib"
    polars_dir = temp_root / "polars"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    joblib_dir.mkdir(parents=True, exist_ok=True)
    polars_dir.mkdir(parents=True, exist_ok=True)

    os.environ["F4_E2E_TEMP_ROOT"] = str(temp_root)
    os.environ["TMP"] = str(temp_root)
    os.environ["TEMP"] = str(temp_root)
    os.environ["TMPDIR"] = str(temp_root)
    os.environ["MPLCONFIGDIR"] = str(mpl_dir)
    os.environ["JOBLIB_TEMP_FOLDER"] = str(joblib_dir)
    os.environ["POLARS_TEMP_DIR"] = str(polars_dir)
    tempfile.tempdir = str(temp_root)

    if os.environ.get("F4_E2E_MODE", "").strip().lower() == "preflight" and not os.environ.get("F4_E2E_TARGET_ROOT"):
        import e2e_fixtures
        target_root = e2e_fixtures.create_preflight_workspace(temp_root)
        os.environ["F4_E2E_TARGET_ROOT"] = str(target_root)

    _SESSION_TEMP_ROOT = temp_root
    _OWNS_TEMP_ROOT = True
    atexit.register(_teardown_session_isolation)


def _teardown_session_isolation() -> None:
    global _SESSION_TEMP_ROOT, _OWNS_TEMP_ROOT
    e2e_fixtures_mod = sys.modules.get("e2e_fixtures")
    if e2e_fixtures_mod is not None:
        e2e_fixtures_mod.clear_src_modules()
    if _OWNS_TEMP_ROOT and _SESSION_TEMP_ROOT is not None:
        _cleanup_dir(_SESSION_TEMP_ROOT)
    _SESSION_TEMP_ROOT = None
    _OWNS_TEMP_ROOT = False


_ensure_session_isolation()


def pytest_configure(config) -> None:  # noqa: ARG001
    _ensure_session_isolation()


def pytest_sessionfinish(session, exitstatus) -> None:  # noqa: ARG001
    _teardown_session_isolation()
