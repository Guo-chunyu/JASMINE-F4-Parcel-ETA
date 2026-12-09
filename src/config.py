from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Final

# Portable project root: honor F4_ROOT_DIR if set, otherwise resolve dynamically from this file's repo root
_DEFAULT_ROOT = Path(__file__).resolve().parent.parent
ROOT_DIR: Final[Path] = Path(os.environ.get("F4_ROOT_DIR", str(_DEFAULT_ROOT))).resolve()
VENV_DIR: Final[Path] = ROOT_DIR / ".venv"


def _resolve_primary_python() -> Path:
    env_py = os.environ.get("F4_PRIMARY_PYTHON")
    if env_py:
        return Path(env_py)
    cand = VENV_DIR / ("Scripts" if os.name == "nt" else "bin") / ("python.exe" if os.name == "nt" else "python")
    if cand.exists():
        return cand
    return Path(sys.executable)


def _resolve_gpu_python(primary: Path) -> Path:
    env_gpu = os.environ.get("F4_GPU_PYTHON")
    if env_gpu:
        return Path(env_gpu)
    # A different environment must be an explicit choice, never a machine-local guess.
    return primary


def _resolve_pdf_python(primary: Path) -> Path:
    env_pdf = os.environ.get("F4_PDF_PYTHON")
    if env_pdf:
        return Path(env_pdf)
    # Install the pdf extra in this environment or explicitly set F4_PDF_PYTHON.
    return primary


# Do not .resolve() venv python paths so pyvenv.cfg stays active
PRIMARY_PYTHON: Final[Path] = _resolve_primary_python()
GPU_PYTHON: Final[Path] = _resolve_gpu_python(PRIMARY_PYTHON)
PDF_PYTHON: Final[Path] = _resolve_pdf_python(PRIMARY_PYTHON)
PYTHON_RUNTIMES: Final[dict[str, Path]] = {
    "primary": PRIMARY_PYTHON,
    "gpu": GPU_PYTHON,
    "pdf": PDF_PYTHON,
}

# Keep all caches & temp directories strictly inside ROOT_DIR (zero writes to system C:\ drive)
CACHE_ROOT: Final[Path] = ROOT_DIR / ".cache"
CACHE_DIRS: Final[dict[str, Path]] = {
    "uv": CACHE_ROOT / "uv",
    "uv_python": CACHE_ROOT / "uv" / "python",
    "uv_tools": CACHE_ROOT / "uv" / "tools",
    "pip": CACHE_ROOT / "pip",
    "mpl": CACHE_ROOT / "mpl",
    "torch": CACHE_ROOT / "torch",
    "torch_inductor": CACHE_ROOT / "torch_inductor",
    "hf": CACHE_ROOT / "hf",
    "cuda": CACHE_ROOT / "cuda",
    "xdg": CACHE_ROOT / "xdg",
}

TMP_DIR: Final[Path] = ROOT_DIR / ".tmp"
JOBLIB_TMP_DIR: Final[Path] = TMP_DIR / "joblib"
POLARS_TMP_DIR: Final[Path] = TMP_DIR / "polars"

# Data & raw archive paths
ZIP_PATH: Final[Path] = ROOT_DIR / "F4.zip"
DATA_DIR: Final[Path] = ROOT_DIR / "data"
RAW_DIR: Final[Path] = DATA_DIR / "raw"
RAW_PACKAGE_DIR: Final[Path] = RAW_DIR / "F4_包裹何时到_资料包"
SCORE_SCRIPT_PATH: Final[Path] = RAW_PACKAGE_DIR / "tools" / "score.py"

PROCESSED_DIR: Final[Path] = DATA_DIR / "processed"
TRAIN_CORE_PARQUET: Final[Path] = PROCESSED_DIR / "train_core.parquet"
TRAIN_STAGES_PARQUET: Final[Path] = PROCESSED_DIR / "train_stages.parquet"
TEST_PARQUET: Final[Path] = PROCESSED_DIR / "test.parquet"
CATEGORY_MAPS_PATH: Final[Path] = PROCESSED_DIR / "category_maps.json"
SHPP_POST_NO_MAP_PATH: Final[Path] = PROCESSED_DIR / "shpp_post_no_map.parquet"

# Experiments, outputs & report paths
EXPERIMENTS_DIR: Final[Path] = ROOT_DIR / "experiments"
ARTIFACTS_DIR: Final[Path] = EXPERIMENTS_DIR / "artifacts"
LEDGER_PATH: Final[Path] = EXPERIMENTS_DIR / "ledger.csv"

OUTPUTS_DIR: Final[Path] = ROOT_DIR / "outputs"
SUBMISSION_PATH: Final[Path] = OUTPUTS_DIR / "submission.csv"

REPORT_DIR: Final[Path] = ROOT_DIR / "report"
REPORT_PDF_PATH: Final[Path] = REPORT_DIR / "F4_solution_report.pdf"

# Compute, reproducibility & competition constants
RANDOM_SEED: Final[int] = 42
DEFAULT_NUM_THREADS: Final[int] = min(16, os.cpu_count() or 8)
TOTAL_RAM_GB: Final[float] = 15.63
GPU_VRAM_GB: Final[float] = 8.0
C_DRIVE_MIN_FREE_GB: Final[float] = 0.25

TAU_GRID: Final[tuple[float, ...]] = (
    0.02, 0.05, 0.10, 0.25, 0.50, 0.70, 0.80,
    0.85, 0.90, 0.93, 0.95, 0.97, 0.985, 0.995,
)
ONTIME_TARGET: Final[float] = 0.90
SEVERE_OVER_HOURS: Final[float] = 24.0
SEVERE_TARGET: Final[float] = 0.03
PENALTY_WEIGHT: Final[float] = 500.0


def configure_w_env(create_dirs: bool = True, override: bool = True) -> dict[str, str]:
    """Force all library caches and temp directories inside ROOT_DIR (never system drive)."""
    if create_dirs:
        for d in (*CACHE_DIRS.values(), TMP_DIR, JOBLIB_TMP_DIR, POLARS_TMP_DIR):
            d.mkdir(parents=True, exist_ok=True)

    env_map = {
        "TMP": str(TMP_DIR),
        "TEMP": str(TMP_DIR),
        "TMPDIR": str(TMP_DIR),
        "UV_CACHE_DIR": str(CACHE_DIRS["uv"]),
        "UV_PYTHON_INSTALL_DIR": str(CACHE_DIRS["uv_python"]),
        "UV_TOOL_DIR": str(CACHE_DIRS["uv_tools"]),
        "UV_LINK_MODE": "copy",
        "UV_PYTHON_DOWNLOADS": "never",
        "PIP_CACHE_DIR": str(CACHE_DIRS["pip"]),
        "MPLCONFIGDIR": str(CACHE_DIRS["mpl"]),
        "MPLBACKEND": "Agg",
        "TORCH_HOME": str(CACHE_DIRS["torch"]),
        "TORCHINDUCTOR_CACHE_DIR": str(CACHE_DIRS["torch_inductor"]),
        "HF_HOME": str(CACHE_DIRS["hf"]),
        "JOBLIB_TEMP_FOLDER": str(JOBLIB_TMP_DIR),
        "POLARS_TEMP_DIR": str(POLARS_TMP_DIR),
        "CUDA_CACHE_PATH": str(CACHE_DIRS["cuda"]),
        "XDG_CACHE_HOME": str(CACHE_DIRS["xdg"]),
    }

    for k, v in env_map.items():
        if override or k not in os.environ:
            os.environ[k] = v

    tempfile.tempdir = str(TMP_DIR)
    return env_map


def get_w_subprocess_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Return subprocess environment with all caches/temps isolated inside ROOT_DIR and PYTHONPATH set."""
    w_env = configure_w_env(create_dirs=True, override=True)
    env = os.environ.copy()
    env.update(w_env)
    env["PYTHONPATH"] = str(ROOT_DIR)
    if extra:
        env.update(extra)
    return env


def ensure_project_dirs() -> None:
    """Create canonical project directories inside ROOT_DIR."""
    configure_w_env(create_dirs=True, override=True)
    for d in (RAW_DIR, PROCESSED_DIR, EXPERIMENTS_DIR, ARTIFACTS_DIR, OUTPUTS_DIR, REPORT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def assert_disk_safety(
    min_c_free_gb: float = C_DRIVE_MIN_FREE_GB,
    min_w_free_gb: float = 20.0,
) -> tuple[float, float]:
    """Verify workspace drive (and C:\\ on Windows if present) free space (GiB) remain above safety thresholds."""
    ws_anchor = ROOT_DIR.anchor or str(ROOT_DIR)
    ws_path = ws_anchor if Path(ws_anchor).exists() else str(ROOT_DIR)
    ws_free_gb = shutil.disk_usage(ws_path).free / (1024**3)

    if os.name == "nt" and Path("C:\\").exists():
        sys_free_gb = shutil.disk_usage("C:\\").free / (1024**3)
        sys_label = "C:\\"
    else:
        sys_free_gb = ws_free_gb
        sys_label = ws_path

    if sys_free_gb < min_c_free_gb:
        raise RuntimeError(
            f"{sys_label} free space dropped below threshold: {sys_free_gb:.2f} GiB < {min_c_free_gb:.2f} GiB"
        )
    if ws_free_gb < min_w_free_gb:
        raise RuntimeError(
            f"Workspace ({ws_path}) free space below threshold: {ws_free_gb:.2f} GiB < {min_w_free_gb:.2f} GiB"
        )
    return sys_free_gb, ws_free_gb


if os.environ.get("F4_AUTO_CONFIGURE_ENV", "1") == "1":
    configure_w_env(create_dirs=True, override=True)
