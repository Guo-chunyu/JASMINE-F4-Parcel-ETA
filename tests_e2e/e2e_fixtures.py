"""Shared fixtures, F4.zip oracle, PDF inspector, AST anti-leakage scanner,
and deterministic preflight mock workspace builder for w:\\SHEIN\\tests_e2e.
"""
from __future__ import annotations

import ast
import contextlib
import csv
import io
import json
import os
import re
import shutil
import sys
import tempfile
import uuid
import zipfile
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Authoritative F4.zip Constants (verified directly against F4.zip CSVs/docs)
# ---------------------------------------------------------------------------

SHARED_23_COLS: tuple[str, ...] = (
    "pkg_no",
    "pkg_goods_cnt",
    "weight",
    "shpp_country_nm",
    "shpp_prvn_nm",
    "shpp_city_nm",
    "stk_cate_tp_nm",
    "shpp_chnl",
    "lgs_company_nm",
    "combine_flag",
    "combine_type",
    "start_airport_cd",
    "end_airport_cd",
    "mode_category",
    "pay_mthd",
    "business_tp",
    "operation_type",
    "route_cat",
    "sale_area",
    "send_country_nm",
    "shpp_post_no",
    "pay_time",
    "issue_time",
)

STAGE_43_COLS: tuple[str, ...] = (
    "occupy_time",
    "pack_time",
    "preshpp_time",
    "closebox_time",
    "start_time",
    "task_finish_time",
    "sending_time",
    "goods_send_time",
    "combine_pkg_send_time",
    "fillcarshpp_time",
    "fillcarcmplt_time",
    "plantakeoff_time",
    "takeoff_time",
    "arrived_unload_place_time",
    "tran_arrival_time",
    "customs_clear_time",
    "outbound_transfer_time",
    "fully_released_time",
    "arrive_time",
    "noa",
    "arriving_gha",
    "stocked",
    "out_of_stock",
    "waiting_for_pick_up",
    "arriving_lm_hub",
    "fm_arrive_time",
    "fm_collect_time",
    "accept_time",
    "outsend_time",
    "shpp_time",
    "merchant_shpp_time",
    "subfillcar_time",
    "mainreceive_time",
    "subpack_time",
    "subclosebox_time",
    "subarrive_time",
    "status_7_time",
    "status_8_time",
    "wait_for_collect_time",
    "collectsign_time",
    "outsendcollectsign_time",
    "sub_transport_time_parsed",
    "sign_time",
)

STAGE_42_NO_SIGN: tuple[str, ...] = STAGE_43_COLS[:-1]

ALL_NULL_STAGE_COLS: tuple[str, ...] = (
    "tran_arrival_time",
    "noa",
    "arriving_gha",
    "stocked",
    "out_of_stock",
    "waiting_for_pick_up",
    "arriving_lm_hub",
    "fm_arrive_time",
    "subarrive_time",
    "status_7_time",
    "status_8_time",
)

TRAIN_67_COLS: tuple[str, ...] = SHARED_23_COLS + STAGE_43_COLS + ("y_total_hours",)

CARRIERS_8: tuple[str, ...] = tuple(f"LSP_{i:04d}" for i in range(1, 9))
CARRIERS_8_SET: frozenset[str] = frozenset(CARRIERS_8)

EXPECTED_TRAIN_ROW_COUNT: int = 5_267_074
EXPECTED_TEST_ROW_COUNT: int = 911_415

EXPECTED_TEST_CARRIER_COUNTS: dict[str, int] = {
    "LSP_0001": 20_353,
    "LSP_0002": 160_892,
    "LSP_0003": 79_433,
    "LSP_0004": 24_656,
    "LSP_0005": 6_776,
    "LSP_0006": 458_515,
    "LSP_0007": 156_860,
    "LSP_0008": 3_930,
}

UNSEEN_TEST_CHANNELS: dict[str, tuple[str, int]] = {
    "CH_0051": ("LSP_0001", 2_961),
    "CH_0032": ("LSP_0005", 24),
}

NULLABLE_DECISION_COLS: tuple[str, ...] = (
    "combine_type",
    "start_airport_cd",
    "end_airport_cd",
    "route_cat",
    "send_country_nm",
)

CONSTANT_DECISION_COLS: dict[str, str] = {
    "shpp_country_nm": "CO_0001",
    "pay_mthd": "PM_0001",
    "send_country_nm": "SC_0001",
}

PKG_NO_REGEX = re.compile(r"^PKG_[0-9A-F]{12}$")


# ---------------------------------------------------------------------------
# Context, Temp Directory Isolation & Dynamic src.* Import Adapter
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class E2EContext:
    mode: str
    real_workspace: Path
    target_root: Path
    temp_root: Path
    python_exe: str
    f4_zip_path: Path


def get_context() -> E2EContext:
    default_ws = Path(__file__).resolve().parent.parent
    mode = os.environ.get("F4_E2E_MODE", "full").strip().lower()
    if mode not in {"full", "preflight"}:
        mode = "full"
    real_ws = Path(os.environ.get("F4_E2E_REAL_WORKSPACE", str(default_ws))).resolve()
    target_root = Path(os.environ.get("F4_E2E_TARGET_ROOT", str(real_ws))).resolve()
    temp_env = os.environ.get("F4_E2E_TEMP_ROOT")
    if temp_env:
        temp_root = Path(temp_env).resolve()
    else:
        tmp_base = real_ws / ".tmp"
        tmp_base.mkdir(parents=True, exist_ok=True)
        temp_root = tmp_base
    python_exe = os.environ.get("F4_E2E_PYTHON", sys.executable)
    f4_zip = Path(os.environ.get("F4_E2E_REAL_F4_ZIP", str(real_ws / "F4.zip"))).resolve()
    return E2EContext(
        mode=mode,
        real_workspace=real_ws,
        target_root=target_root,
        temp_root=temp_root,
        python_exe=python_exe,
        f4_zip_path=f4_zip,
    )


@contextlib.contextmanager
def e2e_temp_dir(prefix: str = "e2e_sub_") -> Iterator[Path]:
    ctx = get_context()
    ctx.temp_root.mkdir(parents=True, exist_ok=True)
    d = Path(tempfile.mkdtemp(prefix=prefix, dir=str(ctx.temp_root)))
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)


_LAST_IMPORT_ROOT: str | None = None


def clear_src_modules() -> None:
    for name in list(sys.modules.keys()):
        if name == "src" or name.startswith("src."):
            del sys.modules[name]


def import_target_src(module_name: str, root: Path | None = None, force_reload: bool = False) -> Any:
    global _LAST_IMPORT_ROOT
    ctx = get_context()
    resolved_root = str((root or ctx.target_root).resolve())
    if force_reload or _LAST_IMPORT_ROOT != resolved_root:
        clear_src_modules()
        _LAST_IMPORT_ROOT = resolved_root
    # Ensure resolved_root is at the front of sys.path
    if resolved_root in sys.path:
        sys.path.remove(resolved_root)
    sys.path.insert(0, resolved_root)
    import importlib
    return importlib.import_module(module_name)


def run_cli(
    args: list[str],
    cwd: Path | None = None,
    target_root: Path | None = None,
    timeout: int = 120,
    extra_env: dict[str, str] | None = None,
):
    import subprocess

    ctx = get_context()
    root = (target_root or ctx.target_root).resolve()
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{root}{os.pathsep}{existing_pp}" if existing_pp else str(root)
    mpl_dir = ctx.temp_root / "mpl_cache"
    joblib_dir = ctx.temp_root / "joblib"
    polars_dir = ctx.temp_root / "polars"
    mpl_dir.mkdir(parents=True, exist_ok=True)
    joblib_dir.mkdir(parents=True, exist_ok=True)
    polars_dir.mkdir(parents=True, exist_ok=True)
    env["MPLCONFIGDIR"] = str(mpl_dir)
    env["TMP"] = str(ctx.temp_root)
    env["TEMP"] = str(ctx.temp_root)
    env["TMPDIR"] = str(ctx.temp_root)
    env["JOBLIB_TEMP_FOLDER"] = str(joblib_dir)
    env["POLARS_TEMP_DIR"] = str(polars_dir)
    env.setdefault("F4_AUTO_CONFIGURE_ENV", "0")
    env["PYTHONIOENCODING"] = "utf-8"
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [ctx.python_exe, *args],
        cwd=str(cwd or root),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )


def sp_get(sp: Any, key: str) -> Any:
    if isinstance(sp, dict):
        return sp[key]
    return getattr(sp, key)


def to_pandas_df(obj: Any) -> pd.DataFrame:
    if isinstance(obj, pd.DataFrame):
        return obj
    if hasattr(obj, "to_pandas") and callable(obj.to_pandas):
        try:
            return obj.to_pandas()
        except Exception:
            if hasattr(obj, "to_dict") and callable(obj.to_dict):
                try:
                    return pd.DataFrame(obj.to_dict(as_series=False))
                except TypeError:
                    return pd.DataFrame(obj.to_dict())
            raise
    if isinstance(obj, dict):
        return pd.DataFrame(obj)
    return pd.DataFrame(obj)


# ---------------------------------------------------------------------------
# F4.zip Reference Oracle
# ---------------------------------------------------------------------------

class F4ZipOracle:
    _ZIP_PREFIX = "F4_包裹何时到_资料包/"
    _CACHE: dict[str, dict[str, Any]] = {}

    def __init__(self, zip_path: Path | None = None) -> None:
        ctx = get_context()
        self.zip_path = (zip_path or ctx.f4_zip_path).resolve()
        key = str(self.zip_path)
        if key not in F4ZipOracle._CACHE:
            F4ZipOracle._CACHE[key] = {}
        self._cache = F4ZipOracle._CACHE[key]

    def _assert_zip_exists(self) -> None:
        if not self.zip_path.exists():
            raise FileNotFoundError(f"F4.zip not found at {self.zip_path}")

    def read_member_bytes(self, rel_path: str) -> bytes:
        self._assert_zip_exists()
        member = rel_path if rel_path.startswith(self._ZIP_PREFIX) else f"{self._ZIP_PREFIX}{rel_path}"
        with zipfile.ZipFile(self.zip_path, "r") as zf:
            return zf.read(member)

    def load_official_scorer(self):
        if "scorer" in self._cache:
            return self._cache["scorer"]
        src_code = self.read_member_bytes("tools/score.py").decode("utf-8")
        ns: dict[str, Any] = {}
        exec(compile(src_code, "F4.zip/tools/score.py", "exec"), ns)
        res = (ns["score"], src_code)
        self._cache["scorer"] = res
        return res

    def extract_score_py(self, dest_dir: Path) -> Path:
        dest_dir.mkdir(parents=True, exist_ok=True)
        out = dest_dir / "score.py"
        out.write_bytes(self.read_member_bytes("tools/score.py"))
        return out

    def run_score_py_cli(
        self,
        truth_csv: Path,
        pred_csv: Path,
        score_py_path: Path | None = None,
    ) -> tuple[int, str, str, dict[str, float]]:
        import subprocess

        with e2e_temp_dir("score_cli_") as tmp:
            if score_py_path is None:
                sp = self.extract_score_py(tmp)
            else:
                sp = score_py_path
            ctx = get_context()
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            env["TMP"] = str(ctx.temp_root)
            env["TEMP"] = str(ctx.temp_root)
            env["TMPDIR"] = str(ctx.temp_root)
            env["JOBLIB_TEMP_FOLDER"] = str(ctx.temp_root / "joblib")
            env["POLARS_TEMP_DIR"] = str(ctx.temp_root / "polars")
            proc = subprocess.run(
                [ctx.python_exe, str(sp), "--truth", str(truth_csv), "--pred", str(pred_csv)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                timeout=120,
            )
        metrics: dict[str, float] = {}
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                m = re.match(r"^(ME|pen_ontime|pen_severe|B|A)\s+([-+]?[\d,]+(?:\.\d+)?)\s*$", line.strip())
                if m:
                    metrics[m.group(1)] = float(m.group(2).replace(",", ""))
        return proc.returncode, proc.stdout, proc.stderr, metrics

    def get_test_ids_and_carriers(self) -> tuple[pd.DataFrame, set[str]]:
        if "test_meta" in self._cache:
            return self._cache["test_meta"]
        self._assert_zip_exists()
        with zipfile.ZipFile(self.zip_path, "r") as zf:
            with zf.open(f"{self._ZIP_PREFIX}data/test_202609.csv", "r") as fh:
                df = pd.read_csv(
                    fh,
                    usecols=["pkg_no", "lgs_company_nm", "shpp_chnl"],
                    dtype={"pkg_no": str, "lgs_company_nm": str, "shpp_chnl": str},
                )
        id_set = set(df["pkg_no"].tolist())
        res = (df, id_set)
        self._cache["test_meta"] = res
        return res

    def get_doc_specs(self) -> dict[str, list[str]]:
        if "doc_specs" in self._cache:
            return self._cache["doc_specs"]
        self._assert_zip_exists()
        with zipfile.ZipFile(self.zip_path, "r") as zf:
            with zf.open(f"{self._ZIP_PREFIX}data/test_202609.csv", "r") as tfh:
                test_header = tfh.readline().decode("utf-8").strip().split(",")
            with zf.open(f"{self._ZIP_PREFIX}data/train_202608_0920.csv", "r") as trfh:
                train_header = trfh.readline().decode("utf-8").strip().split(",")
        specs = {
            "test_cols": test_header,
            "train_cols": train_header,
            "stage_cols": train_header[23:66],
        }
        self._cache["doc_specs"] = specs
        return specs

    def validate_submission_oracle(self, sub_df: pd.DataFrame) -> tuple[bool, list[str]]:
        _, test_id_set = self.get_test_ids_and_carriers()
        errs: list[str] = []
        if list(sub_df.columns) != ["pkg_no", "pred_hours"]:
            errs.append(f"列名不匹配: {list(sub_df.columns)}")
            return False, errs
        if len(sub_df) == 0:
            errs.append("预测文件为空")
            return False, errs
        if sub_df["pkg_no"].isna().any():
            errs.append("pkg_no 存在缺失值")
        if sub_df["pkg_no"].duplicated().any():
            errs.append("pkg_no 有重复")
        if set(sub_df["pkg_no"].astype(str)) != test_id_set:
            errs.append("pkg_no 集合与验证集不一致（缺少或多出）")
        v = pd.to_numeric(sub_df["pred_hours"], errors="coerce")
        if not (np.isfinite(v.to_numpy(dtype=float)) & (v.to_numpy(dtype=float) > 0)).all():
            errs.append("pred_hours 须为有限正数")
        return len(errs) == 0, errs


# ---------------------------------------------------------------------------
# Table / Parquet Readers (Memory-bounded & Mode-aware)
# ---------------------------------------------------------------------------

def has_real_parquet_engine() -> bool:
    for mod in ("pyarrow.parquet", "polars"):
        try:
            __import__(mod)
            return True
        except ImportError:
            continue
    return False


def is_parquet_file(path: Path) -> bool:
    if not path.exists() or path.stat().st_size < 12:
        return False
    with open(path, "rb") as fh:
        head = fh.read(4)
        fh.seek(-4, os.SEEK_END)
        tail = fh.read(4)
    return head == b"PAR1" and tail == b"PAR1"


def read_parquet_schema_and_count(path: Path) -> tuple[list[str], int]:
    ctx = get_context()
    if path.exists():
        try:
            import pyarrow.parquet as pq
            pf = pq.ParquetFile(path)
            return list(pf.schema_arrow.names), int(pf.metadata.num_rows)
        except Exception:
            pass
        try:
            import polars as pl
            lf = pl.scan_parquet(path)
            cols = list(lf.collect_schema().names())
            cnt = int(lf.select(pl.len()).collect().item())
            return cols, cnt
        except Exception:
            pass
    # Preflight fallback companion pickle/csv when pyarrow/polars unavailable
    if ctx.mode == "preflight":
        pkl_path = path.with_suffix(".pkl")
        if pkl_path.exists():
            df = pd.read_pickle(pkl_path)
            return list(df.columns), len(df)
    raise RuntimeError(f"Unable to read Parquet schema/count from {path}")


def read_table_auto(
    path: Path,
    columns: list[str] | None = None,
    max_rows: int | None = None,
) -> pd.DataFrame:
    ctx = get_context()
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, usecols=columns, nrows=max_rows)
    if path.exists() and is_parquet_file(path):
        try:
            import pyarrow.parquet as pq
            if max_rows is not None:
                pf = pq.ParquetFile(path)
                batches = []
                seen = 0
                for batch in pf.iter_batches(batch_size=min(max_rows, 100_000), columns=columns):
                    batches.append(batch.to_pandas())
                    seen += len(batch)
                    if seen >= max_rows:
                        break
                df = pd.concat(batches, ignore_index=True) if batches else pd.DataFrame(columns=columns or [])
                return df.iloc[:max_rows].copy()
            return pq.read_table(path, columns=columns).to_pandas()
        except ImportError:
            pass
        try:
            import polars as pl
            lf = pl.scan_parquet(path)
            if columns:
                lf = lf.select(columns)
            if max_rows is not None:
                lf = lf.limit(max_rows)
            return lf.collect().to_pandas()
        except ImportError:
            pass
        try:
            return pd.read_parquet(path, columns=columns)
        except ImportError:
            if ctx.mode != "preflight":
                raise
    if ctx.mode == "preflight":
        pkl_path = path.with_suffix(".pkl")
        if pkl_path.exists():
            df = pd.read_pickle(pkl_path)
            if columns is not None:
                df = df[columns]
            if max_rows is not None:
                df = df.iloc[:max_rows]
            return df.copy()
    raise FileNotFoundError(f"Table not readable (mode={ctx.mode}): {path}")


def write_table_auto(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wrote_parquet = False
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
        pq.write_table(pa.Table.from_pandas(df, preserve_index=False), path)
        wrote_parquet = True
    except ImportError:
        try:
            import polars as pl
            pl.from_pandas(df).write_parquet(path)
            wrote_parquet = True
        except ImportError:
            pass
    if not wrote_parquet:
        if get_context().mode != "preflight":
            raise ImportError("Neither pyarrow nor polars is available to write Parquet in full mode")
        # Preflight-only minimal PAR1 marker + companion .pkl so system Python works without pyarrow
        path.write_bytes(b"PAR1MOCKPAR1")
        df.to_pickle(path.with_suffix(".pkl"))


# ---------------------------------------------------------------------------
# PDF Inspector (pypdf -> fitz -> pdfinfo (if rc==0) -> pure-Python fallback)
# ---------------------------------------------------------------------------

def _decode_cmap_bytes(data: bytes, cmap: dict[int, str]) -> str | None:
    has_2byte = any(k > 0xFF for k in cmap) or (
        len(data) % 2 == 0
        and any(int.from_bytes(data[i:i + 2], "big") in cmap for i in range(0, len(data) - 1, 2))
    )
    if has_2byte and len(data) % 2 == 0:
        chars = []
        matched = 0
        for i in range(0, len(data), 2):
            code = int.from_bytes(data[i:i + 2], "big")
            if code in cmap:
                chars.append(cmap[code])
                matched += 1
            elif 32 <= code <= 126:
                chars.append(chr(code))
        if matched > 0:
            return "".join(chars)
    chars1 = []
    matched1 = 0
    for b in data:
        if b in cmap:
            chars1.append(cmap[b])
            matched1 += 1
        elif 32 <= b <= 126:
            chars1.append(chr(b))
    if matched1 > 0:
        return "".join(chars1)
    return None


def _decode_pdf_literal(raw_bytes: bytes, cmap: dict[int, str] | None = None) -> str:
    out = bytearray()
    i = 0
    n = len(raw_bytes)
    while i < n:
        b = raw_bytes[i]
        if b == 0x5C and i + 1 < n:  # backslash escape
            nxt = raw_bytes[i + 1]
            if nxt in b"nrtbf()\\":
                mapping = {
                    ord("n"): 10, ord("r"): 13, ord("t"): 9,
                    ord("b"): 8, ord("f"): 12,
                    ord("("): ord("("), ord(")"): ord(")"), ord("\\"): ord("\\"),
                }
                out.append(mapping[nxt])
                i += 2
                continue
            elif 48 <= nxt <= 55:  # octal \ddd
                oct_digits = bytes([nxt])
                j = i + 2
                while j < min(i + 4, n) and 48 <= raw_bytes[j] <= 55:
                    oct_digits += bytes([raw_bytes[j]])
                    j += 1
                out.append(int(oct_digits, 8) & 0xFF)
                i = j
                continue
            elif nxt == 13 and i + 2 < n and raw_bytes[i + 2] == 10:  # \r\n line continuation
                i += 3
                continue
            elif nxt in (10, 13):
                i += 2
                continue
            else:
                out.append(nxt)
                i += 2
                continue
        out.append(b)
        i += 1
    data = bytes(out)
    if data.startswith(b"\xfe\xff"):
        return data[2:].decode("utf-16-be", errors="replace")
    if data.startswith(b"\xff\xfe"):
        return data[2:].decode("utf-16-le", errors="replace")
    if cmap:
        cmap_dec = _decode_cmap_bytes(data, cmap)
        if cmap_dec is not None:
            return cmap_dec
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return data.decode("latin-1", errors="replace")


def _decode_hex_string(hex_bytes: bytes, cmap: dict[int, str] | None = None) -> str:
    cleaned = re.sub(rb"\s+", b"", hex_bytes)
    if len(cleaned) % 2 == 1:
        cleaned += b"0"
    try:
        raw = bytes.fromhex(cleaned.decode("ascii"))
    except ValueError:
        return ""
    if raw.startswith(b"\xfe\xff"):
        return raw[2:].decode("utf-16-be", errors="replace")
    if cmap:
        cmap_dec = _decode_cmap_bytes(raw, cmap)
        if cmap_dec is not None:
            return cmap_dec
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("latin-1", errors="replace")


def _parse_tounicode_cmap(stream_bytes: bytes) -> dict[int, str]:
    cmap: dict[int, str] = {}
    text = stream_bytes.decode("latin-1", errors="replace")
    for block in re.findall(r"beginbfchar\s*(.*?)\s*endbfchar", text, re.S):
        for src_h, dst_h in re.findall(r"<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", block):
            src_code = int(src_h, 16)
            dst_raw = bytes.fromhex(dst_h if len(dst_h) % 2 == 0 else "0" + dst_h)
            cmap[src_code] = dst_raw.decode("utf-16-be", errors="replace")
    for block in re.findall(r"beginbfrange\s*(.*?)\s*endbfrange", text, re.S):
        for line in block.splitlines():
            m_arr = re.match(r"\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*\[(.*)\]", line.strip())
            if m_arr:
                start = int(m_arr.group(1), 16)
                end = int(m_arr.group(2), 16)
                items = re.findall(r"<([0-9A-Fa-f]+)>", m_arr.group(3))
                for offset, item_h in enumerate(items):
                    if start + offset <= end:
                        dst_raw = bytes.fromhex(item_h if len(item_h) % 2 == 0 else "0" + item_h)
                        cmap[start + offset] = dst_raw.decode("utf-16-be", errors="replace")
                continue
            m_rng = re.match(r"\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>\s*<([0-9A-Fa-f]+)>", line.strip())
            if m_rng:
                start = int(m_rng.group(1), 16)
                end = int(m_rng.group(2), 16)
                dst_start = int(m_rng.group(3), 16)
                for offset in range(max(0, min(end - start + 1, 65536))):
                    code_val = dst_start + offset
                    cmap[start + offset] = chr(code_val) if code_val <= 0x10FFFF else ""
    return cmap


def _extract_content_stream_text(
    stream_bytes: bytes,
    cmap: dict[int, str] | None = None,
    font_cmaps: dict[bytes, dict[int, str]] | None = None,
) -> str:
    chunks: list[str] = []
    # Also handle /ActualText <FEFF...>
    for m_act in re.finditer(rb"/ActualText\s*<([0-9A-Fa-f\s]+)>", stream_bytes):
        decoded = _decode_hex_string(m_act.group(1), None)
        if decoded:
            chunks.append(decoded)
    # Walk Tj / TJ operators while tracking /FontName <size> Tf switches
    current_cmap = cmap
    tf_pat = re.compile(rb"^/([A-Za-z0-9_.-]+)\s+[+-]?(?:\d+\.?\d*|\.\d+)\s+Tf(?![A-Za-z0-9_])")
    in_array = False
    array_parts: list[str] = []
    i = 0
    n = len(stream_bytes)
    while i < n:
        ch = stream_bytes[i]
        if ch == ord("/"):
            m_tf = tf_pat.match(stream_bytes[i:i + 96])
            if m_tf:
                fname = b"/" + m_tf.group(1)
                if font_cmaps and fname in font_cmaps:
                    current_cmap = font_cmaps[fname]
                elif cmap is not None:
                    current_cmap = cmap
                i += m_tf.end()
                continue
        if ch == ord("["):
            if in_array and array_parts:
                chunks.append("".join(array_parts))
                array_parts = []
            in_array = True
            i += 1
            continue
        if ch == ord("]") and in_array:
            if array_parts:
                chunks.append("".join(array_parts))
                array_parts = []
            in_array = False
            i += 1
            continue
        if ch == ord("("):
            # Read balanced PDF literal string
            depth = 1
            j = i + 1
            while j < n and depth > 0:
                if stream_bytes[j] == 0x5C:  # '\'
                    j += 2
                    continue
                if stream_bytes[j] == ord("("):
                    depth += 1
                elif stream_bytes[j] == ord(")"):
                    depth -= 1
                j += 1
            lit = _decode_pdf_literal(stream_bytes[i + 1:max(i + 1, j - 1)], cmap=current_cmap)
            if lit:
                if in_array:
                    array_parts.append(lit)
                else:
                    chunks.append(lit)
            i = j
            continue
        elif ch == ord("<") and (i + 1 >= n or stream_bytes[i + 1] != ord("<")):
            j = stream_bytes.find(b">", i + 1)
            if j != -1:
                hex_part = stream_bytes[i + 1:j]
                if re.fullmatch(rb"[0-9A-Fa-f\s]+", hex_part):
                    dec = _decode_hex_string(hex_part, current_cmap)
                    if dec:
                        if in_array:
                            array_parts.append(dec)
                        else:
                            chunks.append(dec)
                i = j + 1
                continue
        i += 1
    if array_parts:
        chunks.append("".join(array_parts))
    return "\n".join(chunks)


def _extract_balanced_dict(data: bytes, start_pos: int) -> bytes | None:
    """Extract balanced << ... >> dictionary starting at or after start_pos."""
    idx = data.find(b"<<", start_pos)
    if idx == -1:
        return None
    depth = 0
    i = idx
    n = len(data)
    while i < n - 1:
        two = data[i:i + 2]
        if two == b"<<":
            depth += 1
            i += 2
            continue
        if two == b">>":
            depth -= 1
            i += 2
            if depth == 0:
                return data[idx:i]
            continue
        i += 1
    return data[idx:]


def _resolve_page_font_cmaps(
    pid: int,
    objects: dict[int, bytes],
    font_obj_to_cmap: dict[int, dict[int, str]],
) -> dict[bytes, dict[int, str]]:
    """Resolve /Resources -> /Font -> /Fx font_oid 0 R for a page (with /Parent inheritance)."""
    page_cmaps: dict[bytes, dict[int, str]] = {}
    cur_id: int | None = pid
    seen: set[int] = set()
    res_bytes: bytes | None = None

    while cur_id is not None and cur_id not in seen and len(seen) < 16:
        seen.add(cur_id)
        body = objects.get(cur_id, b"")
        m_res_ref = re.search(rb"/Resources\s+(\d+)\s+\d+\s+R", body)
        if m_res_ref:
            res_bytes = objects.get(int(m_res_ref.group(1)), b"")
            break
        m_res_inl = re.search(rb"/Resources\s*<<", body)
        if m_res_inl:
            res_bytes = _extract_balanced_dict(body, m_res_inl.start())
            break
        m_par = re.search(rb"/Parent\s+(\d+)\s+\d+\s+R", body)
        cur_id = int(m_par.group(1)) if m_par else None

    if not res_bytes:
        return page_cmaps

    font_dict_bytes: bytes | None = None
    m_font_ref = re.search(rb"/Font\s+(\d+)\s+\d+\s+R", res_bytes)
    if m_font_ref:
        font_dict_bytes = objects.get(int(m_font_ref.group(1)), b"")
    else:
        m_font_inl = re.search(rb"/Font\s*<<", res_bytes)
        if m_font_inl:
            font_dict_bytes = _extract_balanced_dict(res_bytes, m_font_inl.start())

    if not font_dict_bytes:
        return page_cmaps

    for fname, foid_b in re.findall(rb"/([A-Za-z0-9_.-]+)\s+(\d+)\s+\d+\s+R", font_dict_bytes):
        foid = int(foid_b)
        if foid in font_obj_to_cmap:
            page_cmaps[b"/" + fname] = font_obj_to_cmap[foid]
    return page_cmaps


def _scan_pdf_literal_titles(body: bytes) -> list[str]:
    """Scan all /Title (...) literals using balanced-paren + escape awareness."""
    titles: list[str] = []
    n = len(body)
    for m in re.finditer(rb"/Title\s*\(", body):
        depth = 1
        j = m.end()
        while j < n and depth > 0:
            if body[j] == 0x5C:  # '\'
                j += 2
                continue
            if body[j] == ord("("):
                depth += 1
            elif body[j] == ord(")"):
                depth -= 1
            j += 1
        if depth == 0:
            raw_lit = body[m.end():j - 1]
            t = _decode_pdf_literal(raw_lit)
            if t:
                titles.append(t)
    return titles


def _pure_python_inspect_pdf(pdf_path: Path) -> dict[str, Any]:
    data = pdf_path.read_bytes()
    errors: list[str] = []
    if len(data) == 0:
        return {
            "valid_pdf": False,
            "page_count": 0,
            "pages": 0,
            "pages_text": [],
            "page_texts": [],
            "full_text": "",
            "outlines_text": "",
            "has_text_streams": False,
            "backend": "pure_python",
            "errors": ["Empty PDF file"],
        }
    if not data.startswith(b"%PDF-1.") and not data.startswith(b"%PDF-2."):
        errors.append("Missing %PDF- header")
    if b"%%EOF" not in data[-4096:]:
        errors.append("Missing %%EOF trailer")
    if errors:
        return {
            "valid_pdf": False,
            "page_count": 0,
            "pages": 0,
            "pages_text": [],
            "page_texts": [],
            "full_text": "",
            "outlines_text": "",
            "has_text_streams": False,
            "backend": "pure_python",
            "errors": errors,
        }

    # Parse all indirect objects and decompress streams
    objects: dict[int, bytes] = {}
    streams: dict[int, bytes] = {}
    obj_pat = re.compile(rb"(\d+)\s+\d+\s+obj\b(.*?)\bendobj\b", re.S)
    for m in obj_pat.finditer(data):
        oid = int(m.group(1))
        body = m.group(2)
        objects[oid] = body
        sm = re.search(rb"\bstream\r?\n(.*?)\r?\n?endstream\b", body, re.S)
        if sm:
            raw_s = sm.group(1)
            if b"/FlateDecode" in body or b"/Fl" in body:
                try:
                    raw_s = zlib.decompress(raw_s)
                except zlib.error:
                    try:
                        raw_s = zlib.decompress(raw_s.rstrip(b"\r\n"))
                    except zlib.error:
                        pass
            streams[oid] = raw_s

    # Expand /ObjStm compressed object streams (PDF 1.5+)
    for oid, body in list(objects.items()):
        if b"/ObjStm" in body and oid in streams:
            stm = streams[oid]
            m_first = re.search(rb"/First\s+(\d+)", body)
            m_n = re.search(rb"/N\s+(\d+)", body)
            if m_first and m_n:
                first = int(m_first.group(1))
                n_objs = int(m_n.group(1))
                header_tokens = stm[:first].decode("latin-1", errors="replace").split()
                pairs: list[tuple[int, int]] = []
                for idx in range(0, min(len(header_tokens) - 1, n_objs * 2), 2):
                    try:
                        pairs.append((int(header_tokens[idx]), int(header_tokens[idx + 1])))
                    except ValueError:
                        break
                for k, (sub_oid, off) in enumerate(pairs):
                    start = first + off
                    end = first + pairs[k + 1][1] if k + 1 < len(pairs) else len(stm)
                    objects[sub_oid] = stm[start:end]

    # Parse ToUnicode CMap streams per object ID and bind to Font objects
    cmaps_by_oid: dict[int, dict[int, str]] = {}
    global_cmap: dict[int, str] = {}
    for oid, stm in streams.items():
        if b"begincmap" in stm or b"beginbfchar" in stm or b"beginbfrange" in stm:
            parsed = _parse_tounicode_cmap(stm)
            cmaps_by_oid[oid] = parsed
            global_cmap.update(parsed)

    font_obj_to_cmap: dict[int, dict[int, str]] = {}
    for oid, body in objects.items():
        m_tu = re.search(rb"/ToUnicode\s+(\d+)\s+\d+\s+R", body)
        if m_tu:
            tu_oid = int(m_tu.group(1))
            if tu_oid in cmaps_by_oid:
                font_obj_to_cmap[oid] = cmaps_by_oid[tu_oid]

    # Identify /Type /Pages count and /Type /Page leaf objects
    pages_counts: list[int] = []
    leaf_pages: list[tuple[int, bytes]] = []
    for oid, body in sorted(objects.items()):
        if re.search(rb"/Type\s*/Pages(?![A-Za-z0-9_])", body):
            mc = re.search(rb"/Count\s+(\d+)", body)
            if mc:
                pages_counts.append(int(mc.group(1)))
        elif re.search(rb"/Type\s*/Page(?![A-Za-z0-9_s])", body):
            leaf_pages.append((oid, body))

    # Respect /Kids order from root /Pages if available
    ordered_leaf_ids: list[int] = []
    pages_dict = {
        oid: body for oid, body in objects.items()
        if re.search(rb"/Type\s*/Pages(?![A-Za-z0-9_])", body)
    }
    root_pages_ids = [oid for oid, body in pages_dict.items() if b"/Parent" not in body]
    if root_pages_ids:
        visited: set[int] = set()
        def _walk_pages(pid: int) -> None:
            if pid in visited or pid not in objects:
                return
            visited.add(pid)
            body = objects[pid]
            if re.search(rb"/Type\s*/Pages(?![A-Za-z0-9_])", body):
                mk = re.search(rb"/Kids\s*\[(.*?)\]", body, re.S)
                if mk:
                    for kid in re.findall(rb"(\d+)\s+\d+\s+R", mk.group(1)):
                        _walk_pages(int(kid))
            elif re.search(rb"/Type\s*/Page(?![A-Za-z0-9_s])", body):
                ordered_leaf_ids.append(pid)
        _walk_pages(root_pages_ids[0])

    if not ordered_leaf_ids:
        ordered_leaf_ids = [oid for oid, _ in leaf_pages]

    pages_text: list[str] = []
    has_text_streams = False
    for pid in ordered_leaf_ids:
        body = objects.get(pid, b"")
        content_ids: list[int] = []
        m_arr = re.search(rb"/Contents\s*\[(.*?)\]", body, re.S)
        if m_arr:
            content_ids = [int(x) for x in re.findall(rb"(\d+)\s+\d+\s+R", m_arr.group(1))]
        else:
            m_single = re.search(rb"/Contents\s+(\d+)\s+\d+\s+R", body)
            if m_single:
                content_ids = [int(m_single.group(1))]
        page_font_cmaps = _resolve_page_font_cmaps(pid, objects, font_obj_to_cmap)
        fallback_cmap: dict[int, str] | None = None
        if len(page_font_cmaps) == 1:
            fallback_cmap = next(iter(page_font_cmaps.values()))
        elif not page_font_cmaps:
            fallback_cmap = global_cmap
        page_chunks = []
        for cid in content_ids:
            if cid in streams:
                stm_b = streams[cid]
                if b"BT" in stm_b or b"Tj" in stm_b or b"TJ" in stm_b or b"/ActualText" in stm_b:
                    has_text_streams = True
                page_chunks.append(_extract_content_stream_text(stm_b, fallback_cmap, page_font_cmaps))
        pages_text.append("\n".join(c for c in page_chunks if c))

    # Extract /Outlines /Title text (hex + balanced-paren literal)
    outline_titles: list[str] = []
    for oid, body in objects.items():
        for m_title_hex in re.finditer(rb"/Title\s*<([0-9A-Fa-f\s]+)>", body):
            t = _decode_hex_string(m_title_hex.group(1), None)
            if t:
                outline_titles.append(t)
        outline_titles.extend(_scan_pdf_literal_titles(body))

    page_count = max(pages_counts) if pages_counts else len(ordered_leaf_ids)
    if len(ordered_leaf_ids) > 0 and page_count == 0:
        page_count = len(ordered_leaf_ids)
    outlines_text = "\n".join(outline_titles)
    full_text = "\n".join(pages_text + ([outlines_text] if outlines_text else []))
    if len(full_text.strip()) > 0:
        has_text_streams = True

    return {
        "valid_pdf": page_count > 0,
        "page_count": page_count,
        "pages": page_count,
        "pages_text": pages_text,
        "page_texts": pages_text,
        "full_text": full_text,
        "outlines_text": outlines_text,
        "has_text_streams": has_text_streams,
        "backend": "pure_python",
        "errors": [] if page_count > 0 else ["No pages found in PDF"],
    }


_PDF_SUBPROC_SCRIPT = r"""
import json, sys
try:
    import pypdf
except ImportError:
    print(json.dumps({"status": "no_pypdf"}))
    raise SystemExit(0)
try:
    reader = pypdf.PdfReader(sys.argv[1])
    pages_text = [p.extract_text() or "" for p in reader.pages]
    outline_titles = []
    try:
        def _walk(items):
            for it in items:
                if isinstance(it, list):
                    _walk(it)
                elif hasattr(it, "title") and it.title:
                    outline_titles.append(str(it.title))
        if getattr(reader, "outline", None):
            _walk(reader.outline)
    except Exception:
        pass
    print(json.dumps({
        "status": "ok",
        "page_count": len(reader.pages),
        "pages_text": pages_text,
        "outlines_text": "\n".join(outline_titles),
    }, ensure_ascii=False))
except Exception as exc:
    print(json.dumps({"status": "pdf_error", "error": str(exc)}, ensure_ascii=False))
"""


def _inspect_pdf_via_pdf_venv(pdf_path: Path) -> dict[str, Any] | None:
    import subprocess

    pdf_py = Path(os.environ.get("F4_PDF_PYTHON", r"W:\RL asset\.venv\Scripts\python.exe"))
    if not pdf_py.exists():
        return None
    ctx = get_context()
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["TMP"] = str(ctx.temp_root)
    env["TEMP"] = str(ctx.temp_root)
    try:
        proc = subprocess.run(
            [str(pdf_py), "-c", _PDF_SUBPROC_SCRIPT, str(pdf_path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
    except (json.JSONDecodeError, ValueError):
        return None
    status = payload.get("status")
    if status == "no_pypdf":
        return None
    if status == "pdf_error":
        return {
            "valid_pdf": False,
            "page_count": 0,
            "pages": 0,
            "pages_text": [],
            "page_texts": [],
            "full_text": "",
            "outlines_text": "",
            "has_text_streams": False,
            "backend": "pypdf_subprocess",
            "errors": [f"pypdf failed: {payload.get('error', 'unknown error')}"],
        }
    if status == "ok":
        pages_text = list(payload.get("pages_text", []))
        outlines_text = str(payload.get("outlines_text", ""))
        n_pages = int(payload.get("page_count", len(pages_text)))
        return {
            "valid_pdf": n_pages > 0,
            "page_count": n_pages,
            "pages": n_pages,
            "pages_text": pages_text,
            "page_texts": pages_text,
            "full_text": "\n".join(pages_text + ([outlines_text] if outlines_text else [])),
            "outlines_text": outlines_text,
            "has_text_streams": True,
            "backend": "pypdf_subprocess",
            "errors": [],
        }
    return None


def _try_pdfinfo_page_count(pdf_path: Path) -> int | None:
    import subprocess
    exe = shutil.which("pdfinfo") or shutil.which("pdfinfo.exe")
    if not exe:
        return None
    try:
        proc = subprocess.run([exe, str(pdf_path)], capture_output=True, text=True, timeout=10)
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    m = re.search(r"^Pages:\s*(\d+)", proc.stdout, re.M)
    return int(m.group(1)) if m else None


def inspect_pdf(pdf_path: Path) -> dict[str, Any]:
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        return {
            "valid_pdf": False,
            "page_count": 0,
            "pages": 0,
            "pages_text": [],
            "page_texts": [],
            "full_text": "",
            "outlines_text": "",
            "backend": "none",
            "errors": [f"PDF not found: {pdf_path}"],
        }
    if pdf_path.stat().st_size == 0:
        return {
            "valid_pdf": False,
            "page_count": 0,
            "pages": 0,
            "pages_text": [],
            "page_texts": [],
            "full_text": "",
            "outlines_text": "",
            "backend": "none",
            "errors": ["Empty PDF file (0 bytes)"],
        }

    # Priority 1: pypdf
    try:
        import pypdf
        reader = pypdf.PdfReader(str(pdf_path))
        pages_text = [p.extract_text() or "" for p in reader.pages]
        outline_titles: list[str] = []
        try:
            def _walk_outline(items):
                for it in items:
                    if isinstance(it, list):
                        _walk_outline(it)
                    elif hasattr(it, "title") and it.title:
                        outline_titles.append(str(it.title))
            if getattr(reader, "outline", None):
                _walk_outline(reader.outline)
        except Exception:
            pass
        outlines_text = "\n".join(outline_titles)
        return {
            "valid_pdf": len(reader.pages) > 0,
            "page_count": len(reader.pages),
            "pages": len(reader.pages),
            "pages_text": pages_text,
            "page_texts": pages_text,
            "full_text": "\n".join(pages_text + ([outlines_text] if outlines_text else [])),
            "outlines_text": outlines_text,
            "backend": "pypdf",
            "errors": [],
        }
    except ImportError:
        pass
    except Exception as exc:
        return {
            "valid_pdf": False,
            "page_count": 0,
            "pages": 0,
            "pages_text": [],
            "page_texts": [],
            "full_text": "",
            "outlines_text": "",
            "backend": "pypdf",
            "errors": [f"pypdf failed: {exc}"],
        }

    # Priority 2: PyMuPDF (fitz)
    try:
        import fitz
        with fitz.open(str(pdf_path)) as doc:
            pages_text = [page.get_text() or "" for page in doc]
            toc = doc.get_toc() or []
            outlines_text = "\n".join(str(item[1]) for item in toc if len(item) > 1)
            return {
                "valid_pdf": doc.page_count > 0,
                "page_count": doc.page_count,
                "pages": doc.page_count,
                "pages_text": pages_text,
                "page_texts": pages_text,
                "full_text": "\n".join(pages_text + ([outlines_text] if outlines_text else [])),
                "outlines_text": outlines_text,
                "backend": "fitz",
                "errors": [],
            }
    except ImportError:
        pass
    except Exception as exc:
        return {
            "valid_pdf": False,
            "page_count": 0,
            "pages": 0,
            "pages_text": [],
            "page_texts": [],
            "full_text": "",
            "outlines_text": "",
            "backend": "fitz",
            "errors": [f"fitz failed: {exc}"],
        }

    # Priority 3: W:\RL asset\.venv pypdf subprocess (clean one-shot)
    subproc_res = _inspect_pdf_via_pdf_venv(pdf_path)
    if subproc_res is not None:
        return subproc_res

    # Priority 4: Pure-Python parser (+ optional pdfinfo sanity check ONLY if rc == 0)
    res = _pure_python_inspect_pdf(pdf_path)
    pdfinfo_pages = _try_pdfinfo_page_count(pdf_path)
    if pdfinfo_pages is not None and res["valid_pdf"]:
        res["pdfinfo_pages"] = pdfinfo_pages
    return res


def build_mock_pdf(
    path: Path,
    num_pages: int,
    page_texts: list[str] | None = None,
    outlines: list[str] | None = None,
    use_objstm: bool = False,
    omit_eof: bool = False,
) -> Path:
    """Build a standards-compliant PDF 1.4 (or 1.5 with /ObjStm + FlateDecode)
    with a /ToUnicode CMap so both pypdf/fitz and pure-Python parsers extract CJK + ASCII text.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    texts = list(page_texts or [])
    while len(texts) < num_pages:
        texts.append(f"Page {len(texts) + 1}")
    texts = texts[:num_pages]

    # Build shared Unicode glyph table mapping each distinct char to 2-byte glyph ID >= 1
    char_to_gid: dict[str, int] = {}
    for t in texts:
        for ch in t:
            if ch not in char_to_gid and ch not in ("\r", "\n"):
                char_to_gid[ch] = len(char_to_gid) + 1
    if not char_to_gid:
        char_to_gid[" "] = 1

    bfchar_lines = []
    for ch, gid in char_to_gid.items():
        u_hex = ch.encode("utf-16-be").hex().upper()
        bfchar_lines.append(f"<{gid:04X}> <{u_hex}>")

    # Split into chunks of <= 100 entries per PDF CMap spec
    cmap_sections = []
    for start in range(0, len(bfchar_lines), 100):
        chunk = bfchar_lines[start:start + 100]
        cmap_sections.append(f"{len(chunk)} beginbfchar\n" + "\n".join(chunk) + "\nendbfchar")

    cmap_str = (
        "/CIDInit /ProcSet findresource begin\n"
        "12 dict begin\n"
        "begincmap\n"
        "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n"
        "/CMapName /Adobe-Identity-UCS def\n"
        "/CMapType 2 def\n"
        "1 begincodespacerange\n<0000> <FFFF>\nendcodespacerange\n"
        + "\n".join(cmap_sections)
        + "\nendcmap\nCMapName currentdict /CMap defineresource pop\nend\nend\n"
    ).encode("ascii")

    # Object numbering:
    # 1: Catalog
    # 2: Pages
    # 3: Font (Type0 + Identity-H)
    # 4: Descendant CIDFont
    # 5: ToUnicode CMap stream
    # 6..6+num_pages-1: Page objects (if not in ObjStm)
    # 6+num_pages..: Content streams (+ optional Outlines)
    page_oids = [6 + i for i in range(num_pages)]
    content_oids = [6 + num_pages + i for i in range(num_pages)]
    next_oid = 6 + 2 * num_pages

    outline_root_oid: int | None = None
    outline_item_oids: list[int] = []
    if outlines:
        outline_root_oid = next_oid
        next_oid += 1
        outline_item_oids = [next_oid + i for i in range(len(outlines))]
        next_oid += len(outlines)

    raw_objs: dict[int, bytes] = {}
    catalog_extra = f" /Outlines {outline_root_oid} 0 R" if outline_root_oid else ""
    raw_objs[1] = f"<< /Type /Catalog /Pages 2 0 R{catalog_extra} >>".encode("ascii")
    kids_str = " ".join(f"{pid} 0 R" for pid in page_oids)
    raw_objs[2] = f"<< /Type /Pages /Kids [{kids_str}] /Count {num_pages} >>".encode("ascii")
    raw_objs[3] = (
        b"<< /Type /Font /Subtype /Type0 /BaseFont /MockCJK-Identity-H "
        b"/Encoding /Identity-H /DescendantFonts [4 0 R] /ToUnicode 5 0 R >>"
    )
    raw_objs[4] = (
        b"<< /Type /Font /Subtype /CIDFontType2 /BaseFont /MockCJK "
        b"/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >> /DW 1000 >>"
    )
    cmap_comp = zlib.compress(cmap_str)
    raw_objs[5] = (
        f"<< /Length {len(cmap_comp)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
        + cmap_comp
        + b"\nendstream"
    )

    compressed_subobjs: dict[int, bytes] = {}
    for idx, text in enumerate(texts):
        pid = page_oids[idx]
        cid = content_oids[idx]
        page_dict = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 595 842] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {cid} 0 R >>"
        ).encode("ascii")
        if use_objstm:
            compressed_subobjs[pid] = page_dict
        else:
            raw_objs[pid] = page_dict

        lines_ops = [b"BT", b"/F1 11 Tf", b"50 780 Td"]
        for li, line in enumerate(text.splitlines() or [""]):
            hex_glyphs = "".join(f"{char_to_gid.get(ch, 1):04X}" for ch in line)
            if li > 0:
                lines_ops.append(b"0 -14 Td")
            lines_ops.append(f"<{hex_glyphs}> Tj".encode("ascii"))
        lines_ops.append(b"ET")
        c_raw = b"\n".join(lines_ops)
        c_comp = zlib.compress(c_raw)
        raw_objs[cid] = (
            f"<< /Length {len(c_comp)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
            + c_comp
            + b"\nendstream"
        )

    if outline_root_oid and outlines:
        first_id = outline_item_oids[0]
        last_id = outline_item_oids[-1]
        raw_objs[outline_root_oid] = (
            f"<< /Type /Outlines /First {first_id} 0 R /Last {last_id} 0 R /Count {len(outlines)} >>"
        ).encode("ascii")
        for oi, title in enumerate(outlines):
            oid = outline_item_oids[oi]
            prev_s = f" /Prev {outline_item_oids[oi - 1]} 0 R" if oi > 0 else ""
            next_s = f" /Next {outline_item_oids[oi + 1]} 0 R" if oi + 1 < len(outlines) else ""
            title_hex = "FEFF" + title.encode("utf-16-be").hex().upper()
            raw_objs[oid] = (
                f"<< /Title <{title_hex}> /Parent {outline_root_oid} 0 R{prev_s}{next_s} >>"
            ).encode("ascii")

    if use_objstm and compressed_subobjs:
        objstm_oid = next_oid
        next_oid += 1
        header_parts: list[str] = []
        body_parts: list[bytes] = []
        offset = 0
        for sub_oid in sorted(compressed_subobjs):
            sub_body = compressed_subobjs[sub_oid]
            header_parts.append(f"{sub_oid} {offset}")
            body_parts.append(sub_body + b"\n")
            offset += len(sub_body) + 1
        header_bytes = (" ".join(header_parts) + "\n").encode("ascii")
        stm_raw = header_bytes + b"".join(body_parts)
        stm_comp = zlib.compress(stm_raw)
        raw_objs[objstm_oid] = (
            f"<< /Type /ObjStm /N {len(compressed_subobjs)} /First {len(header_bytes)} "
            f"/Length {len(stm_comp)} /Filter /FlateDecode >>\nstream\n".encode("ascii")
            + stm_comp
            + b"\nendstream"
        )

    buf = io.BytesIO()
    buf.write(b"%PDF-1.5\n%\xe2\xe3\xcf\xd3\n" if use_objstm else b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    offsets: dict[int, int] = {}
    for oid in sorted(raw_objs):
        offsets[oid] = buf.tell()
        buf.write(f"{oid} 0 obj\n".encode("ascii"))
        buf.write(raw_objs[oid])
        buf.write(b"\nendobj\n")

    max_oid = max(max(raw_objs.keys(), default=0), max(compressed_subobjs.keys(), default=0))
    xref_pos = buf.tell()
    buf.write(f"xref\n0 {max_oid + 1}\n".encode("ascii"))
    buf.write(b"0000000000 65535 f \n")
    for oid in range(1, max_oid + 1):
        if oid in offsets:
            buf.write(f"{offsets[oid]:010d} 00000 n \n".encode("ascii"))
        else:
            buf.write(b"0000000000 00000 f \n")
    buf.write(
        f"trailer\n<< /Size {max_oid + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n".encode("ascii")
    )
    if not omit_eof:
        buf.write(b"%%EOF\n")
    path.write_bytes(buf.getvalue())
    return path


# ---------------------------------------------------------------------------
# Module-Scoped AST + Regex Anti-Leakage Scanner (Tier 3 Defence Layer 1)
# ---------------------------------------------------------------------------

_STAGE_43_SET = frozenset(STAGE_43_COLS)
_STAGE_42_SET = frozenset(STAGE_42_NO_SIGN)
_TARGET_COL = "y_total_hours"


def _resolve_static_str(node: ast.AST) -> str | None:
    """Evaluate constant string literals, static `'a' + 'b'` concats, and static f-strings."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _resolve_static_str(node.left)
        right = _resolve_static_str(node.right)
        if left is not None and right is not None:
            return left + right
        return None
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for v in node.values:
            if isinstance(v, ast.Constant) and isinstance(v.value, str):
                parts.append(v.value)
            elif isinstance(v, ast.FormattedValue) and v.format_spec is None and v.conversion == -1:
                inner = _resolve_static_str(v.value)
                if inner is None:
                    return None
                parts.append(inner)
            else:
                return None
        return "".join(parts)
    return None


def _is_pure_literal_str_expr(node: ast.AST) -> bool:
    """True iff node is purely a string literal or tuple/list/set/frozenset of string literals."""
    if _resolve_static_str(node) is not None:
        return True
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(_is_pure_literal_str_expr(elt) for elt in node.elts)
    if isinstance(node, ast.Call):
        fn = node.func
        if isinstance(fn, ast.Name) and fn.id in {"frozenset", "set", "tuple", "list"}:
            return not node.keywords and all(_is_pure_literal_str_expr(a) for a in node.args)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _is_pure_literal_str_expr(node.left) and _is_pure_literal_str_expr(node.right)
    return False


def _has_subscript_or_attr_ancestor(parents: list[ast.AST]) -> bool:
    return any(isinstance(p, (ast.Subscript, ast.Attribute)) for p in parents)


def _is_guard_context(node: ast.AST, parents: list[ast.AST]) -> bool:
    # Never treat direct attribute access (df.pack_time) as a guard context
    if isinstance(node, ast.Attribute):
        return False
    # If this string is directly subscripting something (e.g. df['pack_time'] or df[['pack_time']]),
    # it is NOT a pure guard definition unless inside assert/drop
    in_subscript = any(isinstance(p, ast.Subscript) for p in parents)
    for idx in range(len(parents) - 1, -1, -1):
        p = parents[idx]
        if isinstance(p, ast.Assert):
            return not in_subscript
        if isinstance(p, (ast.Assign, ast.AnnAssign)):
            rhs = p.value
            if rhs is not None and _is_pure_literal_str_expr(rhs):
                return True
            # Do NOT allow RHS DataFrame subscripts like `stage_cols = df[['pack_time', 'sign_time']]`
            return False
        if isinstance(p, ast.Call):
            fn = p.func
            fn_name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if fn_name in {"drop", "difference", "isdisjoint", "assert_no_stage_leakage", "assert_no_stage_features"}:
                return not in_subscript
        if isinstance(p, ast.Compare):
            if any(isinstance(op, (ast.NotIn, ast.In)) for op in p.ops) and not in_subscript:
                return True
    return False


def _is_cutoff_lt_context(parents: list[ast.AST]) -> bool:
    for p in reversed(parents):
        if isinstance(p, ast.Compare):
            if any(isinstance(op, (ast.Lt, ast.Gt)) for op in p.ops):
                dump = ast.dump(p).lower()
                if any(tok in dump for tok in ("cut", "t_cut", "cutoff")):
                    return True
        if isinstance(p, ast.Call):
            fn = p.func
            fn_name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if fn_name == "filter_train_by_cutoff":
                return True
    return False


def _is_read_columns_context(parents: list[ast.AST]) -> bool:
    in_cols_kw = False
    for p in reversed(parents):
        if isinstance(p, ast.keyword) and p.arg == "columns":
            in_cols_kw = True
        elif isinstance(p, ast.Call):
            fn = p.func
            fn_name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if in_cols_kw and any(tok in fn_name.lower() for tok in ("read", "scan", "parquet", "table")):
                return True
            if fn_name in {"read_parquet", "read_table", "scan_parquet", "read_table_auto"}:
                return True
            in_cols_kw = False
    return False


def _is_diagnostic_minmax_context(parents: list[ast.AST]) -> bool:
    for p in reversed(parents):
        if isinstance(p, ast.Call):
            fn = p.func
            fn_name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if fn_name in {"max", "min"}:
                return True
    return False


def _attach_parents(tree: ast.AST) -> dict[int, list[ast.AST]]:
    parents_map: dict[int, list[ast.AST]] = {id(tree): []}

    def _walk(node: ast.AST, stack: list[ast.AST]) -> None:
        for child in ast.iter_child_nodes(node):
            parents_map[id(child)] = stack + [node]
            _walk(child, stack + [node])

    _walk(tree, [])
    return parents_map


def _enclosing_func(parents: list[ast.AST]) -> ast.AST | None:
    for p in reversed(parents):
        if isinstance(p, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return p
    return None


def _is_cutoff_node(node: ast.AST) -> bool:
    if isinstance(node, ast.Compare):
        if any(isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)) for op in node.ops):
            dump = ast.dump(node).lower()
            if any(tok in dump for tok in ("cut", "t_cut", "cutoff", "sign_time")):
                return True
    if isinstance(node, ast.Call):
        fn = node.func
        fn_name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
        if fn_name == "filter_train_by_cutoff":
            return True
    return False


def _scope_has_cutoff_gate(scope_node: ast.AST) -> bool:
    return any(_is_cutoff_node(n) for n in ast.walk(scope_node))


def _collect_stage_var_names(tree: ast.AST) -> set[str]:
    stage_vars = {"train_stages", "train_stages_df", "stages_df", "stage_df"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            rhs_dump = ast.dump(node.value)
            if (
                "TRAIN_STAGES_PARQUET" in rhs_dump
                or "train_stages" in rhs_dump
            ) and "stage_stats" not in rhs_dump and "compute_causal_stage_stats" not in rhs_dump:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        stage_vars.add(tgt.id)
    return stage_vars


def _expr_references_stage_var(expr: ast.AST, stage_vars: set[str]) -> bool:
    dump = ast.dump(expr)
    if "stage_stats" in dump or "compute_causal_stage_stats" in dump:
        return False
    if "TRAIN_STAGES_PARQUET" in dump or "train_stages.parquet" in dump:
        return True
    for sub in ast.walk(expr):
        if isinstance(sub, ast.Name) and sub.id in stage_vars:
            return True
    return False


def _iloc_base_name(expr: ast.AST) -> str:
    cur = expr
    while isinstance(cur, ast.Subscript):
        cur = cur.value
    if isinstance(cur, ast.Name):
        return cur.id.lower()
    if isinstance(cur, ast.Attribute):
        return cur.attr.lower()
    return ast.dump(cur).lower()


def _is_engineered_matrix_name(name_lower: str) -> bool:
    if name_lower in {"x", "q", "xtr", "xval", "xtest", "xtrain", "xeval", "qtr", "qval", "qoof", "qtgt"}:
        return True
    return name_lower.startswith(("x_", "q_", "feat", "pred", "oof", "cdf", "mat", "quant", "arr", "probs"))


def _is_raw_or_stage_df_name(name_lower: str) -> bool:
    if _is_engineered_matrix_name(name_lower):
        return False
    if name_lower in {"df", "data", "raw", "core", "stages", "train", "train_df", "train_core", "train_stages", "merged"}:
        return True
    return any(tok in name_lower for tok in ("raw", "stage", "core"))


def scan_src_antileakage(src_dir: Path) -> tuple[bool, list[str]]:
    src_dir = Path(src_dir)
    if not src_dir.exists():
        return False, [f"src directory does not exist: {src_dir}"]

    py_files = sorted(src_dir.rglob("*.py"))
    scripts_dir = src_dir.parent / "scripts"
    if scripts_dir.exists():
        py_files += sorted(scripts_dir.rglob("*.py"))
    if not py_files:
        return False, [f"No .py files found in {src_dir}"]

    violations: list[str] = []
    exempt_rel_paths = {"config.py", "data_prep.py", "stage_stats.py", "cv_split.py"}

    for py_path in py_files:
        rel = (py_path.relative_to(src_dir).as_posix() if py_path.is_relative_to(src_dir)
               else "scripts/" + py_path.relative_to(scripts_dir).as_posix())
        try:
            text = py_path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            text = py_path.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(text, filename=str(py_path))
        except SyntaxError as exc:
            violations.append(f"{rel}: SyntaxError at line {exc.lineno}: {exc.msg}")
            continue

        parents_map = _attach_parents(tree)
        stage_vars = _collect_stage_var_names(tree)
        is_exempt = rel in exempt_rel_paths
        is_censoring = rel == "censoring.py"
        is_pipeline_or_feat = rel in {"features.py", "train_pipeline.py", "run_baseline.py", "scripts/run_pipeline.py"}
        is_oof_eval = rel in {"metrics.py", "bounds_analysis.py", "calibrate.py", "scripts/run_v5_ablation_and_ci.py"}

        if not is_exempt:
            for node in ast.walk(tree):
                parents = parents_map.get(id(node), [])
                # Skip child nodes of an already-folded static string expression to avoid duplicate reports
                if parents and _resolve_static_str(parents[-1]) is not None:
                    pass
                else:
                    col_val: str | None = None
                    is_attr = False
                    if isinstance(node, ast.Attribute):
                        if node.attr in _STAGE_43_SET or node.attr == _TARGET_COL:
                            col_val = node.attr
                            is_attr = True
                    else:
                        s_val = _resolve_static_str(node)
                        if s_val in _STAGE_43_SET or s_val == _TARGET_COL:
                            col_val = s_val

                    if col_val is not None:
                        enc_fn = _enclosing_func(parents)
                        # Only this metadata-to-availability helper may reconstruct a
                        # label timestamp. Other functions in the same module are scanned.
                        is_availability_helper = (
                            rel == "temporal_validation.py" and enc_fn is not None
                            and enc_fn.name == "get_label_available_time"
                            and col_val in {"sign_time", _TARGET_COL}
                        )
                        if _is_guard_context(node, parents):
                            pass
                        elif col_val in _STAGE_42_SET:
                            kind = "attribute" if is_attr else "column"
                            violations.append(
                                f"{rel}:{getattr(node, 'lineno', '?')}: forbidden stage {kind} {col_val!r}"
                            )
                        elif col_val == "sign_time":
                            if is_availability_helper:
                                allowed = True
                            elif is_censoring:
                                enc_fn = _enclosing_func(parents)
                                allowed = (
                                    _is_cutoff_lt_context(parents)
                                    or _is_read_columns_context(parents)
                                    or (enc_fn is not None and _scope_has_cutoff_gate(enc_fn))
                                )
                            elif is_pipeline_or_feat:
                                allowed = (
                                    _is_cutoff_lt_context(parents)
                                    or _is_read_columns_context(parents)
                                    or _is_diagnostic_minmax_context(parents)
                                )
                            else:
                                allowed = False
                            if not allowed:
                                kind = "attribute" if is_attr else "column"
                                violations.append(
                                    f"{rel}:{getattr(node, 'lineno', '?')}: forbidden sign_time {kind} outside allowed cutoff/read context"
                                )
                        elif col_val == _TARGET_COL:
                            # Allowed in metrics/bounds_analysis/calibrate (OOF eval), censoring, and features/pipelines
                            if not (is_oof_eval or is_pipeline_or_feat or is_censoring or is_availability_helper):
                                kind = "attribute" if is_attr else "column"
                                violations.append(
                                    f"{rel}:{getattr(node, 'lineno', '?')}: forbidden target {kind} {_TARGET_COL!r}"
                                )

                if isinstance(node, ast.Subscript):
                    # Detect raw/stage df.iloc[:, 23:66] or df.iloc[:, 24], excluding engineered X/Q matrices
                    val = node.value
                    if isinstance(val, ast.Attribute) and val.attr == "iloc":
                        base_name = _iloc_base_name(val.value)
                        if _is_raw_or_stage_df_name(base_name):
                            sl = node.slice
                            if isinstance(sl, ast.Tuple) and len(sl.elts) >= 2:
                                col_sl = sl.elts[1]
                                if isinstance(col_sl, ast.Slice) and isinstance(col_sl.lower, ast.Constant):
                                    if isinstance(col_sl.lower.value, int) and col_sl.lower.value >= 23:
                                        violations.append(
                                            f"{rel}:{getattr(node, 'lineno', '?')}: suspicious iloc stage slice >= 23 on {base_name}"
                                        )
                                elif isinstance(col_sl, ast.Constant) and isinstance(col_sl.value, int) and col_sl.value >= 23:
                                    violations.append(
                                        f"{rel}:{getattr(node, 'lineno', '?')}: suspicious iloc stage index {col_sl.value} on {base_name}"
                                    )

                if isinstance(node, ast.Call):
                    fn = node.func
                    fn_name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                    if fn_name in {"merge", "join"}:
                        merges_pkg = any(
                            kw.arg in {"on", "left_on", "right_on"} and "pkg_no" in ast.dump(kw.value)
                            for kw in node.keywords
                        ) or any("pkg_no" in ast.dump(arg) for arg in node.args)
                        if merges_pkg:
                            operands: list[ast.AST] = list(node.args) + [
                                kw.value for kw in node.keywords if kw.arg in {"left", "right", "other"}
                            ]
                            if isinstance(fn, ast.Attribute):
                                operands.append(fn.value)
                            if any(_expr_references_stage_var(op, stage_vars) for op in operands):
                                violations.append(
                                    f"{rel}:{getattr(node, 'lineno', '?')}: {rel} merges/joins train_stages on pkg_no"
                                )

        if py_path.name == "stage_stats.py":
            has_cutoff_cmp = False
            has_groupby = False
            for node in ast.walk(tree):
                if _is_cutoff_node(node):
                    has_cutoff_cmp = True
                if isinstance(node, ast.Call):
                    fn = node.func
                    fn_name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
                    if fn_name in {"groupby", "group_by", "agg", "aggregate"}:
                        has_groupby = True
                    if fn_name in {"merge", "join"}:
                        merges_pkg = any(
                            kw.arg in {"on", "left_on", "right_on"} and "pkg_no" in ast.dump(kw.value)
                            for kw in node.keywords
                        ) or any("pkg_no" in ast.dump(arg) for arg in node.args)
                        if merges_pkg:
                            parents = parents_map.get(id(node), [])
                            enc_scope = _enclosing_func(parents) or tree
                            in_return = any(isinstance(p, ast.Return) for p in parents)
                            call_line = getattr(node, "lineno", 0)
                            cutoff_lines = [
                                getattr(n, "lineno", 10**9)
                                for n in ast.walk(enc_scope)
                                if _is_cutoff_node(n)
                            ]
                            groupby_lines = [
                                getattr(n, "lineno", -1)
                                for n in ast.walk(enc_scope)
                                if isinstance(n, ast.Call)
                                and (
                                    (n.func.attr if isinstance(n.func, ast.Attribute) else (n.func.id if isinstance(n.func, ast.Name) else ""))
                                    in {"groupby", "group_by", "agg", "aggregate"}
                                )
                            ]
                            has_prior_cutoff = any(ln < call_line for ln in cutoff_lines)
                            has_post_groupby = any(ln >= call_line for ln in groupby_lines)
                            if in_return or not (has_prior_cutoff and has_post_groupby):
                                violations.append(
                                    f"{rel}:{getattr(node, 'lineno', '?')}: stage_stats pkg_no merge/join must occur strictly after < t_cut filter and before groupby/agg"
                                )
            if not has_cutoff_cmp:
                violations.append(f"{rel}: missing temporal cutoff comparison (< t_cut)")
            if not has_groupby:
                violations.append(f"{rel}: missing groupby/aggregation over historical stats")

    return len(violations) == 0, violations


# ---------------------------------------------------------------------------
# Synthetic Data & Preflight Mock Workspace Generator
# ---------------------------------------------------------------------------

def generate_synthetic_raw_frames(
    n_train: int = 2400,
    n_test: int = 400,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Generate realistic synthetic train_core (25 cols), train_stages (46 cols),
    and test (23 cols) reproducing F4.zip quirks:
    - All 8 carriers in realistic proportions
    - 2026-08-31 ~50% volume drop & lower mean
    - ~33% stage < issue_time recording inversions (-2s and -5d)
    - 11 all-null stage columns
    - Last-7-day right censoring across sign_time cutoff boundaries
    - Unseen test codes: CH_0051 (LSP_0001), CH_0032 (LSP_0005), unseen cities & postcodes
    """
    rng = np.random.default_rng(seed)

    carrier_probs = np.array([0.025, 0.18, 0.09, 0.03, 0.015, 0.46, 0.18, 0.02])
    carrier_probs /= carrier_probs.sum()
    carrier_base_hours = {
        "LSP_0001": 128.0,
        "LSP_0002": 165.0,
        "LSP_0003": 152.0,
        "LSP_0004": 235.0,  # volatile heavy tail
        "LSP_0005": 144.0,
        "LSP_0006": 175.0,
        "LSP_0007": 160.0,
        "LSP_0008": 190.0,  # small sample
    }
    carrier_scale_hours = {
        "LSP_0001": 24.0,
        "LSP_0002": 32.0,
        "LSP_0003": 28.0,
        "LSP_0004": 85.0,
        "LSP_0005": 30.0,
        "LSP_0006": 34.0,
        "LSP_0007": 30.0,
        "LSP_0008": 45.0,
    }

    def _build_shared(n: int, start_date: str, end_date: str, is_test: bool) -> pd.DataFrame:
        t0 = pd.Timestamp(start_date)
        t1 = pd.Timestamp(end_date)
        span_sec = int((t1 - t0).total_seconds())
        # Inject 2026-08-31 afternoon volume drop in train
        secs = rng.integers(0, span_sec, size=n)
        pay_times = pd.to_datetime([t0 + pd.Timedelta(seconds=int(s)) for s in secs])
        if not is_test:
            # Ensure plenty of rows on 2026-08-31 morning and sparse afternoon
            aug31_mask = (pay_times >= pd.Timestamp("2026-08-31")) & (pay_times < pd.Timestamp("2026-09-01"))
            idx_aug31 = np.where(aug31_mask)[0]
            if len(idx_aug31) > 8:
                keep_n = max(4, len(idx_aug31) // 2)
                for idx in idx_aug31[keep_n:]:
                    pay_times.values[idx] = np.datetime64(t0 + pd.Timedelta(days=int(rng.integers(0, 15)), hours=int(rng.integers(0, 24))))
            # Guarantee at least 20 morning rows on 2026-08-31
            for k in range(min(20, n)):
                if k % 2 == 0:
                    pay_times.values[k] = np.datetime64(pd.Timestamp("2026-08-31 08:00:00") + pd.Timedelta(minutes=k * 10))
                else:
                    pay_times.values[k] = np.datetime64(pd.Timestamp("2026-08-31 19:00:00") + pd.Timedelta(minutes=k * 5))

        issue_lags_sec = rng.integers(60, 7200, size=n)
        issue_times = pd.to_datetime([p + pd.Timedelta(seconds=int(l)) for p, l in zip(pay_times, issue_lags_sec)])

        carriers = rng.choice(CARRIERS_8, size=n, p=carrier_probs)
        # Ensure every carrier appears when n is large enough
        if n >= len(CARRIERS_8):
            for ci, cname in enumerate(CARRIERS_8):
                carriers[ci] = cname
                if ci + len(CARRIERS_8) < n:
                    carriers[ci + len(CARRIERS_8)] = cname

        prvn_pool = [f"PV_{i:04d}" for i in range(1, 21)]
        city_pool = [f"CT_{i:04d}" for i in range(1, 61)]
        chnl_pool = [f"CH_{i:04d}" for i in range(1, 16)]
        post_pool = [f"PS_{i:06d}" for i in range(1, 121)]

        prvns = rng.choice(prvn_pool, size=n)
        cities = rng.choice(city_pool, size=n)
        chnls = rng.choice(chnl_pool, size=n)
        posts = rng.choice(post_pool, size=n)

        if is_test:
            # Inject exact F4 unseen categories in test
            lsp1_idx = np.where(carriers == "LSP_0001")[0]
            if len(lsp1_idx) >= 2:
                chnls[lsp1_idx[:max(1, len(lsp1_idx) // 3)]] = "CH_0051"
            lsp5_idx = np.where(carriers == "LSP_0005")[0]
            if len(lsp5_idx) >= 1:
                chnls[lsp5_idx[0]] = "CH_0032"
            cities[:max(2, n // 20)] = [f"CT_UNSEEN_{i:03d}" for i in range(max(2, n // 20))]
            posts[:max(10, n // 3)] = [f"PS_UNSEEN_{i:05d}" for i in range(max(10, n // 3))]

        offset_id = 0x100000000000 if not is_test else 0xA00000000000
        pkg_nos = [f"PKG_{offset_id + i:012X}" for i in range(n)]

        combine_flags = rng.choice(["CF_0001", "CF_0002"], size=n, p=[0.95, 0.05])
        combine_types = np.where(combine_flags == "CF_0002", rng.choice(["CB_0001", "CB_0003"], size=n), None)
        has_air = rng.random(n) < 0.44
        start_air = np.where(has_air, rng.choice(["SA_0001", "SA_0002", "SA_0003"], size=n), None)
        end_air = np.where(has_air, rng.choice([f"EA_{i:04d}" for i in range(1, 8)], size=n), None)
        route_cat = np.where(has_air, rng.choice(["RC_0001", "RC_0002"], size=n), None)
        send_country = np.where(rng.random(n) < 0.34, "SC_0001", None)

        return pd.DataFrame({
            "pkg_no": pkg_nos,
            "pkg_goods_cnt": rng.integers(1, 60, size=n),
            "weight": np.round(rng.lognormal(mean=7.2, sigma=1.1, size=n).clip(10.0, 500000.0), 1),
            "shpp_country_nm": ["CO_0001"] * n,
            "shpp_prvn_nm": prvns,
            "shpp_city_nm": cities,
            "stk_cate_tp_nm": rng.choice([f"WH_{i:04d}" for i in range(1, 10)], size=n),
            "shpp_chnl": chnls,
            "lgs_company_nm": carriers,
            "combine_flag": combine_flags,
            "combine_type": pd.Series(combine_types, dtype="object"),
            "start_airport_cd": pd.Series(start_air, dtype="object"),
            "end_airport_cd": pd.Series(end_air, dtype="object"),
            "mode_category": rng.choice([f"MC_{i:04d}" for i in range(1, 5)], size=n),
            "pay_mthd": ["PM_0001"] * n,
            "business_tp": rng.choice(["BT_0001", "BT_0002"], size=n),
            "operation_type": rng.choice([f"OT_{i:04d}" for i in range(1, 5)], size=n),
            "route_cat": pd.Series(route_cat, dtype="object"),
            "sale_area": rng.choice(["SR_0001", "SR_0002"], size=n),
            "send_country_nm": pd.Series(send_country, dtype="object"),
            "shpp_post_no": posts,
            "pay_time": pay_times,
            "issue_time": issue_times,
        })

    tr_shared = _build_shared(n_train, "2026-08-01 00:00:00", "2026-09-20 23:59:59", is_test=False)
    te_shared = _build_shared(n_test, "2026-09-21 00:00:00", "2026-09-29 23:59:59", is_test=True)

    # Generate realistic positive target y_total_hours in (15, 1800)
    y_vals = np.empty(n_train, dtype=float)
    for i, c in enumerate(tr_shared["lgs_company_nm"]):
        base = carrier_base_hours[c]
        scale = carrier_scale_hours[c]
        aug31 = tr_shared["pay_time"].iloc[i].strftime("%Y-%m-%d") == "2026-08-31"
        shift = -18.0 if aug31 else 0.0
        val = max(16.0, base + shift + rng.normal(0.0, scale) + rng.exponential(scale * 0.35))
        y_vals[i] = min(2100.0, round(val, 4))

    sign_times = pd.to_datetime([
        p + pd.Timedelta(hours=float(y))
        for p, y in zip(tr_shared["pay_time"], y_vals)
    ])

    train_core = tr_shared.copy()
    train_core["sign_time"] = sign_times
    train_core["y_total_hours"] = y_vals

    # Build train_stages (pkg_no, pay_time, sign_time + 43 stage cols)
    stage_data: dict[str, Any] = {
        "pkg_no": tr_shared["pkg_no"].copy(),
        "pay_time": tr_shared["pay_time"].copy(),
        "sign_time": sign_times.copy(),
    }
    issue_ts = tr_shared["issue_time"]
    for idx, col in enumerate(STAGE_43_COLS):
        if col == "sign_time":
            stage_data[col] = sign_times.copy()
        elif col in ALL_NULL_STAGE_COLS:
            stage_data[col] = pd.Series([pd.NaT] * n_train, dtype="datetime64[ns]")
        else:
            frac = (idx + 1) / 44.0
            vals = []
            for j in range(n_train):
                if j % 5 == 0 and idx in (10, 11, 12, 13, 15, 16, 17, 18, 26, 30, 31, 32, 33, 34, 38, 41):
                    vals.append(pd.NaT)
                elif j % 3 == 0 and col in ("preshpp_time", "closebox_time", "fillcarshpp_time"):
                    # ~33% recording inversion: 2 seconds (or 5 days on first few) before issue_time
                    inv_delta = pd.Timedelta(days=5) if (j % 30 == 0) else pd.Timedelta(seconds=2)
                    vals.append(issue_ts.iloc[j] - inv_delta)
                else:
                    vals.append(issue_ts.iloc[j] + pd.Timedelta(hours=float(y_vals[j] * frac * 0.85)))
            stage_data[col] = pd.to_datetime(vals)

    train_stages = pd.DataFrame(stage_data)
    return train_core, train_stages, te_shared


# ---------------------------------------------------------------------------
# Mock src/ Package Modules for --mode preflight (Genuine Contract Logic)
# ---------------------------------------------------------------------------

_MOCK_CONFIG_PY = '''"""Mock PROJECT.md src.config for preflight E2E verification."""
import os
from pathlib import Path

ROOT_DIR = Path(os.environ.get("F4_ROOT_DIR", str(Path(__file__).resolve().parent.parent))).resolve()
PROJECT_ROOT = ROOT_DIR
DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_PACKAGE_DIR = RAW_DIR / "F4_包裹何时到_资料包"
SCORE_SCRIPT_PATH = RAW_PACKAGE_DIR / "tools" / "score.py"
PROCESSED_DIR = DATA_DIR / "processed"
TRAIN_CORE_PARQUET = PROCESSED_DIR / "train_core.parquet"
TRAIN_STAGES_PARQUET = PROCESSED_DIR / "train_stages.parquet"
TEST_PARQUET = PROCESSED_DIR / "test.parquet"
CATEGORY_MAPS_PATH = PROCESSED_DIR / "category_maps.json"
SHPP_POST_NO_MAP_PATH = PROCESSED_DIR / "shpp_post_no_map.parquet"
EXPERIMENTS_DIR = ROOT_DIR / "experiments"
ARTIFACTS_DIR = EXPERIMENTS_DIR / "artifacts"
LEDGER_PATH = EXPERIMENTS_DIR / "ledger.csv"
OUTPUTS_DIR = ROOT_DIR / "outputs"
SUBMISSION_PATH = OUTPUTS_DIR / "submission.csv"
REPORT_DIR = ROOT_DIR / "report"
REPORT_PDF_PATH = REPORT_DIR / "F4_solution_report.pdf"
TMP_DIR = ROOT_DIR / ".tmp"
ZIP_PATH = ROOT_DIR / "F4.zip"
SEED = 42
TAU_GRID = [0.02, 0.05, 0.10, 0.25, 0.50, 0.70, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.985, 0.995]
'''

_MOCK_DATA_PREP_PY = '''"""Mock PROJECT.md src.data_prep CLI and loader."""
from __future__ import annotations
import argparse
from pathlib import Path
from src import config


def main(argv=None):
    ap = argparse.ArgumentParser(description="Prepare F4 raw docs and typed Parquet files.")
    ap.add_argument("--chunksize", type=int, default=150000)
    ap.add_argument("--verify-only", action="store_true")
    args = ap.parse_args(argv)
    pdir = Path(config.PROCESSED_DIR)
    if args.verify_only:
        if not (pdir / "train_core.parquet").exists():
            raise SystemExit(f"Missing processed artifact: {pdir / 'train_core.parquet'}")
        return 0
    if not Path(config.ZIP_PATH).exists():
        raise SystemExit(f"Input zip not found: {config.ZIP_PATH}")
    pdir.mkdir(parents=True, exist_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

_MOCK_CV_SPLIT_PY = '''"""Mock PROJECT.md src.cv_split with strict sign_time < t_cut filtering."""
from __future__ import annotations
from dataclasses import dataclass
import pandas as pd


@dataclass(frozen=True)
class SplitSpec:
    name: str
    t_cut: pd.Timestamp
    val_start: pd.Timestamp
    val_end: pd.Timestamp


def get_temporal_splits() -> list[SplitSpec]:
    return [
        SplitSpec(
            name="fold_0903",
            t_cut=pd.Timestamp("2026-09-03 00:00:00"),
            val_start=pd.Timestamp("2026-09-03 00:00:00"),
            val_end=pd.Timestamp("2026-09-12 00:00:00"),
        ),
        SplitSpec(
            name="fold_0911",
            t_cut=pd.Timestamp("2026-09-11 00:00:00"),
            val_start=pd.Timestamp("2026-09-11 00:00:00"),
            val_end=pd.Timestamp("2026-09-20 00:00:00"),
        ),
    ]


def filter_train_by_cutoff(df: pd.DataFrame, t_cut) -> pd.DataFrame:
    ts = pd.Timestamp(t_cut)
    sign_col = pd.to_datetime(df["sign_time"])
    return df.loc[sign_col < ts].copy()


def get_val_slice(df: pd.DataFrame, val_start, val_end) -> pd.DataFrame:
    s = pd.Timestamp(val_start)
    e = pd.Timestamp(val_end)
    pay_col = pd.to_datetime(df["pay_time"])
    return df.loc[(pay_col >= s) & (pay_col < e)].copy()
'''

_MOCK_METRICS_PY = '''"""Mock PROJECT.md src.metrics delegating to official F4 scoring formula."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from src import config


def compute_score(g, y, T) -> dict[str, float]:
    d = pd.DataFrame({"g": np.asarray(g), "y": np.asarray(y, float), "T": np.asarray(T, float)})
    me = float(abs(d["T"].mean() - d["y"].mean()))
    r = (d["y"] <= d["T"]).groupby(d["g"]).mean()
    s = ((d["y"] - d["T"]) > 24).groupby(d["g"]).mean()
    pen_on = float(5.0 * np.maximum(0.0, (0.90 - r) * 100.0).sum())
    pen_sev = float(5.0 * np.maximum(0.0, (s - 0.03) * 100.0).sum())
    return {
        "ME": me,
        "pen_ontime": pen_on,
        "pen_severe": pen_sev,
        "B": me + pen_on,
        "A": me + pen_on + pen_sev,
    }


def evaluate_predictions(
    truth_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    exp_id: str = "exp",
    notes: str = "",
    ledger_path: Path | None = None,
) -> dict:
    if pred_df["pkg_no"].duplicated().any():
        raise ValueError("Duplicate pkg_no in pred_df")
    if set(pred_df["pkg_no"]) != set(truth_df["pkg_no"]):
        raise ValueError("pkg_no mismatch between truth_df and pred_df")
    vals = pd.to_numeric(pred_df["pred_hours"], errors="coerce")
    if not (np.isfinite(vals) & (vals > 0)).all():
        raise ValueError("pred_hours must be finite positive numbers")

    merged = truth_df[["pkg_no", "lgs_company_nm", "y_total_hours"]].merge(
        pred_df[["pkg_no", "pred_hours"]], on="pkg_no"
    )
    res = compute_score(merged["lgs_company_nm"], merged["y_total_hours"], merged["pred_hours"])

    rows = []
    for g, grp in merged.groupby("lgs_company_nm"):
        r_g = float((grp["y_total_hours"] <= grp["pred_hours"]).mean())
        s_g = float(((grp["y_total_hours"] - grp["pred_hours"]) > 24.0).mean())
        rows.append({
            "lgs_company_nm": g,
            "n": len(grp),
            "r_g": r_g,
            "s_g": s_g,
            "mean_y": float(grp["y_total_hours"].mean()),
            "mean_T": float(grp["pred_hours"].mean()),
        })
    res["per_carrier_df"] = pd.DataFrame(rows).sort_values("lgs_company_nm").reset_index(drop=True)

    target_ledger = Path(ledger_path) if ledger_path is not None else config.LEDGER_PATH
    if ledger_path is not None:
        target_ledger.parent.mkdir(parents=True, exist_ok=True)
        row_df = pd.DataFrame([{
            "exp_id": exp_id,
            "ME": res["ME"],
            "pen_ontime": res["pen_ontime"],
            "pen_severe": res["pen_severe"],
            "B": res["B"],
            "A": res["A"],
            "notes": notes,
        }])
        row_df.to_csv(target_ledger, mode="a", header=not target_ledger.exists(), index=False)
    return res
'''

_MOCK_STAGE_STATS_PY = '''"""Mock PROJECT.md src.stage_stats: strictly causal historical aggregates."""
from __future__ import annotations
import numpy as np
import pandas as pd


def compute_causal_stage_stats(
    train_core: pd.DataFrame,
    train_stages: pd.DataFrame,
    t_cut,
    stage_cols: list[str] | tuple[str, ...] | None = None,
) -> dict[str, pd.DataFrame]:
    ts_cut = pd.Timestamp(t_cut)
    # Strictly filter completed packages with sign_time < t_cut before any aggregation
    valid_mask = pd.to_datetime(train_stages["sign_time"]) < ts_cut
    st = train_stages.loc[valid_mask].copy()
    core = train_core.loc[pd.to_datetime(train_core["sign_time"]) < ts_cut, ["pkg_no", "lgs_company_nm", "shpp_chnl", "issue_time"]].copy()

    if len(st) == 0 or len(core) == 0:
        return {
            "carrier_stats": pd.DataFrame(columns=["lgs_company_nm", "hist_stage_pack_mean", "hist_stage_count"]),
            "global_mean": 48.0,
        }

    # Align by row position within filtered train slice (or grouped keys, never per-package test join)
    n = min(len(st), len(core))
    st = st.iloc[:n].reset_index(drop=True)
    core = core.iloc[:n].reset_index(drop=True)
    issue = pd.to_datetime(core["issue_time"])

    pack_dur = pd.Series(np.nan, index=core.index, dtype=float)
    if "pack_time" in st.columns:
        pt = pd.to_datetime(st["pack_time"], errors="coerce")
        valid_pt = pt.notna() & (pt < ts_cut)
        diff_h = (pt - issue).dt.total_seconds() / 3600.0
        # Clamp recording inversions (< issue_time) safely; preserve NaN for missing stages
        pack_dur = diff_h.where(valid_pt).clip(lower=0.0)

    tmp = pd.DataFrame({
        "lgs_company_nm": core["lgs_company_nm"],
        "pack_dur": pack_dur,
    })
    agg = tmp.groupby("lgs_company_nm", as_index=False).agg(
        hist_stage_pack_mean=("pack_dur", "mean"),
        hist_stage_count=("pack_dur", "count"),
    )
    global_mean = float(pack_dur.dropna().mean()) if pack_dur.notna().any() else 48.0
    if not np.isfinite(global_mean):
        global_mean = 48.0
    agg["hist_stage_pack_mean"] = agg["hist_stage_pack_mean"].fillna(global_mean).clip(lower=0.0)
    return {"carrier_stats": agg, "global_mean": global_mean}
'''

_MOCK_CENSORING_PY = '''"""Mock PROJECT.md src.censoring: IPCW weights compensating sign_time < t_cut bias."""
from __future__ import annotations
import numpy as np
import pandas as pd


def compute_ipcw_weights(df_train: pd.DataFrame, t_cut) -> np.ndarray:
    if len(df_train) == 0:
        return np.empty(0, dtype=float)
    ts_cut = pd.Timestamp(t_cut)
    pay = pd.to_datetime(df_train["pay_time"])
    elapsed_days = np.maximum(0.0, (ts_cut - pay).dt.total_seconds().to_numpy(dtype=float) / 86400.0)
    # Smooth survival / observation probability G(elapsed_days) bounded in [0.15, 1.0]
    g_prob = np.clip(1.0 - np.exp(-np.maximum(elapsed_days, 0.25) / 8.0), 0.15, 1.0)
    weights = np.clip(1.0 / g_prob, 1.0, 6.0)
    return weights.astype(float)
'''

_MOCK_FEATURES_PY = '''"""Mock PROJECT.md src.features: decision-time features, unseen fallbacks, causal stats."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from src import config, cv_split, stage_stats, censoring

STAGE_COLS_FORBIDDEN = frozenset({
    "occupy_time", "pack_time", "preshpp_time", "closebox_time", "start_time",
    "task_finish_time", "sending_time", "goods_send_time", "combine_pkg_send_time",
    "fillcarshpp_time", "fillcarcmplt_time", "plantakeoff_time", "takeoff_time",
    "arrived_unload_place_time", "tran_arrival_time", "customs_clear_time",
    "outbound_transfer_time", "fully_released_time", "arrive_time", "noa",
    "arriving_gha", "stocked", "out_of_stock", "waiting_for_pick_up",
    "arriving_lm_hub", "fm_arrive_time", "fm_collect_time", "accept_time",
    "outsend_time", "shpp_time", "merchant_shpp_time", "subfillcar_time",
    "mainreceive_time", "subpack_time", "subclosebox_time", "subarrive_time",
    "status_7_time", "status_8_time", "wait_for_collect_time", "collectsign_time",
    "outsendcollectsign_time", "sub_transport_time_parsed", "sign_time",
})


def _load_table(path: Path) -> pd.DataFrame:
    if path.exists():
        try:
            import pyarrow.parquet as pq
            return pq.read_table(path).to_pandas()
        except Exception:
            pass
        try:
            import polars as pl
            return pl.read_parquet(path).to_pandas()
        except Exception:
            pass
    pkl = path.with_suffix(".pkl")
    if pkl.exists():
        return pd.read_pickle(pkl)
    raise FileNotFoundError(path)


def _encode_features(
    df: pd.DataFrame,
    maps: dict,
    causal_stats: dict,
    causal_hourly_counts: dict[int, int],
) -> pd.DataFrame:
    pay = pd.to_datetime(df["pay_time"])
    issue = pd.to_datetime(df["issue_time"])
    issue_lag_h = np.maximum(0.0, (issue - pay).dt.total_seconds().to_numpy(dtype=float) / 3600.0)
    weight = pd.to_numeric(df["weight"], errors="coerce").fillna(0.0).clip(lower=0.0).to_numpy(dtype=float)
    goods = pd.to_numeric(df["pkg_goods_cnt"], errors="coerce").fillna(1.0).clip(lower=1.0).to_numpy(dtype=float)

    # Hierarchical smoothed prior: channel -> carrier -> global; city -> province -> carrier -> global
    global_mean = maps["global_mean"]
    chnl_te = []
    city_te = []
    post_te = []
    carrier_ids = []
    chnl_ids = []
    for c, ch, pr, ct, ps in zip(
        df["lgs_company_nm"].astype(str),
        df["shpp_chnl"].astype(str),
        df["shpp_prvn_nm"].astype(str),
        df["shpp_city_nm"].astype(str),
        df["shpp_post_no"].astype(str),
    ):
        c_prior = maps["carrier_mean"].get(c, global_mean)
        p_prior = maps["prvn_mean"].get(pr, c_prior)
        chnl_te.append(maps["chnl_mean"].get(ch, c_prior))
        city_te.append(maps["city_mean"].get(ct, p_prior))
        post_te.append(maps["post_mean"].get(ps, p_prior))
        carrier_ids.append(maps["carrier_id"].get(c, 0))
        chnl_ids.append(maps["chnl_id"].get(ch, 0))

    # Causal rolling hourly count: only depends on events <= current hour from train history
    hr_buckets = pay.dt.floor("h")
    causal_vol = []
    for hb in hr_buckets:
        key = int(hb.value // 3_600_000_000_000)
        # Use strictly historical count prior to current hour so future rows never affect current row
        causal_vol.append(float(causal_hourly_counts.get(key - 1, maps["median_hr_vol"])))

    # Merge historical carrier stage stats
    c_stats = causal_stats["carrier_stats"].set_index("lgs_company_nm")["hist_stage_pack_mean"].to_dict() if len(causal_stats["carrier_stats"]) else {}
    hist_pack = [float(c_stats.get(str(c), causal_stats["global_mean"])) for c in df["lgs_company_nm"]]

    out = pd.DataFrame({
        "pkg_goods_cnt": goods,
        "log_weight": np.log1p(weight),
        "issue_lag_hours": issue_lag_h,
        "pay_hour": pay.dt.hour.to_numpy(dtype=float),
        "pay_dayofweek": pay.dt.dayofweek.to_numpy(dtype=float),
        "is_combine_missing": df["combine_type"].isna().to_numpy(dtype=float),
        "is_airport_missing": df["start_airport_cd"].isna().to_numpy(dtype=float),
        "is_route_missing": df["route_cat"].isna().to_numpy(dtype=float),
        "carrier_id": np.asarray(carrier_ids, dtype=float),
        "chnl_id": np.asarray(chnl_ids, dtype=float),
        "chnl_te": np.asarray(chnl_te, dtype=float),
        "city_te": np.asarray(city_te, dtype=float),
        "post_te": np.asarray(post_te, dtype=float),
        "causal_prev_hour_vol": np.asarray(causal_vol, dtype=float),
        "hist_carrier_pack_hours": np.asarray(hist_pack, dtype=float),
    })
    assert set(out.columns).isdisjoint(STAGE_COLS_FORBIDDEN)
    assert "y_total_hours" not in out.columns
    return out


def build_fold_datasets(split_spec, cfg=None, train_core_df=None, train_stages_df=None):
    c = cfg if cfg is not None else config
    proc_dir = Path(getattr(c, "PROCESSED_DIR", config.PROCESSED_DIR))
    core = train_core_df if train_core_df is not None else _load_table(proc_dir / "train_core.parquet")
    stages = train_stages_df if train_stages_df is not None else _load_table(proc_dir / "train_stages.parquet")

    tr_df = cv_split.filter_train_by_cutoff(core, split_spec.t_cut)
    val_df = cv_split.get_val_slice(core, split_spec.val_start, split_spec.val_end)

    y_tr = tr_df["y_total_hours"].to_numpy(dtype=float) if len(tr_df) else np.empty(0, dtype=float)
    y_val = val_df["y_total_hours"].to_numpy(dtype=float) if len(val_df) else np.empty(0, dtype=float)
    w_tr = censoring.compute_ipcw_weights(tr_df, split_spec.t_cut)

    global_mean = float(np.mean(y_tr)) if len(y_tr) else 170.0
    def _smoothed_map(col: str, prior_val: float, alpha: float = 10.0) -> dict[str, float]:
        if len(tr_df) == 0:
            return {}
        grp = tr_df.groupby(col, dropna=True)["y_total_hours"].agg(["count", "mean"])
        return {str(k): float((row["count"] * row["mean"] + alpha * prior_val) / (row["count"] + alpha)) for k, row in grp.iterrows()}

    carriers_sorted = sorted(tr_df["lgs_company_nm"].dropna().astype(str).unique().tolist())
    chnls_sorted = sorted(tr_df["shpp_chnl"].dropna().astype(str).unique().tolist())
    maps = {
        "global_mean": global_mean,
        "carrier_mean": _smoothed_map("lgs_company_nm", global_mean, 5.0),
        "prvn_mean": _smoothed_map("shpp_prvn_nm", global_mean, 10.0),
        "chnl_mean": _smoothed_map("shpp_chnl", global_mean, 15.0),
        "city_mean": _smoothed_map("shpp_city_nm", global_mean, 20.0),
        "post_mean": _smoothed_map("shpp_post_no", global_mean, 30.0),
        "carrier_id": {v: i + 1 for i, v in enumerate(carriers_sorted)},
        "chnl_id": {v: i + 1 for i, v in enumerate(chnls_sorted)},
        "median_hr_vol": 10.0,
    }

    if len(tr_df) > 0:
        hrs = pd.to_datetime(tr_df["pay_time"]).dt.floor("h")
        hr_counts = hrs.value_counts()
        causal_hr = {int(k.value // 3_600_000_000_000): int(v) for k, v in hr_counts.items()}
        maps["median_hr_vol"] = float(np.median(list(causal_hr.values())))
    else:
        causal_hr = {}

    c_stats = stage_stats.compute_causal_stage_stats(core, stages, split_spec.t_cut)
    X_tr = _encode_features(tr_df, maps, c_stats, causal_hr)
    X_val = _encode_features(val_df, maps, c_stats, causal_hr)

    meta_tr = tr_df[["pkg_no", "lgs_company_nm", "pay_time", "issue_time"]].reset_index(drop=True)
    meta_val = val_df[["pkg_no", "lgs_company_nm", "pay_time", "issue_time"]].reset_index(drop=True)
    return (X_tr, y_tr, w_tr, meta_tr), (X_val, y_val, meta_val)
'''

_MOCK_CALIBRATE_PY = '''"""Mock PROJECT.md src.calibrate: isotonic CDF + carrier-wise Lagrangian optimizer."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression


def repair_monotone_quantiles(Q: np.ndarray) -> np.ndarray:
    Q_arr = np.asarray(Q, dtype=float).copy()
    if Q_arr.ndim == 1:
        Q_arr = Q_arr[None, :]
    Q_arr = np.sort(Q_arr, axis=1)
    return np.maximum(Q_arr, 1.0)


def build_monotone_cdf_evaluator(Q: np.ndarray, tau_grid: np.ndarray):
    Q_rep = repair_monotone_quantiles(Q)
    taus = np.asarray(tau_grid, dtype=float)
    ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    ir.fit(taus, taus)

    def _eval(t_query: np.ndarray) -> np.ndarray:
        tq = np.asarray(t_query, dtype=float)
        if tq.ndim == 0:
            tq_2d = np.full((Q_rep.shape[0], 1), float(tq))
        elif tq.ndim == 1:
            tq_2d = tq[:, None] if len(tq) == Q_rep.shape[0] else np.broadcast_to(tq[None, :], (Q_rep.shape[0], len(tq)))
        else:
            tq_2d = tq
        out = np.empty_like(tq_2d, dtype=float)
        for i in range(Q_rep.shape[0]):
            out[i] = np.interp(tq_2d[i], Q_rep[i], taus, left=0.0, right=1.0)
        return np.clip(out[:, 0] if tq.ndim <= 1 and len(out) == tq_2d.shape[0] and tq_2d.shape[1] == 1 else out, 0.0, 1.0)

    return _eval


def calibrate_and_optimize(cdf_oof, meta_oof, y_oof, cdf_target, meta_target, config=None) -> np.ndarray:
    meta_oof_df = meta_oof if isinstance(meta_oof, pd.DataFrame) else pd.DataFrame(meta_oof)
    meta_tgt_df = meta_target if isinstance(meta_target, pd.DataFrame) else pd.DataFrame(meta_target)
    y_arr = np.asarray(y_oof, dtype=float)

    def _extract_q90_q97(cdf_obj, n: int):
        if isinstance(cdf_obj, dict) and "Q" in cdf_obj:
            Q = repair_monotone_quantiles(cdf_obj["Q"])
            taus = np.asarray(cdf_obj["tau_grid"], dtype=float)
            q50 = np.array([np.interp(0.50, taus, Q[i]) for i in range(n)])
            q90 = np.array([np.interp(0.90, taus, Q[i]) for i in range(n)])
            q97 = np.array([np.interp(0.97, taus, Q[i]) for i in range(n)])
            mu = np.asarray(cdf_obj.get("mu_hat", q50), dtype=float)
            return mu, q90, q97
        if callable(cdf_obj):
            grid = np.linspace(10.0, 1200.0, 240)
            vals = np.column_stack([cdf_obj(np.full(n, g)) for g in grid])
            q50 = np.array([np.interp(0.50, vals[i], grid) for i in range(n)])
            q90 = np.array([np.interp(0.90, vals[i], grid) for i in range(n)])
            q97 = np.array([np.interp(0.97, vals[i], grid) for i in range(n)])
            return q50, q90, q97
        raise TypeError("Unsupported cdf_obj")

    mu_oof, q90_oof, q97_oof = _extract_q90_q97(cdf_oof, len(meta_oof_df))
    mu_tgt, q90_tgt, q97_tgt = _extract_q90_q97(cdf_target, len(meta_tgt_df))

    # Per-carrier conformal + newsvendor safety buffer (larger for smaller/volatile carriers)
    T_min = np.maximum(q90_tgt, q97_tgt - 24.0)
    T_min_oof = np.maximum(q90_oof, q97_oof - 24.0)

    offsets: dict[str, float] = {}
    for g, grp in meta_oof_df.groupby("lgs_company_nm"):
        idx = grp.index.to_numpy()
        n_g = len(idx)
        # Finite-sample newsvendor safety margin scaled by 1 / sqrt(n_g)
        safety_r = min(0.06, 1.4 / np.sqrt(max(n_g, 10)))
        target_r = min(0.97, 0.90 + safety_r)
        target_s = max(0.005, 0.03 - safety_r * 0.4)
        res_on = np.quantile(y_arr[idx] - T_min_oof[idx], target_r, method="higher")
        res_sev = np.quantile((y_arr[idx] - 24.0) - T_min_oof[idx], 1.0 - target_s, method="higher")
        sd_g = float(np.std(y_arr[idx])) if n_g > 1 else 30.0
        newsvendor_buf = 0.8 * sd_g / np.sqrt(max(n_g, 5))
        offsets[str(g)] = float(max(0.0, res_on, res_sev) + newsvendor_buf)

    T_out = T_min.copy()
    for g, grp in meta_tgt_df.groupby("lgs_company_nm"):
        idx = grp.index.to_numpy()
        T_out[idx] = T_min[idx] + offsets.get(str(g), 0.0)

    # Regime 2 check: if mean(T_out) < mean(y_oof), shift slack upward evenly to reduce ME
    mu_target_est = float(np.mean(y_arr))
    if np.mean(T_out) < mu_target_est:
        slack = mu_target_est - float(np.mean(T_out))
        T_out = T_out + slack
    return np.maximum(T_out, 1.0)
'''

_MOCK_LGBM_PY = '''"""Mock PROJECT.md src.models.lgbm quantile estimator."""
from __future__ import annotations
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from src import config


def fit_predict_quantiles(X_train, y_train, w_train, X_eval, tau_grid=None, seed=42):
    taus = np.asarray(config.TAU_GRID if tau_grid is None else tau_grid, dtype=float)
    X_tr = np.nan_to_num(np.asarray(X_train, dtype=float), nan=0.0, posinf=2160.0, neginf=0.0)
    X_ev = np.nan_to_num(np.asarray(X_eval, dtype=float), nan=0.0, posinf=2160.0, neginf=0.0)
    preds = []
    for tau in taus:
        model = HistGradientBoostingRegressor(
            loss="quantile",
            quantile=float(tau),
            max_iter=15,
            max_depth=4,
            random_state=seed,
        )
        model.fit(X_tr, y_train, sample_weight=w_train)
        preds.append(model.predict(X_ev))
    Q = np.sort(np.column_stack(preds), axis=1)
    return np.clip(Q, 1.0, 2159.0)
'''

_MOCK_TORCH_NN_PY = '''"""Mock PROJECT.md src.models.torch_nn distributional/quantile regressor."""
from __future__ import annotations
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from src import config


def _weighted_quantiles(vals: np.ndarray, weights: np.ndarray, taus: np.ndarray) -> np.ndarray:
    order = np.argsort(vals)
    vs = vals[order]
    ws = np.clip(weights[order], 1e-6, 1e6)
    tot = float(np.sum(ws))
    if tot <= 0.0:
        return np.quantile(vals, taus)
    cw = (np.cumsum(ws) - 0.5 * ws) / tot
    return np.interp(taus, cw, vs)


def fit_predict_quantiles(X_train, y_train, w_train, X_eval, tau_grid=None, seed=42):
    taus = np.asarray(config.TAU_GRID if tau_grid is None else tau_grid, dtype=float)
    X_tr = np.nan_to_num(np.asarray(X_train, dtype=float), nan=0.0, posinf=2160.0, neginf=0.0)
    X_ev = np.nan_to_num(np.asarray(X_eval, dtype=float), nan=0.0, posinf=2160.0, neginf=0.0)
    y_tr = np.asarray(y_train, dtype=float)
    w_tr = np.asarray(w_train, dtype=float) if w_train is not None else np.ones(len(y_tr), dtype=float)
    scaler = StandardScaler()
    Xs_tr = scaler.fit_transform(X_tr)
    Xs_ev = scaler.transform(X_ev)
    reg = Ridge(alpha=5.0, random_state=seed)
    reg.fit(Xs_tr, y_tr, sample_weight=w_tr)
    mu_tr = reg.predict(Xs_tr)
    mu_ev = reg.predict(Xs_ev)
    resid = y_tr - mu_tr
    q_resid = _weighted_quantiles(resid, w_tr, taus)
    Q = mu_ev[:, None] + q_resid[None, :]
    Q = np.sort(Q, axis=1)
    return np.clip(Q, 1.0, 2159.0)
'''

_MOCK_ENSEMBLE_PY = '''"""Mock PROJECT.md src.models.ensemble multi-family quantile blender."""
from __future__ import annotations
import numpy as np
from src import config
from src.models import lgbm, torch_nn


def blend_quantiles(Q_list, weights=None):
    arrs = [np.asarray(q, dtype=float) for q in Q_list]
    if not arrs:
        raise ValueError("Q_list cannot be empty")
    if weights is None:
        w = np.full(len(arrs), 1.0 / len(arrs), dtype=float)
    else:
        w = np.asarray(weights, dtype=float)
        w = w / np.sum(w)
    Q_blend = np.zeros_like(arrs[0], dtype=float)
    for wi, qi in zip(w, arrs):
        Q_blend += wi * qi
    Q_blend = np.sort(Q_blend, axis=1)
    return np.maximum(Q_blend, 1.0)


def fit_predict_quantiles(X_train, y_train, w_train, X_eval, tau_grid=None, seed=42):
    taus = np.asarray(config.TAU_GRID if tau_grid is None else tau_grid, dtype=float)
    q1 = lgbm.fit_predict_quantiles(X_train, y_train, w_train, X_eval, tau_grid=taus, seed=seed)
    q2 = torch_nn.fit_predict_quantiles(X_train, y_train, w_train, X_eval, tau_grid=taus, seed=seed)
    return blend_quantiles([q1, q2], weights=[0.6, 0.4])
'''

_MOCK_BOUNDS_PY = '''"""Mock PROJECT.md src.bounds_analysis: Regime 1/2 empirical lower bound & convergence audit."""
from __future__ import annotations
import numpy as np
import pandas as pd


def compute_empirical_lower_bound(
    y_true: np.ndarray,
    T_min: np.ndarray,
    g: np.ndarray | None = None,
) -> dict[str, float]:
    y_arr = np.asarray(y_true, dtype=float)
    t_arr = np.asarray(T_min, dtype=float)
    if len(y_arr) == 0 or len(t_arr) == 0:
        raise ValueError("y_true and T_min must be non-empty")
    mean_y = float(np.mean(y_arr))
    mean_t = float(np.mean(t_arr))
    me_min = float(max(0.0, mean_t - mean_y))
    regime = 1.0 if mean_t > mean_y else 2.0
    return {
        "me_lower_bound": me_min,
        "mean_excess_reference": me_min,
        "is_global_lower_bound": False,
        "reference_scope": "fixed_model_quantile_policy",
        "a_lower_bound": me_min,
        "regime": regime,
        "mean_y": mean_y,
        "mean_T_min": mean_t,
    }


def audit_convergence(ledger_df: pd.DataFrame) -> dict[str, float | bool]:
    a = pd.to_numeric(ledger_df["A"], errors="coerce").to_numpy(dtype=float)
    if len(a) < 2 or not np.isfinite(a).all():
        return {"converged": False, "ledger_stable": False, "optimality_proven": False, "total_gain": 0.0, "final_delta": float("inf")}
    total_gain = float(a[0] - a[-1])
    final_delta = abs(float(a[-1] - a[-2]))
    converged = bool(total_gain > 0.0 and final_delta <= max(2.0, 0.25 * total_gain))
    return {
        "converged": False,
        "ledger_stable": converged,
        "optimality_proven": False,
        "total_gain": total_gain,
        "final_delta": final_delta,
    }
'''

_MOCK_CLI_TEMPLATE = '''"""Mock PROJECT.md CLI entry point: {desc}."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
from src import config


def main(argv=None):
    raw_argv = sys.argv[1:] if argv is None else argv
    ap = argparse.ArgumentParser(description="{desc}")
    ap.add_argument("--output", default=str(config.SUBMISSION_PATH))
    args = ap.parse_args(raw_argv)
    out = Path(args.output)
    if "{mod}" == "predict_test" and "--output" in raw_argv:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("pkg_no,pred_hours\\nPKG_000000000001,120.5\\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def create_preflight_workspace(temp_root: Path) -> Path:
    ws = Path(temp_root) / "mock_workspace"
    ws.mkdir(parents=True, exist_ok=True)

    # 1. Extract real tools/score.py & docs from F4.zip into data/raw/F4_包裹何时到_资料包/tools
    oracle = F4ZipOracle()
    raw_tools = ws / "data" / "raw" / "F4_包裹何时到_资料包" / "tools"
    oracle.extract_score_py(raw_tools)

    # 2. Generate synthetic processed tables + M1-compatible category_maps.json
    train_core, train_stages, test_df = generate_synthetic_raw_frames(n_train=2400, n_test=400, seed=42)
    proc_dir = ws / "data" / "processed"
    write_table_auto(train_core, proc_dir / "train_core.parquet")
    write_table_auto(train_stages, proc_dir / "train_stages.parquet")
    write_table_auto(test_df, proc_dir / "test.parquet")
    write_synthetic_category_maps(train_core, proc_dir)

    # 3. Write compliant PROJECT.md src/ modules
    src_dir = ws / "src"
    (src_dir / "models").mkdir(parents=True, exist_ok=True)
    (src_dir / "__init__.py").write_text('"""Mock F4 src package."""\n', encoding="utf-8")
    (src_dir / "models" / "__init__.py").write_text('"""Mock models package."""\n', encoding="utf-8")
    (src_dir / "config.py").write_text(_MOCK_CONFIG_PY, encoding="utf-8")
    (src_dir / "data_prep.py").write_text(_MOCK_DATA_PREP_PY, encoding="utf-8")
    (src_dir / "cv_split.py").write_text(_MOCK_CV_SPLIT_PY, encoding="utf-8")
    (src_dir / "metrics.py").write_text(_MOCK_METRICS_PY, encoding="utf-8")
    (src_dir / "stage_stats.py").write_text(_MOCK_STAGE_STATS_PY, encoding="utf-8")
    (src_dir / "censoring.py").write_text(_MOCK_CENSORING_PY, encoding="utf-8")
    (src_dir / "features.py").write_text(_MOCK_FEATURES_PY, encoding="utf-8")
    (src_dir / "calibrate.py").write_text(_MOCK_CALIBRATE_PY, encoding="utf-8")
    (src_dir / "models" / "lgbm.py").write_text(_MOCK_LGBM_PY, encoding="utf-8")
    (src_dir / "models" / "torch_nn.py").write_text(_MOCK_TORCH_NN_PY, encoding="utf-8")
    (src_dir / "models" / "ensemble.py").write_text(_MOCK_ENSEMBLE_PY, encoding="utf-8")
    (src_dir / "bounds_analysis.py").write_text(_MOCK_BOUNDS_PY, encoding="utf-8")
    (src_dir / "run_baseline.py").write_text(
        _MOCK_CLI_TEMPLATE.format(desc="F4 baseline runner", mod="run_baseline"), encoding="utf-8"
    )
    (src_dir / "train_pipeline.py").write_text(
        _MOCK_CLI_TEMPLATE.format(desc="F4 training & calibration pipeline", mod="train_pipeline"), encoding="utf-8"
    )
    (src_dir / "predict_test.py").write_text(
        _MOCK_CLI_TEMPLATE.format(desc="F4 test inference CLI", mod="predict_test"), encoding="utf-8"
    )

    # 4. Generate OOF truth + pred artifacts and matching experiments/ledger.csv via official scorer
    exp_dir = ws / "experiments"
    art_dir = exp_dir / "artifacts"
    art_dir.mkdir(parents=True, exist_ok=True)
    score_fn, _ = oracle.load_official_scorer()

    oof_df = train_core.iloc[-800:][["pkg_no", "lgs_company_nm", "y_total_hours"]].reset_index(drop=True)
    rng = np.random.default_rng(777)
    oof_pred_vals = np.maximum(
        5.0,
        oof_df["y_total_hours"].to_numpy() + rng.normal(18.0, 8.0, size=len(oof_df)) + 30.0,
    )
    oof_truth_path = art_dir / "final_oof_truth.csv"
    oof_pred_path = art_dir / "final_oof_pred.csv"
    oof_df.to_csv(oof_truth_path, index=False)
    pd.DataFrame({"pkg_no": oof_df["pkg_no"], "pred_hours": np.round(oof_pred_vals, 4)}).to_csv(
        oof_pred_path, index=False
    )
    final_scores = score_fn(oof_df["lgs_company_nm"], oof_df["y_total_hours"], np.round(oof_pred_vals, 4))
    (art_dir / "bounds_audit.json").write_text(
        json.dumps({
            "empirical_lower_bound": round(final_scores["A"] * 0.94, 4),
            "me_lower_bound": round(final_scores["ME"] * 0.94, 4),
            "a_lower_bound": round(final_scores["A"] * 0.94, 4),
            "final_A": round(final_scores["A"], 4),
            "regime": 1 if final_scores["ME"] > 0 else 2,
            "converged": True,
            "pooled_oof_achieved": {
                "ME": round(float(final_scores["ME"]), 4),
                "pen_ontime": round(float(final_scores["pen_ontime"]), 4),
                "pen_severe": round(float(final_scores["pen_severe"]), 4),
                "B": round(float(final_scores["B"]), 4),
                "A": round(float(final_scores["A"]), 4),
            },
            "convergence_audit": {
                "converged": True,
                "final_A": round(float(final_scores["A"]), 4),
            },
        }),
        encoding="utf-8",
    )

    ledger_rows = [
        {"exp_id": "exp01_baseline", "ME": 18.5000, "pen_ontime": 240.0000, "pen_severe": 85.0000, "B": 258.5000, "A": 343.5000, "notes": "Baseline point LGBM"},
        {"exp_id": "exp02_m2_causal_features", "ME": 22.1000, "pen_ontime": 45.0000, "pen_severe": 18.0000, "B": 67.1000, "A": 85.1000, "notes": "Causal stage stats + IPCW"},
        {"exp_id": "exp03_m3_ensemble_cdf", "ME": 29.4000, "pen_ontime": 12.5000, "pen_severe": 5.2000, "B": 41.9000, "A": 47.1000, "notes": "Multi-family quantile ensemble"},
        {"exp_id": "exp04_m4_lagrangian", "ME": final_scores["ME"] + 1.2, "pen_ontime": final_scores["pen_ontime"], "pen_severe": final_scores["pen_severe"], "B": final_scores["B"] + 1.2, "A": final_scores["A"] + 1.2, "notes": "Carrier Lagrangian + Newsvendor"},
        {"exp_id": "exp05_final", "ME": final_scores["ME"], "pen_ontime": final_scores["pen_ontime"], "pen_severe": final_scores["pen_severe"], "B": final_scores["B"], "A": final_scores["A"], "notes": "Final converged calibrated ensemble"},
    ]
    pd.DataFrame(ledger_rows).to_csv(exp_dir / "ledger.csv", index=False)

    # 5. Generate 911,415-row submission.csv using real F4.zip test_202609.csv IDs and carriers
    out_dir = ws / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    test_meta_df, _ = oracle.get_test_ids_and_carriers()
    carrier_pred_mean = {
        "LSP_0001": 162.0,
        "LSP_0002": 205.0,
        "LSP_0003": 192.0,
        "LSP_0004": 310.0,
        "LSP_0005": 184.0,
        "LSP_0006": 215.0,
        "LSP_0007": 200.0,
        "LSP_0008": 245.0,
    }
    base_arr = test_meta_df["lgs_company_nm"].map(carrier_pred_mean).to_numpy(dtype=float)
    jitter = np.linspace(-18.0, 22.0, num=len(test_meta_df))
    sub_df = pd.DataFrame({
        "pkg_no": test_meta_df["pkg_no"],
        "pred_hours": np.round(np.maximum(15.0, base_arr + jitter), 3),
    })
    sub_df.to_csv(out_dir / "submission.csv", index=False)

    # 6. Generate <=10-page PDF report with 《作品说明单》 on pages 1-2 + companion .tex source
    rep_dir = ws / "report"
    rep_dir.mkdir(parents=True, exist_ok=True)
    page_texts = [
        (
            "《作品说明单》\n"
            "作品名称：2026 AI创新挑战赛·全球智能履约赛道 F4 包裹何时到 解决方案\n"
            "第一页：作品基本信息、赛题背景、核心亮点摘要与全流程架构概览。\n"
            "本方案围绕严格版主指标 A = ME + pen_ontime + pen_severe 与标准版指标 B = ME + pen_ontime，"
            "构建严格防泄漏时序切分验证体系、因果历史环节统计特征、右删失逆概率加权(IPCW)与多族分位数模型融合框架。"
        ),
        (
            "《作品说明单》（续）\n"
            "第二页：防泄漏合规声明、关键实验指标总结与交付物索引。\n"
            "验证集严格保留 100% 真实标签，训练集与历史统计严格执行 sign_time < t_cut，单包裹 43 个未来环节时间戳零泄漏。"
            "多轮迭代后，严格版指标 A 相比 Baseline 大幅下降并逼近验证集经验理论上界。"
        ),
        (
            "1. 赛题理解与目标权衡\n"
            "主指标 ME = |mean(T) - mean(y)| 与服务商级准时率罚分 pen_ontime (r_g >= 0.90) 及严重超时罚分 pen_severe (s_g <= 0.03) 存在非对称权衡；"
            "8 家服务商按等权求和计分，小样本高波动服务商 (LSP_0008, LSP_0004, LSP_0001) 需要针对性安全边际保护。标准版 B 与严格版 A 协同优化。"
        ),
        (
            "2. 防泄漏与数据洞察\n"
            "严格遵守 sign_time < t_cut 时间切分，43个环节时间戳严禁作为单包裹输入特征，仅用于历史聚合统计并安全处理 < issue_time 倒挂记录；"
            "针对测试集未见编码 CH_0051 (LSP_0001)、CH_0032 (LSP_0005)、329 个未见城市及邮编构建层级平滑先验回退与 2026-08-31 异常日处理。"
        ),
        (
            "3. 建模与校准方案\n"
            "多族分位数与分布模型融合 (GBDT 分位数、深度表格分位数神经网络、多模型加权集成) 输出条件分位数矩阵并经保序概率分布校准；"
            "结合分服务商拉格朗日对偶乘子与有限样本报童安全边际优化，在满足 SLA 约束下最小化均值偏差 ME。"
        ),
        (
            "4. 基线到最终方案迭代实验记录\n"
            "基线(Baseline) -> M2 因果特征与 IPCW -> M3 多族分位数模型融合与保序校准 -> M4 拉格朗日与报童优化最终收敛，"
            "各轮实验指标 ME、pen_ontime、pen_severe、B 与 A 均由 tools/score.py 验证，最终得分收敛且逼近经验理论上界。"
        ),
    ]
    build_mock_pdf(
        rep_dir / "F4_solution_report.pdf",
        num_pages=6,
        page_texts=page_texts,
        outlines=["《作品说明单》", "1. 赛题理解与目标权衡", "2. 防泄漏与数据洞察", "3. 建模与校准方案", "4. 实验迭代记录"],
    )
    (rep_dir / "F4_solution_report.tex").write_text(
        "\\documentclass{article}\n\\begin{document}\n" + "\n\n".join(page_texts) + "\n\\end{document}\n",
        encoding="utf-8",
    )
    return ws


# ---------------------------------------------------------------------------
# Shared Adapter & Deliverable Validation Helpers (Used Across Tiers 1-4)
# ---------------------------------------------------------------------------

CAT_COLS_17: tuple[str, ...] = SHARED_23_COLS[3:20]


def write_synthetic_category_maps(vocab_df: pd.DataFrame, proc_dir: Path) -> dict[str, Any]:
    """Build and write M1-compatible category_maps.json + shpp_post_no_map.parquet from vocab_df."""
    proc_dir = Path(proc_dir)
    proc_dir.mkdir(parents=True, exist_ok=True)
    columns_map: dict[str, dict[str, int]] = {}
    reverse_map: dict[str, dict[str, str]] = {}
    for col in CAT_COLS_17:
        if col in vocab_df.columns:
            s = vocab_df[col]
            vals = sorted({str(v) for v in s.dropna().tolist() if str(v) not in {"", "None", "nan", "<UNK>", "<MISSING>"}})
        else:
            vals = []
        if col == "lgs_company_nm":
            vals = sorted(set(vals) | set(CARRIERS_8))
        c_map: dict[str, int] = {"<UNK>": 0, "<MISSING>": 1}
        r_map: dict[str, str] = {"0": "<UNK>", "1": "<MISSING>"}
        for idx, val in enumerate(vals, start=2):
            c_map[val] = idx
            r_map[str(idx)] = val
        columns_map[col] = c_map
        reverse_map[col] = r_map

    if "shpp_post_no" in vocab_df.columns:
        sorted_post = sorted(
            {str(v) for v in vocab_df["shpp_post_no"].dropna().tolist() if str(v) not in {"", "None", "nan", "<UNK>", "<MISSING>"}}
        )
    else:
        sorted_post = []
    post_df = pd.DataFrame({
        "raw_code": pd.Series(sorted_post, dtype="string"),
        "id": np.arange(2, 2 + len(sorted_post), dtype=np.int32),
    })
    write_table_auto(post_df, proc_dir / "shpp_post_no_map.parquet")

    cat_maps: dict[str, Any] = {
        "version": 1,
        "special_ids": {"<UNK>": 0, "<MISSING>": 1},
        "first_valid_id": 2,
        "unk_id": 0,
        "lgs_company_nm": list(CARRIERS_8),
        "columns": columns_map,
        "reverse_columns": reverse_map,
        "shpp_post_no_external": {
            "map_file": "shpp_post_no_map.parquet",
            "unk_id": 0,
            "missing_id": 1,
            "first_valid_id": 2,
            "vocab_size_total": 2 + len(sorted_post),
        },
    }
    (proc_dir / "category_maps.json").write_text(
        json.dumps(cat_maps, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return cat_maps


def encode_df_with_category_maps(df: pd.DataFrame, cat_maps: dict[str, Any], proc_dir: Path) -> pd.DataFrame:
    """Encode string categorical columns (+ shpp_post_no) into M1-compatible int32 IDs."""
    out = df.copy()
    col_maps = cat_maps.get("columns", {})
    for col in CAT_COLS_17:
        if col not in out.columns or col not in col_maps:
            continue
        if pd.api.types.is_integer_dtype(out[col]):
            out[col] = out[col].astype(np.int32)
            continue
        mapping = col_maps[col]
        s = out[col]
        is_missing = s.isna() | (s.astype(str) == "")
        encoded = s.astype(str).map(mapping).fillna(0).astype(np.int32)
        out[col] = encoded.where(~is_missing, 1).astype(np.int32)

    if "shpp_post_no" in out.columns and not pd.api.types.is_integer_dtype(out["shpp_post_no"]):
        post_map_df = read_table_auto(proc_dir / "shpp_post_no_map.parquet")
        post_dict = dict(zip(post_map_df["raw_code"].astype(str), post_map_df["id"].astype(np.int32)))
        s = out["shpp_post_no"]
        is_missing = s.isna() | (s.astype(str) == "")
        encoded_p = s.astype(str).map(post_dict).fillna(0).astype(np.int32)
        out["shpp_post_no"] = encoded_p.where(~is_missing, 1).astype(np.int32)
    return out


def clone_config_with_paths(cfg_mod: Any, base_dir: Path):
    from types import SimpleNamespace

    base_dir = Path(base_dir)
    ns_dict: dict[str, Any] = {}
    if cfg_mod is not None:
        for attr in dir(cfg_mod):
            if attr.isupper():
                ns_dict[attr] = getattr(cfg_mod, attr)
    ns_dict["ROOT_DIR"] = base_dir
    ns_dict["PROJECT_ROOT"] = base_dir
    ns_dict["DATA_DIR"] = base_dir / "data"
    ns_dict["RAW_DIR"] = base_dir / "data" / "raw"
    ns_dict["RAW_PACKAGE_DIR"] = base_dir / "data" / "raw" / "F4_包裹何时到_资料包"
    ns_dict["PROCESSED_DIR"] = base_dir / "data" / "processed"
    ns_dict["TRAIN_CORE_PARQUET"] = base_dir / "data" / "processed" / "train_core.parquet"
    ns_dict["TRAIN_STAGES_PARQUET"] = base_dir / "data" / "processed" / "train_stages.parquet"
    ns_dict["TEST_PARQUET"] = base_dir / "data" / "processed" / "test.parquet"
    ns_dict["CATEGORY_MAPS_PATH"] = base_dir / "data" / "processed" / "category_maps.json"
    ns_dict["SHPP_POST_NO_MAP_PATH"] = base_dir / "data" / "processed" / "shpp_post_no_map.parquet"
    ns_dict["EXPERIMENTS_DIR"] = base_dir / "experiments"
    ns_dict["ARTIFACTS_DIR"] = base_dir / "experiments" / "artifacts"
    ns_dict["LEDGER_PATH"] = base_dir / "experiments" / "ledger.csv"
    ns_dict["OUTPUTS_DIR"] = base_dir / "outputs"
    ns_dict["SUBMISSION_PATH"] = base_dir / "outputs" / "submission.csv"
    ns_dict["REPORT_DIR"] = base_dir / "report"
    ns_dict["REPORT_PDF_PATH"] = base_dir / "report" / "F4_solution_report.pdf"
    ns_dict["TMP_DIR"] = base_dir / ".tmp"
    ns_dict["JOBLIB_TMP_DIR"] = base_dir / ".tmp" / "joblib"
    ns_dict["POLARS_TMP_DIR"] = base_dir / ".tmp" / "polars"
    return SimpleNamespace(**ns_dict)


def _features_expects_int32_schema(src_features: Any) -> bool:
    explicit = getattr(src_features, "EXPECTS_INT32_SCHEMA", None)
    if explicit is not None:
        return bool(explicit)

    import inspect
    try:
        src_text = inspect.getsource(src_features)
    except Exception:
        src_text = ""
    tokens = (
        "CATEGORY_MAPS",
        "category_maps",
        "MISSING_ID",
        "UNK_ID",
        "decode_column",
        "load_category_maps",
        "SHPP_POST_NO_MAP",
        "shpp_post_no_map",
        "reverse_columns",
        "is_integer_dtype",
        "int32",
    )
    if any(tok in src_text for tok in tokens):
        return True

    # Parity check against src.data_prep int32 Parquet schema (if real M1 data_prep is present)
    try:
        dp = import_target_src("src.data_prep")
        schema = getattr(dp, "TRAIN_CORE_SCHEMA", None)
        if schema is not None:
            import pyarrow as pa
            if "lgs_company_nm" in schema.names and schema.field("lgs_company_nm").type == pa.int32():
                return True
    except Exception:
        pass
    return False


def call_build_fold_datasets(
    src_features: Any,
    split_spec: Any,
    temp_dir: Path,
    train_core_df: pd.DataFrame,
    train_stages_df: pd.DataFrame,
    cfg_mod: Any = None,
):
    import inspect

    temp_dir = Path(temp_dir)
    proc_dir = temp_dir / "data" / "processed"
    proc_dir.mkdir(parents=True, exist_ok=True)
    cfg_ns = clone_config_with_paths(cfg_mod, temp_dir)

    fn = src_features.build_fold_datasets
    sig = inspect.signature(fn)
    params = sig.parameters

    # Build frozen category_maps.json from pre-cutoff rows so unseen val codes map to UNK=0
    t_cut_ts = pd.Timestamp(sp_get(split_spec, "t_cut"))
    pre_cut = train_core_df.loc[pd.to_datetime(train_core_df["sign_time"]) < t_cut_ts]
    vocab_df = pre_cut if len(pre_cut) > 0 else train_core_df
    cat_maps = write_synthetic_category_maps(vocab_df, proc_dir)

    core_for_call = (
        encode_df_with_category_maps(train_core_df, cat_maps, proc_dir)
        if _features_expects_int32_schema(src_features)
        else train_core_df
    )

    # Always write synthetic tables in temp_dir in case the implementation reads from config paths
    write_table_auto(core_for_call, proc_dir / "train_core.parquet")
    write_table_auto(train_stages_df, proc_dir / "train_stages.parquet")

    patch_attrs = (
        "ROOT_DIR",
        "PROJECT_ROOT",
        "DATA_DIR",
        "RAW_DIR",
        "RAW_PACKAGE_DIR",
        "PROCESSED_DIR",
        "TRAIN_CORE_PARQUET",
        "TRAIN_STAGES_PARQUET",
        "TEST_PARQUET",
        "CATEGORY_MAPS_PATH",
        "SHPP_POST_NO_MAP_PATH",
        "EXPERIMENTS_DIR",
        "ARTIFACTS_DIR",
        "LEDGER_PATH",
        "OUTPUTS_DIR",
        "SUBMISSION_PATH",
        "REPORT_DIR",
        "REPORT_PDF_PATH",
        "TMP_DIR",
        "JOBLIB_TMP_DIR",
        "POLARS_TMP_DIR",
    )
    saved_attrs: dict[str, Any] = {}
    if cfg_mod is not None:
        for attr in patch_attrs:
            if hasattr(cfg_mod, attr):
                saved_attrs[attr] = getattr(cfg_mod, attr)
                setattr(cfg_mod, attr, getattr(cfg_ns, attr))
    try:
        kwargs: dict[str, Any] = {}
        if "train_core_df" in params:
            kwargs["train_core_df"] = core_for_call
        if "train_stages_df" in params:
            kwargs["train_stages_df"] = train_stages_df
        if "cfg" in params:
            kwargs["cfg"] = cfg_ns
            res = fn(split_spec, **kwargs)
        elif "config" in params:
            kwargs["config"] = cfg_ns
            res = fn(split_spec, **kwargs)
        elif len(params) >= 2:
            res = fn(split_spec, cfg_ns, **kwargs)
        else:
            res = fn(split_spec)
    finally:
        if cfg_mod is not None:
            for attr, orig_val in saved_attrs.items():
                setattr(cfg_mod, attr, orig_val)

    (X_tr, y_tr, w_tr, meta_tr), (X_val, y_val, meta_val) = res
    X_tr_df = to_pandas_df(X_tr) if not isinstance(X_tr, np.ndarray) else pd.DataFrame(X_tr)
    X_val_df = to_pandas_df(X_val) if not isinstance(X_val, np.ndarray) else pd.DataFrame(X_val)
    meta_tr_df = to_pandas_df(meta_tr)
    meta_val_df = to_pandas_df(meta_val)
    # If implementation returned integer-encoded lgs_company_nm in meta, preserve a decoded copy helper?
    # Note: decode only if string carrier is missing and reverse_columns maps it cleanly.
    for m_df in (meta_tr_df, meta_val_df):
        if "lgs_company_nm" in m_df.columns and pd.api.types.is_integer_dtype(m_df["lgs_company_nm"]):
            rev = cat_maps.get("reverse_columns", {}).get("lgs_company_nm", {})
            if rev:
                m_df["lgs_company_nm"] = m_df["lgs_company_nm"].map(lambda v: rev.get(str(int(v)), "<UNK>"))

    return (
        (X_tr_df, np.asarray(y_tr, dtype=float), np.asarray(w_tr, dtype=float), meta_tr_df),
        (X_val_df, np.asarray(y_val, dtype=float), meta_val_df),
    )


def make_cdf_evaluator(cal_mod: Any, Q: np.ndarray, tau_grid: np.ndarray):
    """Build monotone CDF evaluator via src.calibrate.build_monotone_cdf_evaluator (required in full mode)."""
    if cal_mod is not None and hasattr(cal_mod, "build_monotone_cdf_evaluator"):
        return cal_mod.build_monotone_cdf_evaluator(Q, tau_grid)
    if get_context().mode != "preflight":
        raise AssertionError("src.calibrate.build_monotone_cdf_evaluator is required in full mode")
    Q_rep = np.sort(np.asarray(Q, dtype=float), axis=1)
    Q_rep = np.maximum(Q_rep, 1.0)
    taus = np.asarray(tau_grid, dtype=float)

    def _eval(t_query: np.ndarray) -> np.ndarray:
        tq = np.asarray(t_query, dtype=float)
        if tq.ndim == 0:
            tq_2d = np.full((Q_rep.shape[0], 1), float(tq))
        elif tq.ndim == 1:
            tq_2d = tq[:, None] if len(tq) == Q_rep.shape[0] else np.broadcast_to(tq[None, :], (Q_rep.shape[0], len(tq)))
        else:
            tq_2d = tq
        out = np.empty_like(tq_2d, dtype=float)
        for i in range(Q_rep.shape[0]):
            out[i] = np.interp(tq_2d[i], Q_rep[i], taus, left=0.0, right=1.0)
        res = out[:, 0] if tq.ndim <= 1 and len(out) == tq_2d.shape[0] and tq_2d.shape[1] == 1 else out
        return np.clip(res, 0.0, 1.0)

    return _eval


def discover_model_modules(target_root: Path | None = None, include_ensemble: bool = True) -> list[tuple[str, Any]]:
    """Discover quantile model modules under src/models/ (and optional src/ensemble.py)."""
    root = (target_root or get_context().target_root).resolve()
    models_dir = root / "src" / "models"
    priority = ("hgbr", "lgbm", "gbdt", "xgboost", "catboost", "torch_nn", "ensemble")
    cand_names: list[str] = []
    if models_dir.exists():
        stems = [
            p.stem
            for p in sorted(models_dir.glob("*.py"))
            if p.stem != "__init__" and not p.stem.startswith("_")
        ]
        for p_name in priority:
            if p_name in stems and p_name not in cand_names:
                cand_names.append(p_name)
        for s in stems:
            if s not in cand_names:
                cand_names.append(s)

    found: list[tuple[str, Any]] = []
    for stem in cand_names:
        if not include_ensemble and stem == "ensemble":
            continue
        try:
            mod = import_target_src(f"src.models.{stem}", root=root)
        except Exception:
            continue
        if (
            hasattr(mod, "fit_predict_quantiles")
            or hasattr(mod, "predict_quantiles")
            or hasattr(mod, "fit_predict")
        ):
            found.append((stem, mod))

    if include_ensemble and (root / "src" / "ensemble.py").exists():
        try:
            ens_mod = import_target_src("src.ensemble", root=root)
            if any(hasattr(ens_mod, attr) for attr in ("fit_predict_quantiles", "blend_quantiles", "ensemble_quantiles")):
                found.append(("src.ensemble", ens_mod))
        except Exception:
            pass
    return found


def call_fit_predict_quantiles(
    mod: Any,
    X_tr: pd.DataFrame | np.ndarray,
    y_tr: np.ndarray,
    w_tr: np.ndarray | None,
    X_ev: pd.DataFrame | np.ndarray,
    tau_grid: np.ndarray | list[float] | tuple[float, ...] | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Invoke a quantile model module's fit_predict_quantiles (or predict_quantiles) adapter."""
    import inspect

    X_tr_num = X_tr.select_dtypes(include=[np.number]) if isinstance(X_tr, pd.DataFrame) else X_tr
    X_ev_num = X_ev.select_dtypes(include=[np.number]) if isinstance(X_ev, pd.DataFrame) else X_ev
    taus = np.asarray(tau_grid if tau_grid is not None else [0.10, 0.50, 0.90, 0.97], dtype=float)

    if hasattr(mod, "fit_predict_quantiles"):
        fn = mod.fit_predict_quantiles
        sig = inspect.signature(fn)
        params = sig.parameters
        kwargs: dict[str, Any] = {}
        if "tau_grid" in params:
            kwargs["tau_grid"] = taus
        elif "taus" in params:
            kwargs["taus"] = taus
        elif "quantiles" in params:
            kwargs["quantiles"] = taus
        if "seed" in params:
            kwargs["seed"] = seed
        elif "random_state" in params:
            kwargs["random_state"] = seed
        param_list = list(params.keys())
        has_weight_param = any(k in params for k in ("w_train", "sample_weight", "w"))
        if has_weight_param and len(param_list) >= 4 and param_list[2] in ("w_train", "sample_weight", "w"):
            out = fn(X_tr_num, y_tr, w_tr, X_ev_num, **kwargs)
        elif has_weight_param:
            for wk in ("w_train", "sample_weight", "w"):
                if wk in params:
                    kwargs[wk] = w_tr
                    break
            out = fn(X_tr_num, y_tr, X_ev_num, **kwargs)
        else:
            out = fn(X_tr_num, y_tr, X_ev_num, **kwargs)
    elif hasattr(mod, "fit") and hasattr(mod, "predict_quantiles"):
        fitted = mod.fit(X_tr_num, y_tr, sample_weight=w_tr)
        out = mod.predict_quantiles(fitted, X_ev_num, tau_grid=taus)
    elif hasattr(mod, "predict_quantiles"):
        out = mod.predict_quantiles(X_tr_num, y_tr, w_tr, X_ev_num, tau_grid=taus)
    else:
        raise AttributeError(f"Module {mod} does not expose fit_predict_quantiles or predict_quantiles")

    if isinstance(out, dict):
        for key in ("Q", "quantiles", "Q_eval", "Q_pred"):
            if key in out:
                out = out[key]
                break
    return np.asarray(out, dtype=float)


def call_compute_empirical_lower_bound(
    bounds_mod: Any,
    y_true: np.ndarray,
    T_min: np.ndarray,
    g: np.ndarray | None = None,
) -> dict[str, Any]:
    import inspect

    fn = bounds_mod.compute_empirical_lower_bound
    params = inspect.signature(fn).parameters
    kwargs: dict[str, Any] = {}
    if "g" in params and g is not None:
        kwargs["g"] = g
    elif "carriers" in params and g is not None:
        kwargs["carriers"] = g
    elif "lgs_company_nm" in params and g is not None:
        kwargs["lgs_company_nm"] = g
    return dict(fn(np.asarray(y_true, dtype=float), np.asarray(T_min, dtype=float), **kwargs))


def is_nonnegative_stage_stat_col(col_name: str) -> bool:
    cl = str(col_name).lower()
    if any(ex in cl for ex in ("delta", "diff", "ratio", "zscore", "trend", "residual", "skew", "rel")):
        return False
    return any(k in cl for k in ("dur", "mean", "std", "p50", "p90", "p95", "count", "cnt", "hours", "time"))


def call_calibrate_and_optimize(
    cal_mod: Any,
    Q_oof: np.ndarray,
    tau_grid: np.ndarray,
    mu_oof: np.ndarray,
    meta_oof: pd.DataFrame,
    y_oof: np.ndarray,
    Q_tgt: np.ndarray,
    mu_tgt: np.ndarray,
    meta_tgt: pd.DataFrame,
    cfg: Any = None,
) -> np.ndarray:
    """Invoke src.calibrate.calibrate_and_optimize supporting both dict and callable CDF inputs."""
    import inspect

    fn = cal_mod.calibrate_and_optimize
    params = inspect.signature(fn).parameters
    dict_oof = {"Q": Q_oof, "tau_grid": tau_grid, "mu_hat": mu_oof}
    dict_tgt = {"Q": Q_tgt, "tau_grid": tau_grid, "mu_hat": mu_tgt}

    def _invoke(c_oof, c_tgt):
        if "config" in params or "cfg" in params or len(params) >= 6:
            return np.asarray(fn(c_oof, meta_oof, y_oof, c_tgt, meta_tgt, cfg), dtype=float)
        return np.asarray(fn(c_oof, meta_oof, y_oof, c_tgt, meta_tgt), dtype=float)

    try:
        return _invoke(dict_oof, dict_tgt)
    except (TypeError, KeyError, AttributeError):
        ev_oof = make_cdf_evaluator(cal_mod, Q_oof, tau_grid)
        ev_tgt = make_cdf_evaluator(cal_mod, Q_tgt, tau_grid)
        return _invoke(ev_oof, ev_tgt)


def discover_oof_artifacts(artifacts_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    artifacts_dir = Path(artifacts_dir)
    if not artifacts_dir.exists():
        raise FileNotFoundError(f"Artifacts dir missing: {artifacts_dir}")

    def _rank_key(p: Path) -> tuple[int, float, str]:
        name = p.name.lower()
        try:
            neg_mtime = -float(p.stat().st_mtime)
        except OSError:
            neg_mtime = 0.0
        if "final" in name or "calibrated" in name:
            return (0, neg_mtime, name)
        if "baseline" in name or name.startswith("base_"):
            return (3, neg_mtime, name)
        if "oof" in name or "val" in name or "holdout" in name:
            return (1, neg_mtime, name)
        return (2, neg_mtime, name)

    candidates = sorted(
        [p for p in artifacts_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".csv", ".parquet"}],
        key=_rank_key,
    )
    if not candidates:
        raise FileNotFoundError(f"No CSV/Parquet OOF artifacts found in {artifacts_dir}")

    def _safe_cols(p: Path) -> list[str]:
        if p.suffix.lower() == ".csv":
            return list(pd.read_csv(p, nrows=0).columns)
        cols, _ = read_parquet_schema_and_count(p)
        return cols

    combined_files: list[Path] = []
    truth_files: list[Path] = []
    pred_files: list[Path] = []
    for p in candidates:
        cols = set(_safe_cols(p))
        if {"pkg_no", "lgs_company_nm", "y_total_hours", "pred_hours"}.issubset(cols):
            combined_files.append(p)
        elif {"pkg_no", "lgs_company_nm", "y_total_hours"}.issubset(cols):
            truth_files.append(p)
        elif {"pkg_no", "pred_hours"}.issubset(cols):
            pred_files.append(p)

    best_combined_rank = _rank_key(combined_files[0])[0] if combined_files else 999
    best_pair_rank = max(_rank_key(truth_files[0])[0], _rank_key(pred_files[0])[0]) if (truth_files and pred_files) else 999

    if combined_files and best_combined_rank <= best_pair_rank:
        df = read_table_auto(combined_files[0])
        return (
            df[["pkg_no", "lgs_company_nm", "y_total_hours"]].copy(),
            df[["pkg_no", "pred_hours"]].copy(),
        )

    if truth_files and pred_files:
        t_df = read_table_auto(truth_files[0], columns=["pkg_no", "lgs_company_nm", "y_total_hours"])
        p_df = read_table_auto(pred_files[0], columns=["pkg_no", "pred_hours"])
        return t_df, p_df

    raise FileNotFoundError(
        f"Could not match OOF truth (pkg_no,lgs_company_nm,y_total_hours) and pred (pkg_no,pred_hours) in {artifacts_dir}"
    )


def validate_ledger_df(df: pd.DataFrame, min_rows: int = 2) -> tuple[bool, list[str]]:
    errs: list[str] = []
    required = {"ME", "pen_ontime", "pen_severe", "B", "A"}
    missing = required - set(df.columns)
    if missing:
        errs.append(f"Missing ledger columns: {sorted(missing)}")
        return False, errs
    if len(df) < min_rows:
        errs.append(f"Ledger has {len(df)} rows; expected >= {min_rows}")
        return False, errs

    num = df[["ME", "pen_ontime", "pen_severe", "B", "A"]].apply(pd.to_numeric, errors="coerce")
    if num.isna().any().any():
        errs.append("Ledger contains non-numeric or NaN metric values")
        return False, errs
    if not np.isfinite(num.to_numpy()).all():
        errs.append("Ledger contains non-finite metric values")
    if (num < 0).any().any():
        errs.append("Ledger contains negative metric values")

    b_diff = (num["B"] - (num["ME"] + num["pen_ontime"])).abs().max()
    a_diff = (num["A"] - (num["B"] + num["pen_severe"])).abs().max()
    if b_diff > 1e-3:
        errs.append(f"Ledger algebraic mismatch B != ME + pen_ontime (max diff={b_diff})")
    if a_diff > 1e-3:
        errs.append(f"Ledger algebraic mismatch A != B + pen_severe (max diff={a_diff})")

    a_base = float(num["A"].iloc[0])
    a_final = float(num["A"].iloc[-1])
    a_best = float(num["A"].min())
    if not (a_final < a_base or a_best < a_base):
        errs.append(f"No Baseline-to-Final A improvement (baseline={a_base}, final={a_final})")
    if a_final >= a_base:
        errs.append(f"Final row A ({a_final}) is not strictly lower than baseline A ({a_base})")

    return len(errs) == 0, errs


def validate_report_deliverable(
    report_dir: Path,
    pdf_filename: str = "F4_solution_report.pdf",
    *,
    require_current: bool = False,
) -> tuple[bool, list[str], dict[str, Any]]:
    report_dir = Path(report_dir)
    pdf_path = report_dir / pdf_filename
    info = inspect_pdf(pdf_path)
    errs: list[str] = []
    if require_current:
        status_file = report_dir / "report_status.json"
        try:
            report_status = json.loads(status_file.read_text(encoding="utf-8"))
            if report_status.get("artifact_state") != "CURRENT":
                errs.append("STALE report: current verified training/prediction evidence required")
            from report.artifact_status import load_report_evidence
            evidence = load_report_evidence(report_dir.parent)
            if evidence["status"] != "CURRENT":
                errs.append("STALE report: source/input/output manifests do not verify")
        except (OSError, ValueError, ImportError) as exc:
            errs.append(f"STALE report status unavailable: {exc}")
    if not info.get("valid_pdf"):
        errs.extend(info.get("errors", ["Invalid PDF"]))
        return False, errs, info

    pages = int(info.get("page_count", 0))
    if not (1 <= pages <= 10):
        errs.append(f"PDF page count {pages} violates 1 <= pages <= 10")

    pages_text = info.get("pages_text", [])
    p12_text = "\n".join(pages_text[:2]) if pages_text else ""
    if "作品说明单" not in re.sub(r"\s+", "", p12_text):
        errs.append("Pages 1-2 must reserve/contain '《作品说明单》' (作品说明单)")

    src_exts = {".tex", ".md", ".py", ".typ", ".docx", ".html"}
    src_files = [p for p in report_dir.rglob("*") if p.is_file() and p.suffix.lower() in src_exts] if report_dir.exists() else []
    if not src_files:
        errs.append(f"No report source files ({sorted(src_exts)}) found in {report_dir}")

    body_text = "\n".join(pages_text)
    bad_chars = [
        ch
        for page_t in pages_text
        for ch in page_t
        if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\n\r\t\f")
    ]
    if bad_chars:
        errs.append(
            f"PDF extracted page text contains {len(bad_chars)} replacement/control characters (e.g. {bad_chars[0]!r})"
        )

    extracted_non_ws = len(re.sub(r"\s+", "", body_text))
    backend = str(info.get("backend", ""))
    is_text_capable = backend in {"pypdf", "pypdf_subprocess", "fitz"} or (
        backend == "pure_python" and bool(info.get("has_text_streams", True))
    )
    if is_text_capable and extracted_non_ws < 500:
        errs.append(
            f"PDF extracted body text too short ({extracted_non_ws} non-ws chars < 500) using backend={backend}; stub/blank PDF rejected"
        )
        return False, errs, info
    if not is_text_capable and extracted_non_ws < 80:
        errs.append(
            f"Blank/unreadable PDF rejected ({extracted_non_ws} non-ws chars < 80, backend={backend}, has_text_streams={info.get('has_text_streams')})"
        )
        return False, errs, info

    searchable = body_text

    required_groups = [
        ("metrics", ["ME", "pen_ontime", "pen_severe", "严格版", "标准版", "90%"]),
        ("iterations", ["基线", "Baseline", "baseline", "迭代"]),
        ("calibration", ["校准", "calibrat", "分位数", "quantile", "拉格朗日", "Lagrangian"]),
        ("antileakage", ["防泄漏", "泄漏", "sign_time", "t_cut", "环节"]),
    ]
    for grp_name, kws in required_groups:
        if not any(kw in searchable for kw in kws):
            errs.append(f"Report missing required topic coverage ({grp_name}: any of {kws})")

    return len(errs) == 0, errs, info

