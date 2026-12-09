from __future__ import annotations

import argparse
import gc
import json
import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src import config

TEST_COLS: tuple[str, ...] = (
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

CAT_COLS_17: tuple[str, ...] = (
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
)

POST_COL: str = "shpp_post_no"

STAGE_TIME_COLS: tuple[str, ...] = (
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

EMPTY_STAGE_COLS: frozenset[str] = frozenset(
    {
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
    }
)

TRAIN_CORE_COLS: tuple[str, ...] = TEST_COLS + ("sign_time", "y_total_hours")
TRAIN_STAGES_COLS: tuple[str, ...] = ("pkg_no", "pay_time") + STAGE_TIME_COLS

ZIP_TRAIN_MEMBER: str = "F4_包裹何时到_资料包/data/train_202608_0920.csv"
ZIP_TEST_MEMBER: str = "F4_包裹何时到_资料包/data/test_202609.csv"

UNK_TOKEN: str = "<UNK>"
MISSING_TOKEN: str = "<MISSING>"
UNK_ID: int = 0
MISSING_ID: int = 1
FIRST_VALID_ID: int = 2

DEFAULT_CHUNKSIZE: int = 150_000

ZIP_DOC_MEMBERS = frozenset(
    "F4_包裹何时到_资料包/" + name
    for name in (
        "README.md", "赛题.md", "test_202609_字段说明.md",
        "train_202608_0920_字段说明.md", "tools/score.py",
    )
)
MAX_DOC_BYTES = 4 * 1024 * 1024
MAX_DOC_TOTAL_BYTES = 16 * 1024 * 1024


def _build_core_schema(include_train_targets: bool) -> pa.Schema:
    fields = [
        pa.field("pkg_no", pa.string(), nullable=False),
        pa.field("pkg_goods_cnt", pa.int32(), nullable=False),
        pa.field("weight", pa.float32(), nullable=False),
    ]
    for col in CAT_COLS_17:
        fields.append(pa.field(col, pa.int32(), nullable=False))
    fields.append(pa.field(POST_COL, pa.int32(), nullable=False))
    fields.append(pa.field("pay_time", pa.timestamp("ms"), nullable=False))
    fields.append(pa.field("issue_time", pa.timestamp("ms"), nullable=False))
    if include_train_targets:
        fields.append(pa.field("sign_time", pa.timestamp("ms"), nullable=False))
        fields.append(pa.field("y_total_hours", pa.float64(), nullable=False))
    return pa.schema(fields)


def _build_stages_schema() -> pa.Schema:
    fields = [
        pa.field("pkg_no", pa.string(), nullable=False),
        pa.field("pay_time", pa.timestamp("ms"), nullable=False),
    ]
    for col in STAGE_TIME_COLS:
        fields.append(pa.field(col, pa.timestamp("ms"), nullable=True))
    return pa.schema(fields)


TRAIN_CORE_SCHEMA: pa.Schema = _build_core_schema(include_train_targets=True)
TEST_SCHEMA: pa.Schema = _build_core_schema(include_train_targets=False)
TRAIN_STAGES_SCHEMA: pa.Schema = _build_stages_schema()
POST_MAP_SCHEMA: pa.Schema = pa.schema(
    [
        pa.field("raw_code", pa.string(), nullable=False),
        pa.field("id", pa.int32(), nullable=False),
    ]
)


def extract_raw_docs(
    zip_path: Path | None = None,
    raw_dir: Path | None = None,
) -> list[Path]:
    """Extract only the five known support files from a trusted competition ZIP.

    Enforce path, duplicate and decompressed-size boundaries before publishing files.
    This validates archive structure, not the authenticity of the competition package.
    """
    zpath = Path(zip_path or config.ZIP_PATH)
    rdir = Path(raw_dir or config.RAW_DIR)
    rdir.mkdir(parents=True, exist_ok=True)
    rdir_resolved = rdir.resolve()

    extracted: list[Path] = []
    with zipfile.ZipFile(zpath, "r") as zf:
        selected = []
        seen: set[str] = set()
        total_bytes = 0
        for info in zf.infolist():
            if info.is_dir():
                continue
            dest = (rdir_resolved / info.filename).resolve()
            if not dest.is_relative_to(rdir_resolved):
                raise RuntimeError(f"Unsafe zip member path: {info.filename}")
            if info.filename not in ZIP_DOC_MEMBERS:
                continue
            if info.filename in seen:
                raise ValueError(f"Duplicate support file: {info.filename}")
            seen.add(info.filename)
            total_bytes += info.file_size
            if info.file_size > MAX_DOC_BYTES or total_bytes > MAX_DOC_TOTAL_BYTES:
                raise ValueError(f"Support file size limit exceeded: {info.filename}")
            selected.append((info, dest))

        for info, dest in selected:
            dest.parent.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(prefix=".extract_", dir=dest.parent)
            try:
                written = 0
                with os.fdopen(fd, "wb") as dst_f, zf.open(info, "r") as src_f:
                    while True:
                        buf = src_f.read(65536)
                        if not buf:
                            break
                        written += len(buf)
                        if written > MAX_DOC_BYTES:
                            raise ValueError(f"Support file size limit exceeded: {info.filename}")
                        dst_f.write(buf)
                os.replace(temp_name, dest)
            finally:
                if os.path.exists(temp_name):
                    os.unlink(temp_name)
            extracted.append(dest)
    return extracted


def _encode_post_array(values: pd.Series, post_bytes: np.ndarray) -> np.ndarray:
    """Encode raw shpp_post_no strings into int32 IDs (0=<UNK>, 1=<MISSING>, >=2 sorted)."""
    raw = values.to_numpy()
    out = np.zeros(len(raw), dtype=np.int32)
    is_missing = pd.isna(values).to_numpy() | (raw == "")
    out[is_missing] = MISSING_ID

    non_missing_idx = np.flatnonzero(~is_missing)
    if len(non_missing_idx) == 0 or len(post_bytes) == 0:
        return out

    max_width = post_bytes.itemsize
    non_missing_vals = raw[non_missing_idx]
    # Filter by byte width first to prevent fixed-width truncation collisions
    fit_mask = np.fromiter((len(str(v).encode("utf-8")) <= max_width for v in non_missing_vals), dtype=bool, count=len(non_missing_vals))
    if not fit_mask.any():
        return out

    fit_idx = non_missing_idx[fit_mask]
    fit_strs = [str(v) for v in non_missing_vals[fit_mask]]
    b_vals = np.array(fit_strs, dtype=post_bytes.dtype)

    pos = np.searchsorted(post_bytes, b_vals)
    in_bounds = pos < len(post_bytes)
    safe_pos = np.minimum(pos, len(post_bytes) - 1)
    matched = in_bounds & (post_bytes[safe_pos] == b_vals)
    out[fit_idx[matched]] = (pos[matched] + FIRST_VALID_ID).astype(np.int32)
    return out


def encode_categorical_chunk(
    df: pd.DataFrame,
    cat_maps: dict[str, Any],
    post_bytes: np.ndarray | None = None,
) -> pd.DataFrame:
    """Encode standard categorical columns (and optionally shpp_post_no) using frozen maps."""
    out = df.copy()
    col_maps = cat_maps.get("columns", {})
    for col, mapping in col_maps.items():
        if col not in out.columns:
            continue
        s = out[col]
        # Treat empty strings and NaN/None identically as <MISSING>
        is_missing = s.isna() | (s.astype(str) == "")
        encoded = s.astype(str).map(mapping).fillna(UNK_ID).astype(np.int32)
        encoded = encoded.where(~is_missing, MISSING_ID).astype(np.int32)
        out[col] = encoded

    if POST_COL in out.columns and post_bytes is not None:
        out[POST_COL] = _encode_post_array(out[POST_COL], post_bytes)
    return out


def decode_column(
    ids: pd.Series | np.ndarray,
    col_name: str,
    cat_maps: dict[str, Any],
) -> list[str]:
    """Decode encoded integer IDs back to string labels for a standard categorical column."""
    rev = cat_maps["reverse_columns"][col_name]
    return [rev.get(str(int(v)), UNK_TOKEN) for v in np.asarray(ids)]


def load_category_maps(processed_dir: Path | None = None) -> dict[str, Any]:
    """Load category_maps.json from processed_dir."""
    pdir = Path(processed_dir or config.PROCESSED_DIR)
    path = pdir / "category_maps.json"
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_shpp_post_no_bytes(processed_dir: Path | None = None) -> np.ndarray:
    """Load sorted shpp_post_no vocabulary as fixed-width ASCII byte array for searchsorted."""
    pdir = Path(processed_dir or config.PROCESSED_DIR)
    map_path = pdir / "shpp_post_no_map.parquet"
    table = pq.read_table(map_path, columns=["raw_code"])
    codes = table["raw_code"].to_pylist()
    if not codes:
        return np.array([], dtype="S1")
    max_len = max(len(c.encode("utf-8")) for c in codes)
    return np.array(codes, dtype=f"S{max_len}")


def _parse_timestamp_arrow(series: pd.Series, nullable: bool) -> pa.Array:
    """Convert YYYY-MM-DD HH:MM:SS string Series (with '' as null) to pa.timestamp('ms')."""
    if len(series) == 0:
        return pa.array([], type=pa.timestamp("ms"))
    is_empty = series == ""
    if is_empty.all():
        if not nullable:
            raise ValueError(f"Non-nullable timestamp column {series.name!r} is all empty")
        return pa.nulls(len(series), type=pa.timestamp("ms"))
    if is_empty.any():
        if not nullable:
            raise ValueError(f"Non-nullable timestamp column {series.name!r} contains empty strings")
        cleaned = series.mask(is_empty, None)
    else:
        cleaned = series
    dt = pd.to_datetime(cleaned, format="%Y-%m-%d %H:%M:%S", errors="raise").astype("datetime64[ms]")
    return pa.array(dt, type=pa.timestamp("ms"), from_pandas=True)


def _encode_chunk_categories(
    chunk: pd.DataFrame,
    cat_maps: dict[str, Any],
    post_bytes: np.ndarray,
) -> dict[str, np.ndarray]:
    col_maps = cat_maps["columns"]
    encoded: dict[str, np.ndarray] = {}
    for col in CAT_COLS_17:
        mapping = col_maps[col]
        s = chunk[col]
        # In Pass 2/3, csv is read with keep_default_na=False, na_filter=False, dtype=str
        # mapping already contains "" -> 1 (<MISSING>) if we don't map "" directly, or explicitly set "" -> 1
        arr = s.map(mapping).fillna(UNK_ID).to_numpy(dtype=np.int32)
        arr[s.to_numpy() == ""] = MISSING_ID
        encoded[col] = arr
    encoded[POST_COL] = _encode_post_array(chunk[POST_COL], post_bytes)
    return encoded


def _build_train_vocabularies(
    zip_path: Path,
    cat_maps_path: Path,
    post_map_path: Path,
    chunksize: int,
) -> tuple[dict[str, Any], np.ndarray]:
    """Pass 1: stream train CSV categorical columns to build deterministic frozen maps."""
    vocab_sets: dict[str, set[str]] = {col: set() for col in CAT_COLS_17}
    post_set: set[str] = set()
    usecols = list(CAT_COLS_17) + [POST_COL]

    with zipfile.ZipFile(zip_path, "r") as zf:
        with zf.open(ZIP_TRAIN_MEMBER, "r") as f:
            reader = pd.read_csv(
                f,
                usecols=usecols,
                dtype=str,
                keep_default_na=False,
                na_filter=False,
                chunksize=chunksize,
            )
            for chunk in reader:
                for col in CAT_COLS_17:
                    uniq = chunk[col].unique()
                    vocab_sets[col].update(v for v in uniq if v != "")
                post_uniq = chunk[POST_COL].unique()
                post_set.update(v for v in post_uniq if v != "")

    columns_map: dict[str, dict[str, int]] = {}
    reverse_map: dict[str, dict[str, str]] = {}
    for col in CAT_COLS_17:
        sorted_vals = sorted(vocab_sets[col])
        c_map: dict[str, int] = {UNK_TOKEN: UNK_ID, MISSING_TOKEN: MISSING_ID}
        r_map: dict[str, str] = {str(UNK_ID): UNK_TOKEN, str(MISSING_ID): MISSING_TOKEN}
        for idx, val in enumerate(sorted_vals, start=FIRST_VALID_ID):
            c_map[val] = idx
            r_map[str(idx)] = val
        columns_map[col] = c_map
        reverse_map[col] = r_map
    del vocab_sets

    sorted_post = sorted(post_set)
    del post_set
    gc.collect()

    n_post = len(sorted_post)
    max_post_len = max((len(x.encode("utf-8")) for x in sorted_post), default=1)
    post_bytes = np.array(sorted_post, dtype=f"S{max_post_len}")

    post_tmp = post_map_path.with_suffix(".parquet.tmp")
    post_ids = np.arange(FIRST_VALID_ID, FIRST_VALID_ID + n_post, dtype=np.int32)
    post_table = pa.table(
        {
            "raw_code": pa.array(sorted_post, type=pa.string()),
            "id": pa.array(post_ids, type=pa.int32()),
        },
        schema=POST_MAP_SCHEMA,
    )
    del sorted_post, post_ids
    pq.write_table(
        post_table,
        post_tmp,
        compression="zstd",
        compression_level=3,
        use_dictionary=["raw_code"],
    )
    del post_table
    os.replace(post_tmp, post_map_path)
    gc.collect()

    cat_maps: dict[str, Any] = {
        "version": 1,
        "special_ids": {UNK_TOKEN: UNK_ID, MISSING_TOKEN: MISSING_ID},
        "first_valid_id": FIRST_VALID_ID,
        "columns": columns_map,
        "reverse_columns": reverse_map,
        "shpp_post_no_external": {
            "map_file": post_map_path.name,
            "unk_id": UNK_ID,
            "missing_id": MISSING_ID,
            "first_valid_id": FIRST_VALID_ID,
            "vocab_size_total": FIRST_VALID_ID + n_post,
        },
    }
    cat_tmp = cat_maps_path.with_suffix(".json.tmp")
    with open(cat_tmp, "w", encoding="utf-8") as f:
        json.dump(cat_maps, f, ensure_ascii=False, indent=2)
    os.replace(cat_tmp, cat_maps_path)
    return cat_maps, post_bytes


def _stream_train_to_parquet(
    zip_path: Path,
    train_core_path: Path,
    train_stages_path: Path,
    cat_maps: dict[str, Any],
    post_bytes: np.ndarray,
    chunksize: int,
) -> int:
    """Pass 2: stream train CSV once into train_core.parquet and train_stages.parquet."""
    core_tmp = train_core_path.with_suffix(".parquet.tmp")
    stages_tmp = train_stages_path.with_suffix(".parquet.tmp")
    for p in (core_tmp, stages_tmp):
        if p.exists():
            p.unlink()

    core_writer = pq.ParquetWriter(
        core_tmp,
        TRAIN_CORE_SCHEMA,
        compression="zstd",
        compression_level=3,
        use_dictionary=["pkg_no"],
    )
    stages_writer = pq.ParquetWriter(
        stages_tmp,
        TRAIN_STAGES_SCHEMA,
        compression="zstd",
        compression_level=3,
        use_dictionary=["pkg_no"],
    )

    total_rows = 0
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            with zf.open(ZIP_TRAIN_MEMBER, "r") as f:
                reader = pd.read_csv(
                    f,
                    dtype=str,
                    keep_default_na=False,
                    na_filter=False,
                    chunksize=chunksize,
                )
                for chunk_idx, chunk in enumerate(reader):
                    total_rows += len(chunk)
                    pkg_arr = pa.array(chunk["pkg_no"].to_numpy(), type=pa.string())
                    goods_arr = pa.array(chunk["pkg_goods_cnt"].astype(np.int32).to_numpy(), type=pa.int32())
                    weight_arr = pa.array(chunk["weight"].astype(np.float32).to_numpy(), type=pa.float32())
                    cat_encoded = _encode_chunk_categories(chunk, cat_maps, post_bytes)

                    pay_arr = _parse_timestamp_arrow(chunk["pay_time"], nullable=False)
                    issue_arr = _parse_timestamp_arrow(chunk["issue_time"], nullable=False)
                    sign_arr = _parse_timestamp_arrow(chunk["sign_time"], nullable=False)
                    y_arr = pa.array(chunk["y_total_hours"].astype(np.float64).to_numpy(), type=pa.float64())

                    core_arrays: list[pa.Array] = [pkg_arr, goods_arr, weight_arr]
                    for col in CAT_COLS_17:
                        core_arrays.append(pa.array(cat_encoded[col], type=pa.int32()))
                    core_arrays.append(pa.array(cat_encoded[POST_COL], type=pa.int32()))
                    core_arrays.extend([pay_arr, issue_arr, sign_arr, y_arr])
                    core_table = pa.Table.from_arrays(core_arrays, schema=TRAIN_CORE_SCHEMA)
                    core_writer.write_table(core_table)
                    del core_arrays, core_table, goods_arr, weight_arr, cat_encoded, issue_arr, y_arr

                    stage_arrays: list[pa.Array] = [pkg_arr, pay_arr]
                    for col in STAGE_TIME_COLS:
                        if col == "sign_time":
                            stage_arrays.append(sign_arr)
                        else:
                            stage_arrays.append(_parse_timestamp_arrow(chunk[col], nullable=True))
                    stages_table = pa.Table.from_arrays(stage_arrays, schema=TRAIN_STAGES_SCHEMA)
                    stages_writer.write_table(stages_table)
                    del stage_arrays, stages_table, pkg_arr, pay_arr, sign_arr, chunk

                    if (chunk_idx + 1) % 5 == 0:
                        gc.collect()
    finally:
        core_writer.close()
        stages_writer.close()

    os.replace(core_tmp, train_core_path)
    os.replace(stages_tmp, train_stages_path)
    gc.collect()
    return total_rows


def _stream_test_to_parquet(
    zip_path: Path,
    test_path: Path,
    cat_maps: dict[str, Any],
    post_bytes: np.ndarray,
    chunksize: int,
) -> int:
    """Pass 3: stream test CSV into test.parquet using frozen vocabularies."""
    test_tmp = test_path.with_suffix(".parquet.tmp")
    if test_tmp.exists():
        test_tmp.unlink()

    writer = pq.ParquetWriter(
        test_tmp,
        TEST_SCHEMA,
        compression="zstd",
        compression_level=3,
        use_dictionary=["pkg_no"],
    )

    total_rows = 0
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            with zf.open(ZIP_TEST_MEMBER, "r") as f:
                reader = pd.read_csv(
                    f,
                    dtype=str,
                    keep_default_na=False,
                    na_filter=False,
                    chunksize=chunksize,
                )
                for chunk in reader:
                    total_rows += len(chunk)
                    pkg_arr = pa.array(chunk["pkg_no"].to_numpy(), type=pa.string())
                    goods_arr = pa.array(chunk["pkg_goods_cnt"].astype(np.int32).to_numpy(), type=pa.int32())
                    weight_arr = pa.array(chunk["weight"].astype(np.float32).to_numpy(), type=pa.float32())
                    cat_encoded = _encode_chunk_categories(chunk, cat_maps, post_bytes)
                    pay_arr = _parse_timestamp_arrow(chunk["pay_time"], nullable=False)
                    issue_arr = _parse_timestamp_arrow(chunk["issue_time"], nullable=False)

                    arrays: list[pa.Array] = [pkg_arr, goods_arr, weight_arr]
                    for col in CAT_COLS_17:
                        arrays.append(pa.array(cat_encoded[col], type=pa.int32()))
                    arrays.append(pa.array(cat_encoded[POST_COL], type=pa.int32()))
                    arrays.extend([pay_arr, issue_arr])
                    table = pa.Table.from_arrays(arrays, schema=TEST_SCHEMA)
                    writer.write_table(table)
                    del arrays, table, pkg_arr, goods_arr, weight_arr, cat_encoded, pay_arr, issue_arr, chunk
    finally:
        writer.close()

    os.replace(test_tmp, test_path)
    gc.collect()
    return total_rows


def _assert_schema_exact(actual: pa.Schema, expected: pa.Schema, name: str) -> None:
    if actual.names != expected.names:
        raise AssertionError(f"{name} column mismatch: {actual.names} != {expected.names}")
    for col in expected.names:
        if actual.field(col).type != expected.field(col).type:
            raise AssertionError(
                f"{name}.{col} dtype mismatch: {actual.field(col).type} != {expected.field(col).type}"
            )


def verify_processed_data(processed_dir: Path | None = None) -> dict[str, Any]:
    """Run comprehensive streaming integrity, schema, parity, and monotonicity checks."""
    pdir = Path(processed_dir or config.PROCESSED_DIR)
    train_core_path = pdir / "train_core.parquet"
    train_stages_path = pdir / "train_stages.parquet"
    test_path = pdir / "test.parquet"
    cat_maps_path = pdir / "category_maps.json"
    post_map_path = pdir / "shpp_post_no_map.parquet"

    for p in (train_core_path, train_stages_path, test_path, cat_maps_path, post_map_path):
        if not p.exists():
            raise FileNotFoundError(f"Missing processed artifact: {p}")

    cat_maps = load_category_maps(pdir)
    pf_core = pq.ParquetFile(train_core_path)
    pf_stages = pq.ParquetFile(train_stages_path)
    pf_test = pq.ParquetFile(test_path)
    pf_post = pq.ParquetFile(post_map_path)

    # 1. Metadata & schemas
    assert pf_core.metadata.num_rows == 5_267_074, pf_core.metadata.num_rows
    assert pf_core.metadata.num_columns == 25, pf_core.metadata.num_columns
    assert pf_stages.metadata.num_rows == 5_267_074, pf_stages.metadata.num_rows
    assert pf_stages.metadata.num_columns == 45, pf_stages.metadata.num_columns
    assert pf_test.metadata.num_rows == 911_415, pf_test.metadata.num_rows
    assert pf_test.metadata.num_columns == 23, pf_test.metadata.num_columns

    _assert_schema_exact(pf_core.schema_arrow, TRAIN_CORE_SCHEMA, "train_core")
    _assert_schema_exact(pf_stages.schema_arrow, TRAIN_STAGES_SCHEMA, "train_stages")
    _assert_schema_exact(pf_test.schema_arrow, TEST_SCHEMA, "test")
    _assert_schema_exact(pf_post.schema_arrow, POST_MAP_SCHEMA, "shpp_post_no_map")

    post_meta = cat_maps["shpp_post_no_external"]
    assert pf_post.metadata.num_rows == post_meta["vocab_size_total"] - FIRST_VALID_ID

    # 2 & 3 & 4 & 5: Streaming checks over train_core + train_stages
    assert pf_core.num_row_groups == pf_stages.num_row_groups
    train_pkgs: set[str] = set()
    y_sum = 0.0
    y_min = float("inf")
    y_max = float("-inf")
    max_y_diff = 0.0
    w_min, w_max = float("inf"), float("-inf")
    g_min, g_max = 10**9, -(10**9)
    prev_train_pay = None
    train_missing_counts = {
        "combine_type": 0,
        "start_airport_cd": 0,
        "end_airport_cd": 0,
        "route_cat": 0,
        "send_country_nm": 0,
    }
    expected_train_missing = {
        "combine_type": 5_123_950,
        "start_airport_cd": 2_960_349,
        "end_airport_cd": 2_960_354,
        "route_cat": 2_960_354,
        "send_country_nm": 3_498_679,
    }
    vocab_sizes = {col: len(m) for col, m in cat_maps["columns"].items()}
    vocab_sizes[POST_COL] = post_meta["vocab_size_total"]

    stage_non_null = {col: 0 for col in STAGE_TIME_COLS}

    for rg_idx in range(pf_core.num_row_groups):
        t_core = pf_core.read_row_group(rg_idx)
        t_stage_align = pf_stages.read_row_group(rg_idx, columns=["pkg_no", "sign_time"])

        assert t_core["pkg_no"].null_count == 0
        assert t_core["pkg_no"].equals(t_stage_align["pkg_no"]), f"pkg_no mismatch in row group {rg_idx}"
        assert t_core["sign_time"].equals(t_stage_align["sign_time"]), f"sign_time mismatch in row group {rg_idx}"
        train_pkgs.update(t_core["pkg_no"].to_pylist())

        # Numeric checks
        y_np = t_core["y_total_hours"].to_numpy()
        assert t_core["y_total_hours"].null_count == 0
        y_sum += float(y_np.sum())
        y_min = min(y_min, float(y_np.min()))
        y_max = max(y_max, float(y_np.max()))

        pay_s = t_core["pay_time"].to_numpy().astype("datetime64[s]")
        sign_s = t_core["sign_time"].to_numpy().astype("datetime64[s]")
        diff_hours = (sign_s - pay_s).astype(np.int64) / 3600.0
        max_y_diff = max(max_y_diff, float(np.max(np.abs(diff_hours - y_np))))

        # Monotonic pay_time
        if len(pay_s) > 0:
            if prev_train_pay is not None:
                assert pay_s[0] >= prev_train_pay, f"Train pay_time non-monotonic across rg {rg_idx}"
            if len(pay_s) > 1:
                assert bool(np.all(pay_s[1:] >= pay_s[:-1])), f"Train pay_time non-monotonic inside rg {rg_idx}"
            prev_train_pay = pay_s[-1]

        w_np = t_core["weight"].to_numpy()
        assert t_core["weight"].null_count == 0
        w_min = min(w_min, float(w_np.min()))
        w_max = max(w_max, float(w_np.max()))

        g_np = t_core["pkg_goods_cnt"].to_numpy()
        assert t_core["pkg_goods_cnt"].null_count == 0
        g_min = min(g_min, int(g_np.min()))
        g_max = max(g_max, int(g_np.max()))

        for col, vsize in vocab_sizes.items():
            c_np = t_core[col].to_numpy()
            assert t_core[col].null_count == 0
            assert int(c_np.min()) >= 0 and int(c_np.max()) < vsize, f"Out of range cat IDs in train {col}"
            if col in train_missing_counts:
                train_missing_counts[col] += int((c_np == MISSING_ID).sum())

        del t_core, t_stage_align

        # Stage non-null counts from row-group metadata / chunks
        t_st = pf_stages.read_row_group(rg_idx, columns=list(STAGE_TIME_COLS))
        for col in STAGE_TIME_COLS:
            stage_non_null[col] += (t_st.num_rows - t_st[col].null_count)
        del t_st

    assert len(train_pkgs) == 5_267_074, f"Duplicate train pkg_no: {len(train_pkgs)}"
    del train_pkgs
    gc.collect()

    y_mean = y_sum / 5_267_074.0
    assert abs(y_min - 15.461944444444445) < 1e-9, y_min
    assert abs(y_max - 2130.661666666667) < 1e-9, y_max
    assert abs(y_mean - 173.96226278) < 1e-6, y_mean
    assert max_y_diff < 1e-9, max_y_diff
    assert w_min == 1.0 and w_max == 40_000_000.0, (w_min, w_max)
    assert g_min == 1 and g_max == 1000, (g_min, g_max)
    assert train_missing_counts == expected_train_missing, (train_missing_counts, expected_train_missing)

    assert stage_non_null["sign_time"] == 5_267_074, stage_non_null["sign_time"]
    for empty_col in EMPTY_STAGE_COLS:
        assert stage_non_null[empty_col] == 0, f"{empty_col} expected 0 non-null, got {stage_non_null[empty_col]}"

    # Test checks
    t_test = pf_test.read()
    assert t_test["pkg_no"].null_count == 0
    assert len(set(t_test["pkg_no"].to_pylist())) == 911_415

    test_pay = t_test["pay_time"].to_numpy().astype("datetime64[s]")
    assert bool(np.all(test_pay[1:] >= test_pay[:-1])), "Test pay_time non-monotonic"

    tw_np = t_test["weight"].to_numpy()
    tg_np = t_test["pkg_goods_cnt"].to_numpy()
    assert float(tw_np.min()) == 1.0 and float(tw_np.max()) == 12_000_000.0
    assert int(tg_np.min()) == 1 and int(tg_np.max()) == 281

    for col, vsize in vocab_sizes.items():
        c_np = t_test[col].to_numpy()
        assert t_test[col].null_count == 0
        assert int(c_np.min()) >= 0 and int(c_np.max()) < vsize, f"Out of range cat IDs in test {col}"

    test_unk_chnl = int((t_test["shpp_chnl"].to_numpy() == UNK_ID).sum())
    test_unk_city = int((t_test["shpp_city_nm"].to_numpy() == UNK_ID).sum())
    test_unk_post = int((t_test[POST_COL].to_numpy() == UNK_ID).sum())
    assert test_unk_chnl == 2985, f"Expected 2985 unseen shpp_chnl, got {test_unk_chnl}"
    assert test_unk_city > 0, f"Expected unseen shpp_city_nm > 0, got {test_unk_city}"
    assert test_unk_post > 400_000, f"Expected unseen shpp_post_no > 400000, got {test_unk_post}"

    return {
        "train_rows": pf_core.metadata.num_rows,
        "test_rows": pf_test.metadata.num_rows,
        "post_vocab_size": pf_post.metadata.num_rows,
        "y_min": y_min,
        "y_max": y_max,
        "y_mean": y_mean,
        "max_y_diff_hours": max_y_diff,
        "test_unk_shpp_chnl": test_unk_chnl,
        "test_unk_shpp_city_nm": test_unk_city,
        "test_unk_shpp_post_no": test_unk_post,
        "train_missing_counts": train_missing_counts,
    }


def run_data_prep(
    zip_path: Path | None = None,
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    chunksize: int = DEFAULT_CHUNKSIZE,
    verify: bool = True,
) -> dict[str, Any]:
    """Extract raw docs/tools and stream train/test CSVs from F4.zip into typed Parquet."""
    config.ensure_project_dirs()
    zpath = Path(zip_path or config.ZIP_PATH)
    rdir = Path(raw_dir or config.RAW_DIR)
    pdir = Path(processed_dir or config.PROCESSED_DIR)
    pdir.mkdir(parents=True, exist_ok=True)

    extracted = extract_raw_docs(zip_path=zpath, raw_dir=rdir)
    cat_maps_path = pdir / "category_maps.json"
    post_map_path = pdir / "shpp_post_no_map.parquet"
    train_core_path = pdir / "train_core.parquet"
    train_stages_path = pdir / "train_stages.parquet"
    test_path = pdir / "test.parquet"

    cat_maps, post_bytes = _build_train_vocabularies(
        zip_path=zpath,
        cat_maps_path=cat_maps_path,
        post_map_path=post_map_path,
        chunksize=chunksize,
    )
    train_rows = _stream_train_to_parquet(
        zip_path=zpath,
        train_core_path=train_core_path,
        train_stages_path=train_stages_path,
        cat_maps=cat_maps,
        post_bytes=post_bytes,
        chunksize=chunksize,
    )
    test_rows = _stream_test_to_parquet(
        zip_path=zpath,
        test_path=test_path,
        cat_maps=cat_maps,
        post_bytes=post_bytes,
        chunksize=chunksize,
    )
    del post_bytes
    gc.collect()

    summary: dict[str, Any] = {
        "extracted_docs": [str(p) for p in extracted],
        "train_rows_written": train_rows,
        "test_rows_written": test_rows,
    }
    if verify:
        summary["verification"] = verify_processed_data(pdir)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare F4 raw docs and typed Parquet files.")
    parser.add_argument("--chunksize", type=int, default=DEFAULT_CHUNKSIZE)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()

    if args.verify_only:
        res = verify_processed_data()
    else:
        res = run_data_prep(chunksize=args.chunksize, verify=True)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
