"""Content-addressed identities and atomic, validated local artifact I/O.

Manifests are completion markers, not signatures against a malicious local user.
An artifact is reusable only when its identity and every recorded hash match.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import uuid
from typing import Any, Iterable

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def _json_default(value: Any) -> Any:
    if isinstance(value, (Path, pd.Timestamp, datetime)):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Not JSON serializable: {type(value).__name__}")


def fingerprint(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                         allow_nan=False, default=_json_default).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def hash_files(paths: Iterable[Path], root: Path) -> dict[str, str]:
    result = {}
    root = Path(root).resolve()
    for value in sorted({Path(p).resolve() for p in paths}, key=str):
        key = value.relative_to(root).as_posix() if value.is_relative_to(root) else str(value)
        result[key] = sha256_file(value)
    return result


@contextmanager
def atomic_destination(path: Path):
    """Write beside destination, then atomically replace; failed writes preserve it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        yield temporary
        # Flush file data before publishing the new directory entry.
        with temporary.open("rb+") as fh:
            os.fsync(fh.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_save_npy(path: Path, values: np.ndarray) -> None:
    with atomic_destination(path) as temporary:
        with temporary.open("wb") as fh:
            np.save(fh, values, allow_pickle=False)


def atomic_save_npz(path: Path, **values: Any) -> None:
    if any(np.asarray(value).dtype.hasobject for value in values.values()):
        raise ValueError("Object arrays are not permitted in artifact archives")
    with atomic_destination(path) as temporary:
        with temporary.open("wb") as fh:
            np.savez_compressed(fh, **values)


def atomic_write_parquet(path: Path, frame: pd.DataFrame, **kwargs: Any) -> None:
    with atomic_destination(path) as temporary:
        pq.write_table(pa.Table.from_pandas(frame, preserve_index=False), temporary, **kwargs)


def atomic_write_json(path: Path, value: Any) -> None:
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=_json_default)
    with atomic_destination(path) as temporary:
        temporary.write_text(text, encoding="utf-8")


def atomic_write_csv(path: Path, frame: pd.DataFrame) -> None:
    with atomic_destination(path) as temporary:
        frame.to_csv(temporary, index=False, encoding="utf-8")


def validate_row_ids(actual: Iterable[Any], expected: Iterable[Any] | None = None) -> str:
    actual = pd.Series(list(actual), dtype="string")
    if actual.isna().any() or actual.duplicated().any():
        raise ValueError("Row identity must be non-null and unique")
    if expected is not None and actual.tolist() != pd.Series(list(expected), dtype="string").tolist():
        raise ValueError("Row identity/order mismatch")
    return fingerprint(actual.tolist())


def validate_prediction(values: Any, *, n_rows: int, n_taus: int) -> np.ndarray:
    arr = np.asarray(values)
    if arr.shape != (n_rows, n_taus) or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"Prediction shape/type mismatch: {arr.shape}, expected {(n_rows, n_taus)}")
    if not np.isfinite(arr).all():
        raise ValueError("Prediction contains non-finite values")
    if (arr < 0.0).any() or (np.diff(arr, axis=1) < -1e-5).any():
        raise ValueError("Predictions must be non-negative monotone quantiles")
    return arr


def load_stack_weights(path: Path, models: list[str], taus: np.ndarray) -> dict[str, Any]:
    with np.load(path, allow_pickle=False) as z:
        if "model_names" not in z or z["model_names"].astype(str).tolist() != list(models):
            raise ValueError("Stack model order mismatch")
        if "taus" not in z or not np.array_equal(z["taus"], np.asarray(taus)):
            raise ValueError("Stack tau/quantile grid mismatch")
        weights = {"global": np.asarray(z["W_global"], dtype=np.float64),
                   "per_carrier": {k[len("W_carrier_"):]: np.asarray(z[k], dtype=np.float64)
                                   for k in z.files if k.startswith("W_carrier_")}}
    for w in [weights["global"], *weights["per_carrier"].values()]:
        if w.shape != (len(models), len(taus)) or not np.isfinite(w).all() or (w < 0).any():
            raise ValueError("Invalid stack weight shape or values")
        if not np.allclose(w.sum(axis=0), 1.0, atol=1e-6):
            raise ValueError("Stack weight columns must sum to one")
    return weights


def publish_cache(path: Path, identity: str, files: Iterable[Path], row_ids: Iterable[Any]) -> None:
    path = Path(path)
    atomic_write_json(path, {"schema_version": 1, "status": "complete", "fingerprint": identity,
                             "row_identity": validate_row_ids(row_ids),
                             "output_hashes": hash_files(files, path.parent)})


def cache_is_valid(path: Path, identity: str) -> bool:
    try:
        info = json.loads(Path(path).read_text(encoding="utf-8"))
        if info.get("schema_version") != 1 or info.get("status") != "complete" or info.get("fingerprint") != identity:
            return False
        recorded = info["output_hashes"]
        if not recorded:
            return False
        return all(sha256_file(Path(path).parent / name) == value for name, value in recorded.items())
    except (OSError, ValueError, KeyError, TypeError):
        return False


def verify_run_manifest(path: Path, root: Path, *, source_hashes: dict[str, str],
                        input_hashes: dict[str, str], models: list[str], taus: np.ndarray,
                        seed: int) -> dict[str, Any]:
    try:
        info = json.loads(Path(path).read_text(encoding="utf-8"))
        if info.get("schema_version") != 1 or info.get("status") != "complete":
            raise ValueError("OOF provenance manifest is not complete")
        for key, expected in [("source_hashes", source_hashes), ("input_hashes", input_hashes),
                              ("models", list(models)), ("taus", list(np.asarray(taus))), ("seed", seed)]:
            if info.get(key) != expected:
                raise ValueError(f"OOF provenance mismatch: {key}; rerun --stage oof")
        outputs = info.get("output_hashes", {})
        if not outputs or any(sha256_file(Path(root) / name) != h for name, h in outputs.items()):
            raise ValueError("OOF artifact hashes disagree with provenance manifest")
        return info
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError("Missing/corrupt OOF provenance manifest; run --stage oof first") from exc


def begin_run(path: Path, identity: dict[str, Any], cache_dir: Path) -> dict[str, Any]:
    info = {**identity, "schema_version": 1, "run_id": uuid.uuid4().hex,
            "status": "running", "cache_dir": str(Path(cache_dir).resolve()),
            "started_utc": datetime.now(timezone.utc).isoformat(), "output_hashes": {}}
    atomic_write_json(path, info)
    return info


def complete_run(path: Path, info: dict[str, Any], files: Iterable[Path], root: Path) -> dict[str, Any]:
    for label, base, hashes in (
        ("source", Path(info.get("source_root", root)), info.get("source_hashes", {})),
        ("input", Path(root), info.get("input_hashes", {})),
    ):
        for name, expected in hashes.items():
            if sha256_file(base / name) != expected:
                raise ValueError(f"{label} changed during run; refusing a complete manifest: {name}")
    final = {**info, "status": "complete", "finished_utc": datetime.now(timezone.utc).isoformat(),
             "output_hashes": hash_files(files, root)}
    # Keep per-run provenance as well as the atomic pointer used by consumers.
    atomic_write_json(Path(path).parent / "runs" / f"{info['run_id']}.json", final)
    atomic_write_json(path, final)
    return final
