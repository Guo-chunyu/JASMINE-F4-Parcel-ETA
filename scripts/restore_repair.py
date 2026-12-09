"""Restore a verified repair backup without overwriting subsequent user edits.

Default is a dry run. Only files explicitly listed in repair_manifest.json can
be restored/removed; every path and both versions are checked before any write.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import shutil
import tempfile


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _safe_path(root: Path, relative: str) -> Path:
    text = relative.replace("\\", "/")
    if PureWindowsPath(relative).drive or text.startswith("/") or any(
        part in ("", ".", "..") for part in text.split("/")
    ):
        raise ValueError(f"Unsafe manifest path: {relative}")
    candidate = root.joinpath(*text.split("/"))
    if candidate.is_symlink() or not candidate.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"Unsafe resolved path: {relative}")
    return candidate


def restore(backup: Path, target: Path, *, apply: bool = False) -> list[dict]:
    backup = Path(backup).resolve()
    target = Path(target).resolve()
    if not target.is_dir():
        raise ValueError(f"Target must be an existing directory: {target}")
    manifest = json.loads((backup / "repair_manifest.json").read_text(encoding="utf-8-sig"))
    if manifest.get("schema_version") != 1 or not isinstance(manifest.get("files"), list):
        raise ValueError("Unsupported repair manifest")
    original_root = backup / "original"
    plan = []
    seen: set[str] = set()
    for entry in manifest["files"]:
        rel = entry["path"]
        normalized = rel.replace("\\", "/").casefold()
        if normalized in seen:
            raise ValueError(f"Duplicate manifest path: {rel}")
        seen.add(normalized)
        destination = _safe_path(target, rel)
        original = _safe_path(original_root, rel)
        before = entry.get("before_sha256")
        after = entry["after_sha256"]
        if before is not None and (not original.is_file() or _sha256(original).lower() != before.lower()):
            raise ValueError(f"Invalid backup hash: {rel}")
        current = _sha256(destination) if destination.is_file() else None
        if destination.exists() and not destination.is_file():
            raise ValueError(f"Target path is not a regular file: {rel}")
        acceptable = {after.lower(), before.lower() if before else None}
        if current not in acceptable:
            raise ValueError(f"Target changed since repair; refusing conflict: {rel}")
        plan.append({"path": rel, "action": "restore" if before else "remove_added", "already_restored": current == before})

    if apply:
        for item in plan:
            if item["already_restored"]:
                continue
            destination = _safe_path(target, item["path"])
            if item["action"] == "remove_added":
                destination.unlink()  # A single prevalidated file; never recursive deletion.
                continue
            original = _safe_path(original_root, item["path"])
            destination.parent.mkdir(parents=True, exist_ok=True)
            fd, temp_name = tempfile.mkstemp(prefix=".restore_", dir=destination.parent)
            try:
                with os.fdopen(fd, "wb") as out, original.open("rb") as source:
                    shutil.copyfileobj(source, out, length=8 * 1024 * 1024)
                    out.flush()
                    os.fsync(out.fileno())
                os.replace(temp_name, destination)
            finally:
                if os.path.exists(temp_name):
                    os.unlink(temp_name)
    return plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backup", type=Path, required=True)
    parser.add_argument("--target", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="Apply restoration; default only checks and prints the plan")
    args = parser.parse_args()
    print(json.dumps({"applied": args.apply, "files": restore(args.backup, args.target, apply=args.apply)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
