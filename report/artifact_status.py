"""Fail-closed provenance checks shared by report, figures, and ablation CLI."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_run_manifest(root: Path, manifest_path: Path) -> dict[str, Any]:
    """Verify sources, inputs, and outputs before showing any current scores."""
    root = Path(root).resolve()
    result = {"status": "STALE", "manifest": None, "reasons": []}
    try:
        m = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        result["manifest"] = m
        if not isinstance(m, dict) or m.get("schema_version") != 1 or m.get("status") != "complete":
            raise ValueError("Manifest is not a completed schema_version=1 run")
        if not m.get("fingerprint"):
            raise ValueError("Missing run fingerprint")
        for field in ("source_hashes", "input_hashes", "output_hashes"):
            entries = m.get(field)
            if not isinstance(entries, dict) or (field != "input_hashes" and not entries):
                raise ValueError(f"Missing {field}")
            for name, expected in entries.items():
                path = Path(name)
                if not path.is_absolute():
                    base = Path(m.get("source_root", root)) if field == "source_hashes" else root
                    path = base / path
                if not path.is_file():
                    result["reasons"].append(f"missing {field}: {name}")
                elif file_sha256(path) != expected:
                    result["reasons"].append(f"hash mismatch {field}: {name}")
        if not result["reasons"]:
            result["status"] = "CURRENT"
    except (OSError, ValueError, TypeError) as exc:
        result["reasons"].append(str(exc))
    return result


def manifest_covers(root: Path, manifest: dict, path: Path) -> bool:
    path = path.resolve()
    return any((Path(k) if Path(k).is_absolute() else root / k).resolve() == path
               for k in manifest.get("output_hashes", {}))


def load_report_evidence(root: Path) -> dict[str, Any]:
    root = Path(root).resolve()
    art = root / "experiments" / "artifacts"
    oof = validate_run_manifest(root, art / "oof_run_manifest.json")
    test = validate_run_manifest(root, art / "test_run_manifest.json")
    result = {"status": "STALE", "oof": oof, "test": test,
              "bounds": None, "probability": None, "test_diagnostics": None,
              "ablation": None, "official_template": "PENDING_USER_TEMPLATE",
              "historical_note": "Pre-repair artifacts and original report remain historical evidence only; not scores of repaired code."}
    required_oof = ("bounds_audit.json", "v5_prob_summary.json", "final_calibrated_oof.csv")
    if oof["status"] == "CURRENT":
        for name in required_oof:
            if not manifest_covers(root, oof["manifest"], art/name):
                oof["status"] = "STALE"
                oof["reasons"].append(f"Required OOF output not bound to manifest: {name}")
    if test["status"] == "CURRENT":
        for path in (art/"test_prediction_diagnostics.json", root/"outputs"/"submission.csv"):
            if not manifest_covers(root, test["manifest"], path):
                test["status"] = "STALE"
                test["reasons"].append(f"Required test output not bound to manifest: {path.name}")
        if oof["status"] != "CURRENT" or test["manifest"].get("oof_fingerprint") != oof["manifest"].get("fingerprint"):
            test["status"] = "STALE"
            test["reasons"].append("Test and OOF fingerprints are not one verified run chain")
    try:
        if oof["status"] == "CURRENT":
            result["bounds"] = json.loads((art/"bounds_audit.json").read_text(encoding="utf-8"))
            result["probability"] = json.loads((art/"v5_prob_summary.json").read_text(encoding="utf-8"))
        if test["status"] == "CURRENT":
            result["test_diagnostics"] = json.loads((art/"test_prediction_diagnostics.json").read_text(encoding="utf-8"))
        if oof["status"] == test["status"] == "CURRENT":
            result["status"] = "CURRENT"
        ab_path = art/"v5_ablation_ci.json"
        ab_manifest = validate_run_manifest(root, art/"ablation_run_manifest.json")
        if (ab_manifest["status"] == "CURRENT" and oof["status"] == "CURRENT"
                and ab_manifest["manifest"].get("oof_fingerprint") == oof["manifest"].get("fingerprint")
                and manifest_covers(root, ab_manifest["manifest"], ab_path)):
            result["ablation"] = json.loads(ab_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        result.update(status="STALE", bounds=None, probability=None, test_diagnostics=None, ablation=None)
        oof["reasons"].append(f"Malformed required report evidence: {exc}")
    return result
