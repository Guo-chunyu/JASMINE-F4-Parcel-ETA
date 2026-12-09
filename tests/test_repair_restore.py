import hashlib
import importlib
import importlib.util
import json

import pytest


def restore_module():
    assert importlib.util.find_spec("scripts.restore_repair") is not None, "Executable restoration utility is missing"
    return importlib.import_module("scripts.restore_repair")


def digest(value):
    return hashlib.sha256(value).hexdigest()


def fixture(tmp_path):
    backup = tmp_path / "backup"
    target = tmp_path / "target"
    (backup / "original/src").mkdir(parents=True)
    (target / "src").mkdir(parents=True)
    (backup / "original/src/old.py").write_bytes(b"original")
    (target / "src/old.py").write_bytes(b"repaired")
    (target / "src/new.py").write_bytes(b"addition")
    manifest = {"schema_version": 1, "files": [
        {"path": "src/old.py", "before_sha256": digest(b"original"), "after_sha256": digest(b"repaired")},
        {"path": "src/new.py", "before_sha256": None, "after_sha256": digest(b"addition")},
    ]}
    (backup / "repair_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return backup, target


def test_restore_dry_run_changes_nothing_then_restores_exact_bytes(tmp_path):
    module = restore_module()
    backup, target = fixture(tmp_path)
    plan = module.restore(backup, target, apply=False)
    assert len(plan) == 2
    assert (target / "src/old.py").read_bytes() == b"repaired"
    assert (target / "src/new.py").exists()
    module.restore(backup, target, apply=True)
    assert (target / "src/old.py").read_bytes() == b"original"
    assert not (target / "src/new.py").exists()
    module.restore(backup, target, apply=True)  # Repeat must be safe.


def test_restore_refuses_user_edits_before_touching_any_file(tmp_path):
    module = restore_module()
    backup, target = fixture(tmp_path)
    (target / "src/new.py").write_bytes(b"user changes")
    with pytest.raises(ValueError, match="changed|conflict"):
        module.restore(backup, target, apply=True)
    assert (target / "src/old.py").read_bytes() == b"repaired"


def test_restore_rejects_tampered_backup(tmp_path):
    module = restore_module()
    backup, target = fixture(tmp_path)
    (backup / "original/src/old.py").write_bytes(b"bad backup")
    with pytest.raises(ValueError, match="backup|hash"):
        module.restore(backup, target, apply=True)
    assert (target / "src/old.py").read_bytes() == b"repaired"


@pytest.mark.parametrize("path", ["../escape.py", "C:/escape.py", "src/../../escape.py"])
def test_restore_rejects_manifest_path_escape(tmp_path, path):
    module = restore_module()
    backup, target = fixture(tmp_path)
    manifest = {"schema_version": 1, "files": [{"path": path, "before_sha256": None, "after_sha256": digest(b"x")}]}
    (backup / "repair_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="path"):
        module.restore(backup, target, apply=True)
