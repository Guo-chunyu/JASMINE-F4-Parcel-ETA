"""Input boundary tests: only the five known competition support files are extracted."""
import zipfile

import pytest

from src.data_prep import extract_raw_docs


PREFIX = "F4_包裹何时到_资料包/"


def test_unexpected_executable_is_not_extracted(tmp_path):
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(PREFIX + "README.md", "trusted-format document")
        z.writestr(PREFIX + "tools/unexpected.py", "raise RuntimeError('unexpected')")
    extracted = extract_raw_docs(archive, tmp_path / "raw")
    assert [p.name for p in extracted] == ["README.md"]
    assert not (tmp_path / "raw" / PREFIX / "tools/unexpected.py").exists()


def test_oversized_support_file_rejected_before_writing(tmp_path):
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr(PREFIX + "README.md", b"x" * (4 * 1024 * 1024 + 1))
    with pytest.raises(ValueError, match="size|limit"):
        extract_raw_docs(archive, tmp_path / "raw")
    assert not (tmp_path / "raw" / PREFIX / "README.md").exists()


def test_duplicate_support_members_rejected_before_writing(tmp_path):
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(PREFIX + "README.md", "first")
        with pytest.warns(UserWarning):
            z.writestr(PREFIX + "README.md", "second")
    with pytest.raises(ValueError, match="Duplicate|duplicate"):
        extract_raw_docs(archive, tmp_path / "raw")
    assert not (tmp_path / "raw" / PREFIX / "README.md").exists()


def test_traversal_support_file_rejected(tmp_path):
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("../outside.py", "content")
    with pytest.raises(RuntimeError, match="Unsafe"):
        extract_raw_docs(archive, tmp_path / "raw")
    assert not (tmp_path / "outside.py").exists()


def test_member_open_failure_closes_temp_file_without_masking_error(tmp_path, monkeypatch):
    archive = tmp_path / "data.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(PREFIX + "README.md", "content")

    def unsupported_member(*args, **kwargs):
        raise NotImplementedError("unsupported archive compression")

    monkeypatch.setattr(zipfile.ZipFile, "open", unsupported_member)
    with pytest.raises(NotImplementedError, match="unsupported archive"):
        extract_raw_docs(archive, tmp_path / "raw")
    assert not list((tmp_path / "raw").rglob(".extract_*"))
