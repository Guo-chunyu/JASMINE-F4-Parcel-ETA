"""Regression tests for installability and explicit, reproducible runtimes."""
from pathlib import Path

from setuptools.dist import Distribution

from src import config


def test_distribution_installs_the_namespaces_used_by_imports(monkeypatch):
    monkeypatch.chdir(Path(__file__).resolve().parents[1])
    distribution = Distribution()
    distribution.parse_config_files()
    distribution.set_defaults()
    packages = set(distribution.packages or [])
    assert {"src", "src.models", "scripts", "report"} <= packages


def test_gpu_runtime_does_not_silently_select_another_project(monkeypatch):
    monkeypatch.delenv("F4_GPU_PYTHON", raising=False)
    monkeypatch.setattr(Path, "exists", lambda self: True)
    primary = Path("isolated-venv/python.exe")
    assert config._resolve_gpu_python(primary) == primary


def test_pdf_runtime_does_not_silently_select_another_project(monkeypatch):
    monkeypatch.delenv("F4_PDF_PYTHON", raising=False)
    monkeypatch.setattr(Path, "exists", lambda self: "RL asset" in str(self))
    primary = Path("isolated-venv/python.exe")
    assert config._resolve_pdf_python(primary) == primary


def test_explicit_runtime_overrides_are_preserved(monkeypatch):
    monkeypatch.setenv("F4_GPU_PYTHON", "chosen-gpu/python.exe")
    monkeypatch.setenv("F4_PDF_PYTHON", "chosen-pdf/python.exe")
    primary = Path("isolated-venv/python.exe")
    assert config._resolve_gpu_python(primary) == Path("chosen-gpu/python.exe")
    assert config._resolve_pdf_python(primary) == Path("chosen-pdf/python.exe")
