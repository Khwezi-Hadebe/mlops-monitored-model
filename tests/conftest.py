"""Shared fixtures. Tests never need network access, MongoDB or an MLflow server."""

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def isolated_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run each test in an empty folder so a developer's `.env` and data never leak in."""
    monkeypatch.chdir(tmp_path)
    return tmp_path
