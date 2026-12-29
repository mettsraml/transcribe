"""Shared test isolation."""

from __future__ import annotations

from pathlib import Path

import pytest

from transcribe.cuda import REEXEC_ENV_VAR


@pytest.fixture(autouse=True)
def _isolated_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    # Never let a test replace the pytest process to add CUDA libraries.
    monkeypatch.setenv(REEXEC_ENV_VAR, "1")
