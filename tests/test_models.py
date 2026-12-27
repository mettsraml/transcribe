"""Tests for Whisper model registry and XDG local cache management."""

from __future__ import annotations

from pathlib import Path

import pytest

from transcribe.models import (
    MODEL_REGISTRY,
    canonical_model_name,
    format_bytes,
    get_model_dir,
    is_model_installed,
    list_models,
    remove_model,
    resolve_repo_id,
)


def _create_fake_model(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "model.bin").write_bytes(b"0" * 1024)
    (model_dir / "config.json").write_text("{}", encoding="utf-8")


def test_aliases_and_repo_resolution() -> None:
    assert canonical_model_name("turbo") == "large-v3-turbo"
    assert resolve_repo_id("turbo") == MODEL_REGISTRY["large-v3-turbo"].repo_id
    assert resolve_repo_id("small") == "Systran/faster-whisper-small"
    assert resolve_repo_id("custom-org/custom-whisper") == "custom-org/custom-whisper"

    with pytest.raises(ValueError, match="Unknown model"):
        resolve_repo_id("does-not-exist")


def test_local_install_list_and_remove(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    assert not is_model_installed("large-v3-turbo")

    turbo_dir = get_model_dir("large-v3-turbo")
    _create_fake_model(turbo_dir)
    assert is_model_installed("large-v3-turbo")
    assert is_model_installed("turbo")

    custom_dir = get_model_dir("myorg/my-whisper")
    _create_fake_model(custom_dir)

    items = {m.name: m for m in list_models(active_default="large-v3-turbo")}
    assert items["large-v3-turbo"].installed is True
    assert items["large-v3-turbo"].is_default is True
    assert items["large-v3-turbo"].disk_bytes >= 1024
    assert items["small"].installed is False
    assert "myorg/my-whisper" in items
    assert items["myorg/my-whisper"].installed is True

    assert remove_model("large-v3-turbo") is True
    assert not is_model_installed("large-v3-turbo")
    assert remove_model("large-v3-turbo") is False


def test_format_bytes() -> None:
    assert format_bytes(0) == "-"
    assert format_bytes(512) == "512 B"
    assert format_bytes(2048) == "2.0 KB"
    assert format_bytes(1024 * 1024 * 5) == "5.0 MB"
