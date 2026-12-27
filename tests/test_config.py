"""Tests for XDG paths and TOML configuration."""

from __future__ import annotations

from pathlib import Path

import pytest

from transcribe.config import (
    DEFAULT_MODEL,
    TranscribeConfig,
    config_path,
    load_config,
    models_dir,
    reset_config,
    save_config,
    set_config_value,
)


def test_xdg_paths_respect_env_vars(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    assert config_path() == tmp_path / "cfg" / "transcribe" / "config.toml"
    assert models_dir() == tmp_path / "data" / "transcribe" / "models"


def test_load_defaults_when_missing(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    cfg = load_config()
    assert cfg == TranscribeConfig()
    assert cfg.model == DEFAULT_MODEL
    assert cfg.vad is True
    assert cfg.keep_wav is True
    assert cfg.language is None


def test_save_and_load_roundtrip(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    cfg = TranscribeConfig(
        model="small",
        device="cpu",
        compute_type="int8",
        vad=False,
        beam_size=3,
        language="de",
        keep_wav=False,
    )
    saved_path = save_config(cfg)
    assert saved_path.is_file()
    assert load_config() == cfg


def test_set_config_value_and_reset(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))

    cfg = set_config_value("vad", "false")
    assert cfg.vad is False

    cfg = set_config_value("beam_size", "7")
    assert cfg.beam_size == 7

    cfg = set_config_value("language", "en")
    assert cfg.language == "en"

    cfg = set_config_value("language", "auto")
    assert cfg.language is None

    cfg = reset_config()
    assert cfg == TranscribeConfig()


def test_invalid_config_values_raise(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))

    with pytest.raises(ValueError, match="Unknown config key"):
        set_config_value("nonexistent", "123")

    with pytest.raises(ValueError, match="Invalid device"):
        set_config_value("device", "tpu")

    with pytest.raises(ValueError, match="integer"):
        set_config_value("beam_size", "abc")

    with pytest.raises(ValueError, match="boolean"):
        set_config_value("vad", "maybe")
