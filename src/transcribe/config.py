"""XDG paths and TOML configuration management."""

from __future__ import annotations

import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import tomli_w

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

VALID_DEVICES = ("auto", "cuda", "cpu")
VALID_COMPUTE_TYPES = ("auto", "float16", "int8_float16", "int8", "float32")
DEFAULT_MODEL = "large-v3-turbo"


def config_dir() -> Path:
    base = os.environ.get("XDG_CONFIG_HOME")
    root = Path(base) if base else Path.home() / ".config"
    return root / "transcribe"


def config_path() -> Path:
    return config_dir() / "config.toml"


def data_dir() -> Path:
    base = os.environ.get("XDG_DATA_HOME")
    root = Path(base) if base else Path.home() / ".local" / "share"
    return root / "transcribe"


def models_dir() -> Path:
    return data_dir() / "models"


@dataclass
class TranscribeConfig:
    model: str = DEFAULT_MODEL
    device: str = "auto"
    compute_type: str = "auto"
    vad: bool = True
    beam_size: int = 5
    language: str | None = None
    keep_wav: bool = True

    def validate(self) -> None:
        if not self.model or not self.model.strip():
            raise ValueError("Config 'model' cannot be empty.")
        if self.device not in VALID_DEVICES:
            raise ValueError(
                f"Invalid device '{self.device}'. Must be one of: {', '.join(VALID_DEVICES)}"
            )
        if self.compute_type not in VALID_COMPUTE_TYPES:
            raise ValueError(
                f"Invalid compute_type '{self.compute_type}'. "
                f"Must be one of: {', '.join(VALID_COMPUTE_TYPES)}"
            )
        if not isinstance(self.vad, bool):
            raise ValueError("Config 'vad' must be a boolean.")
        if not isinstance(self.keep_wav, bool):
            raise ValueError("Config 'keep_wav' must be a boolean.")
        if not isinstance(self.beam_size, int) or self.beam_size < 1:
            raise ValueError("Config 'beam_size' must be an integer >= 1.")
        if self.language is not None and not self.language.strip():
            self.language = None


def load_config() -> TranscribeConfig:
    """Load config from XDG config.toml, falling back to defaults."""
    path = config_path()
    if not path.is_file():
        return TranscribeConfig()

    with path.open("rb") as fh:
        raw: dict[str, Any] = tomllib.load(fh)

    defaults = asdict(TranscribeConfig())
    filtered = {k: v for k, v in raw.items() if k in defaults}
    if filtered.get("language") == "":
        filtered["language"] = None
    cfg = TranscribeConfig(**filtered)
    cfg.validate()
    return cfg


def save_config(cfg: TranscribeConfig) -> Path:
    """Atomically save config to XDG config.toml."""
    cfg.validate()
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {k: v for k, v in asdict(cfg).items() if v is not None}
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        with tmp_path.open("wb") as fh:
            tomli_w.dump(payload, fh)
        os.replace(tmp_path, path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return path


def reset_config() -> TranscribeConfig:
    """Reset config.toml to defaults."""
    cfg = TranscribeConfig()
    save_config(cfg)
    return cfg


def _parse_bool(raw: str) -> bool:
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes", "on"}:
        return True
    if lowered in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Cannot parse '{raw}' as boolean (use true/false).")


def set_config_value(key: str, raw_value: str) -> TranscribeConfig:
    """Update a single configuration key and persist it."""
    cfg = load_config()
    valid_keys = set(asdict(cfg).keys())
    if key not in valid_keys:
        raise ValueError(
            f"Unknown config key '{key}'. Valid keys: {', '.join(sorted(valid_keys))}"
        )

    if key in {"vad", "keep_wav"}:
        parsed: Any = _parse_bool(raw_value)
    elif key == "beam_size":
        try:
            parsed = int(raw_value)
        except ValueError as exc:
            raise ValueError(f"Config 'beam_size' must be an integer, got '{raw_value}'.") from exc
    elif key == "language":
        cleaned = raw_value.strip().lower()
        parsed = None if cleaned in {"", "auto", "none", "null"} else cleaned
    else:
        parsed = raw_value.strip()

    setattr(cfg, key, parsed)
    save_config(cfg)
    return cfg
