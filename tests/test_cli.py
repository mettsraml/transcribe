"""Tests for CLI dispatch, flags, and end-to-end mocked flows."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from transcribe.audio import AudioInfo
from transcribe.cli import dispatch
from transcribe.cuda import GpuInfo
from transcribe.engine import TranscriptionResult


def test_cli_help_and_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert dispatch(["--help"]) == 0
    out = capsys.readouterr().out
    assert "transcribe <input_file>" in out

    assert dispatch(["--version"]) == 0
    out = capsys.readouterr().out
    assert "transcribe 0.1.0" in out


def test_cli_missing_file_returns_error(tmp_path: Path) -> None:
    code = dispatch([str(tmp_path / "missing.mp3")])
    assert code == 1


def test_cli_no_clobber_refuses_overwrite(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    audio = tmp_path / "meeting.mp3"
    audio.write_bytes(b"fake")
    existing_txt = tmp_path / "meeting.txt"
    existing_txt.write_text("existing", encoding="utf-8")

    code = dispatch([str(audio), "--no-clobber"])
    assert code == 1
    assert existing_txt.read_text(encoding="utf-8") == "existing"


def test_cli_transcribe_flow_mocked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    audio = tmp_path / "lecture.mp4"
    audio.write_bytes(b"fake-video")
    expected_wav = tmp_path / "lecture.wav"
    expected_txt = tmp_path / "lecture.txt"

    monkeypatch.setattr("transcribe.cli.is_model_installed", lambda name: True)
    monkeypatch.setattr(
        "transcribe.cli.probe_gpu",
        lambda: GpuInfo(available=False),
    )

    def fake_extract(input_path: Path, keep_wav: bool = True) -> tuple[Path, AudioInfo, bool]:
        expected_wav.write_bytes(b"RIFF")
        info = AudioInfo(
            duration_seconds=12.0, sample_rate=16000, channels=1, codec="pcm_s16le"
        )
        return expected_wav, info, True

    def fake_transcribe(**kwargs: Any) -> TranscriptionResult:
        kwargs["output_path"].write_text("Hello from lecture.\n", encoding="utf-8")
        return TranscriptionResult(
            input_path=kwargs["input_path"],
            wav_path=kwargs["wav_path"],
            output_path=kwargs["output_path"],
            model_name=kwargs["model_name"],
            device_used=kwargs["device"],
            compute_type_used=kwargs["compute_type"],
            language="en",
            language_probability=0.99,
            audio_duration=12.0,
            elapsed_seconds=1.5,
            segment_count=1,
        )

    monkeypatch.setattr("transcribe.cli.extract_wav", fake_extract)
    monkeypatch.setattr("transcribe.cli.transcribe_audio", fake_transcribe)

    code = dispatch([str(audio)])
    assert code == 0
    assert expected_wav.is_file()
    assert expected_txt.read_text(encoding="utf-8") == "Hello from lecture.\n"


def test_cli_config_and_model_list_subcommands(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))

    assert dispatch(["config", "show"]) == 0
    assert dispatch(["config", "set", "language", "en"]) == 0
    assert dispatch(["config", "reset"]) == 0
    assert dispatch(["model", "list"]) == 0
