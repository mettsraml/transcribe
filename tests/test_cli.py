"""Tests for CLI dispatch, flags, and end-to-end mocked flows."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from transcribe import __version__
from transcribe.audio import AudioError
from transcribe.cli import dispatch
from transcribe.cuda import GpuInfo
from transcribe.engine import TranscriptionResult


def test_cli_help_and_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert dispatch(["--help"]) == 0
    out = capsys.readouterr().out
    assert "transcribe <input_file>" in out

    assert dispatch(["--version"]) == 0
    out = capsys.readouterr().out
    assert f"transcribe {__version__}" in out


def test_cli_missing_file_returns_error(tmp_path: Path) -> None:
    code = dispatch([str(tmp_path / "missing.mp3")])
    assert code == 1


def test_cli_no_clobber_refuses_overwrite(tmp_path: Path) -> None:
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
    audio = tmp_path / "lecture.mp4"
    audio.write_bytes(b"fake-video")
    expected_wav = tmp_path / "lecture.wav"
    expected_txt = tmp_path / "lecture.txt"

    monkeypatch.setattr("transcribe.cli.is_model_installed", lambda name: True)
    monkeypatch.setattr(
        "transcribe.cli.probe_gpu",
        lambda: GpuInfo(available=False),
    )

    def fake_extract(input_path: Path, keep_wav: bool = True) -> tuple[Path, float]:
        expected_wav.write_bytes(b"RIFF")
        return expected_wav, 12.0

    def fake_transcribe(**kwargs: Any) -> TranscriptionResult:
        kwargs["output_path"].write_text("Hello from lecture.\n", encoding="utf-8")
        return TranscriptionResult(
            device_used=kwargs["device"],
            compute_type_used=kwargs["compute_type"],
            language="en",
            language_probability=0.99,
            audio_duration=12.0,
            elapsed_seconds=1.5,
        )

    monkeypatch.setattr("transcribe.cli.extract_wav", fake_extract)
    monkeypatch.setattr("transcribe.cli.transcribe_audio", fake_transcribe)

    code = dispatch([str(audio)])
    assert code == 0
    assert expected_wav.is_file()
    assert expected_txt.read_text(encoding="utf-8") == "Hello from lecture.\n"


@pytest.mark.parametrize("extra", [[], ["--no-wav"]])
def test_cli_undecodable_file_returns_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    extra: list[str],
) -> None:
    monkeypatch.setattr("transcribe.cli.is_model_installed", lambda name: True)
    audio = tmp_path / "notes.mp3"
    audio.write_text("this is not audio\n" * 100, encoding="utf-8")

    assert dispatch([str(audio), "--device", "cpu", *extra]) == 1
    assert "Failed to decode" in capsys.readouterr().err
    assert not (tmp_path / "notes.txt").exists()


def test_cli_reports_audio_error_raised_during_transcription(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """With --no-wav, a corrupt file can pass the header probe and fail at decode time."""

    def fail(**kwargs: Any) -> None:
        raise AudioError("Failed to decode audio")

    monkeypatch.setattr("transcribe.cli.is_model_installed", lambda name: True)
    monkeypatch.setattr("transcribe.cli.extract_wav", lambda path, keep_wav: (path, 1.0))
    monkeypatch.setattr("transcribe.cli.transcribe_audio", fail)
    audio = tmp_path / "clip.mp3"
    audio.write_bytes(b"fake")

    assert dispatch([str(audio), "--device", "cpu", "--no-wav"]) == 1
    assert "Failed to decode" in capsys.readouterr().err


def test_importing_cli_does_not_load_av_or_numpy() -> None:
    code = "import sys, transcribe.cli; print(sorted({'av', 'numpy'} & set(sys.modules)))"
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert proc.stdout.strip() == "[]"


def test_cli_config_and_model_list_subcommands() -> None:
    assert dispatch(["config", "show"]) == 0
    assert dispatch(["config", "set", "language", "en"]) == 0
    assert dispatch(["config", "reset"]) == 0
    assert dispatch(["model", "list"]) == 0
