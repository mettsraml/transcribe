"""Tests for PyAV audio probing and 16 kHz mono PCM WAV extraction."""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path

import av
import numpy as np
import pytest

from transcribe.audio import (
    AudioError,
    extract_wav,
    load_audio_float32,
)


def _write_synthetic_wav(
    path: Path, sample_rate: int = 44100, channels: int = 2, duration: float = 1.0
) -> None:
    num_frames = int(sample_rate * duration)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        samples = bytearray()
        for i in range(num_frames):
            val = int(12000 * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
            for _ in range(channels):
                samples.extend(struct.pack("<h", val))
        wf.writeframes(bytes(samples))


def _write_synthetic_ogg(path: Path, sample_rate: int = 44100, duration: float = 1.0) -> None:
    """Create a real stereo OGG/FLAC file using PyAV."""
    with av.open(str(path), mode="w") as container:
        stream = container.add_stream("flac", rate=sample_rate)
        stream.codec_context.layout = "stereo"
        num_samples = int(sample_rate * duration)
        t = np.linspace(0, duration, num_samples, endpoint=False)
        tone = (np.sin(2 * np.pi * 440 * t) * 10000).astype(np.int16)
        # Interleave for packed s16
        interleaved = np.empty((1, num_samples * 2), dtype=np.int16)
        interleaved[0, 0::2] = tone
        interleaved[0, 1::2] = tone
        frame = av.AudioFrame.from_ndarray(interleaved, format="s16", layout="stereo")
        frame.sample_rate = sample_rate
        for packet in stream.encode(frame):
            container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)


def test_extract_wav_from_flac_creates_16khz_mono_pcm(tmp_path: Path) -> None:
    src = tmp_path / "sample.flac"
    _write_synthetic_ogg(src, sample_rate=44100, duration=1.0)

    wav_path, duration = extract_wav(src, keep_wav=True)

    assert wav_path == tmp_path / "sample.wav"
    assert wav_path.is_file()
    assert abs(duration - 1.0) < 0.05

    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert abs((wf.getnframes() / 16000.0) - 1.0) < 0.05

    # Ensure no leftover .tmp files
    assert not list(tmp_path.glob("*.tmp*"))


def test_extract_wav_does_not_overwrite_existing_wav_input(tmp_path: Path) -> None:
    src = tmp_path / "recording.wav"
    _write_synthetic_wav(src, sample_rate=44100, channels=2, duration=0.5)
    original_bytes = src.read_bytes()

    audio_path, duration = extract_wav(src, keep_wav=True)

    assert audio_path == src
    assert src.read_bytes() == original_bytes
    assert abs(duration - 0.5) < 0.05


def test_extract_wav_skips_writing_when_keep_wav_false(tmp_path: Path) -> None:
    src = tmp_path / "clip.flac"
    _write_synthetic_ogg(src, sample_rate=44100, duration=0.5)

    audio_path, duration = extract_wav(src, keep_wav=False)

    assert audio_path == src
    assert not (tmp_path / "clip.wav").exists()
    assert abs(duration - 0.5) < 0.05


def test_extract_wav_missing_file_raises_audio_error(tmp_path: Path) -> None:
    with pytest.raises(AudioError, match="not found"):
        extract_wav(tmp_path / "does_not_exist.mp3")


@pytest.mark.parametrize("decode", [extract_wav, load_audio_float32])
def test_undecodable_file_raises_audio_error(tmp_path: Path, decode) -> None:
    src = tmp_path / "notes.mp3"
    src.write_text("this is not audio\n" * 100, encoding="utf-8")

    with pytest.raises(AudioError, match="Failed to decode"):
        decode(src)
    assert list(tmp_path.glob("*.wav")) == []
    assert not list(tmp_path.glob(".*.tmp*"))


def test_load_audio_float32_fast_path_and_resample(tmp_path: Path) -> None:
    src = tmp_path / "tone.flac"
    _write_synthetic_ogg(src, sample_rate=44100, duration=0.5)

    # PyAV resampled path directly from FLAC
    arr_flac = load_audio_float32(src)
    assert arr_flac.dtype == np.float32
    assert abs(len(arr_flac) - 8000) < 200
    assert float(np.max(np.abs(arr_flac))) <= 1.0

    # Fast stdlib wave path from extracted 16 kHz mono WAV
    wav_path, _ = extract_wav(src, keep_wav=True)
    assert wav_path != src
    arr_wav = load_audio_float32(wav_path)
    assert arr_wav.dtype == np.float32
    assert abs(len(arr_wav) - 8000) < 200
    assert float(np.max(np.abs(arr_wav))) <= 1.0
