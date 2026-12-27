"""PyAV-based audio probing and 16 kHz mono PCM WAV extraction."""

from __future__ import annotations

import os
import wave
from dataclasses import dataclass
from pathlib import Path

import av
import numpy as np

from transcribe.cleanup import register_temp_file, unregister_temp_file

TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
TARGET_SAMPLE_WIDTH = 2  # 16-bit signed PCM (s16)


class AudioError(RuntimeError):
    """Raised when an input audio/video file cannot be read or decoded."""


@dataclass
class AudioInfo:
    duration_seconds: float
    sample_rate: int
    channels: int
    codec: str


def _estimate_container_duration(
    container: av.container.InputContainer, stream: av.stream.Stream
) -> float:
    """Estimate duration in seconds from stream or container headers."""
    if stream.duration is not None and stream.time_base is not None:
        dur = float(stream.duration * stream.time_base)
        if dur > 0:
            return dur
    if container.duration is not None:
        dur = float(container.duration) / float(av.time_base)
        if dur > 0:
            return dur
    return 0.0


def _probe_wav_duration(wav_path: Path) -> float:
    """Get exact duration of a WAV file via stdlib wave."""
    try:
        with wave.open(str(wav_path), "rb") as wf:
            rate = wf.getframerate()
            frames = wf.getnframes()
            if rate > 0:
                return frames / float(rate)
    except wave.Error:
        pass
    return 0.0


def extract_wav(input_path: Path, keep_wav: bool = True) -> tuple[Path, AudioInfo, bool]:
    """Probe input audio/video and optionally extract a 16 kHz mono PCM WAV next to it.

    Returns:
        (audio_path_for_whisper, AudioInfo, wav_was_created)

    Notes:
        - If `input_path` is already a `.wav` file, it is never overwritten in place.
        - If `keep_wav` is False, no `.wav` file is written and `input_path` is returned directly.
        - Writes atomically via a `.tmp` file registered with cleanup handlers.
    """
    if not input_path.is_file():
        raise AudioError(f"Input file not found: {input_path}")

    try:
        with av.open(str(input_path)) as container:
            audio_streams = container.streams.audio
            if not audio_streams:
                raise AudioError(f"No audio stream found in: {input_path}")

            stream = audio_streams[0]
            codec_name = stream.codec_context.name or "unknown"
            in_rate = int(stream.codec_context.sample_rate or 0)
            in_channels = int(stream.codec_context.channels or 0)
            header_duration = _estimate_container_duration(container, stream)

            is_already_wav = input_path.suffix.lower() == ".wav"
            if is_already_wav or not keep_wav:
                duration = header_duration
                if is_already_wav and duration <= 0:
                    duration = _probe_wav_duration(input_path)
                info = AudioInfo(
                    duration_seconds=duration,
                    sample_rate=in_rate,
                    channels=in_channels,
                    codec=codec_name,
                )
                return input_path, info, False

            wav_path = input_path.with_suffix(".wav")
            tmp_path = wav_path.with_name(f".{wav_path.name}.tmp.{os.getpid()}")
            register_temp_file(tmp_path)

            resampler = av.AudioResampler(
                format="s16",
                layout="mono",
                rate=TARGET_SAMPLE_RATE,
            )
            total_samples = 0

            try:
                with wave.open(str(tmp_path), "wb") as wf:
                    wf.setnchannels(TARGET_CHANNELS)
                    wf.setsampwidth(TARGET_SAMPLE_WIDTH)
                    wf.setframerate(TARGET_SAMPLE_RATE)

                    for frame in container.decode(stream):
                        for resampled in resampler.resample(frame):
                            pcm = bytes(resampled.planes[0])
                            expected_bytes = resampled.samples * TARGET_SAMPLE_WIDTH
                            wf.writeframesraw(pcm[:expected_bytes])
                            total_samples += resampled.samples

                    # Flush buffered samples from the resampler at EOF
                    for resampled in resampler.resample(None):
                        pcm = bytes(resampled.planes[0])
                        expected_bytes = resampled.samples * TARGET_SAMPLE_WIDTH
                        wf.writeframesraw(pcm[:expected_bytes])
                        total_samples += resampled.samples

                os.replace(tmp_path, wav_path)
                unregister_temp_file(tmp_path)
            except BaseException:
                tmp_path.unlink(missing_ok=True)
                unregister_temp_file(tmp_path)
                raise

            actual_duration = (
                total_samples / float(TARGET_SAMPLE_RATE)
                if total_samples > 0
                else header_duration
            )
            info = AudioInfo(
                duration_seconds=actual_duration,
                sample_rate=TARGET_SAMPLE_RATE,
                channels=TARGET_CHANNELS,
                codec="pcm_s16le",
            )
            return wav_path, info, True

    except AudioError:
        raise
    except av.AVError as exc:
        raise AudioError(f"Failed to decode audio from '{input_path}': {exc}") from exc


def load_audio_float32(audio_path: Path) -> np.ndarray:
    """Decode any audio/video file into a 16 kHz mono float32 array in [-1.0, 1.0].

    Fast-paths 16 kHz mono 16-bit PCM WAV files directly via stdlib `wave`, and
    decodes all other formats cleanly with PyAV (avoiding faster-whisper's
    PyAV 19 `metadata_errors` incompatibility).
    """
    if not audio_path.is_file():
        raise AudioError(f"Audio file not found: {audio_path}")

    if audio_path.suffix.lower() == ".wav":
        try:
            with wave.open(str(audio_path), "rb") as wf:
                if (
                    wf.getnchannels() == TARGET_CHANNELS
                    and wf.getsampwidth() == TARGET_SAMPLE_WIDTH
                    and wf.getframerate() == TARGET_SAMPLE_RATE
                ):
                    raw = wf.readframes(wf.getnframes())
                    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        except wave.Error:
            pass

    chunks: list[np.ndarray] = []
    try:
        with av.open(str(audio_path)) as container:
            audio_streams = container.streams.audio
            if not audio_streams:
                raise AudioError(f"No audio stream found in: {audio_path}")

            stream = audio_streams[0]
            resampler = av.AudioResampler(
                format="s16",
                layout="mono",
                rate=TARGET_SAMPLE_RATE,
            )
            for frame in container.decode(stream):
                for resampled in resampler.resample(frame):
                    pcm = bytes(resampled.planes[0])
                    expected_bytes = resampled.samples * TARGET_SAMPLE_WIDTH
                    chunks.append(np.frombuffer(pcm[:expected_bytes], dtype=np.int16).copy())
            for resampled in resampler.resample(None):
                pcm = bytes(resampled.planes[0])
                expected_bytes = resampled.samples * TARGET_SAMPLE_WIDTH
                chunks.append(np.frombuffer(pcm[:expected_bytes], dtype=np.int16).copy())
    except AudioError:
        raise
    except av.AVError as exc:
        raise AudioError(f"Failed to decode audio from '{audio_path}': {exc}") from exc

    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0
