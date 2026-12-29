"""PyAV-based audio probing and 16 kHz mono PCM WAV extraction."""

from __future__ import annotations

import contextlib
import itertools
import wave
from collections.abc import Iterator
from pathlib import Path
from typing import TYPE_CHECKING

from transcribe.cleanup import atomic_path

# `av` and `numpy` are slow to import, so they are loaded only when audio is touched.
if TYPE_CHECKING:
    import av
    import numpy as np

TARGET_SAMPLE_RATE = 16000
TARGET_CHANNELS = 1
TARGET_SAMPLE_WIDTH = 2  # 16-bit signed PCM (s16)


class AudioError(RuntimeError):
    """Raised when an input audio/video file cannot be read or decoded."""


@contextlib.contextmanager
def _open_audio(path: Path) -> Iterator[tuple[av.container.InputContainer, av.stream.Stream]]:
    """Open `path` and yield its container and first audio stream.

    Decode errors raised inside the `with` block are reported as `AudioError`.
    """
    import av

    if not path.is_file():
        raise AudioError(f"Input file not found: {path}")

    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                raise AudioError(f"No audio stream found in: {path}")
            yield container, container.streams.audio[0]
    except av.FFmpegError as exc:
        raise AudioError(f"Failed to decode audio from '{path}': {exc}") from exc


def _iter_pcm16(
    container: av.container.InputContainer, stream: av.stream.Stream
) -> Iterator[bytes]:
    """Decode `stream` into 16 kHz mono 16-bit PCM chunks."""
    import av

    resampler = av.AudioResampler(format="s16", layout="mono", rate=TARGET_SAMPLE_RATE)
    # The trailing None flushes samples still buffered in the resampler.
    for frame in itertools.chain(container.decode(stream), [None]):
        for resampled in resampler.resample(frame):
            # The plane may be padded past the last sample.
            yield bytes(resampled.planes[0])[: resampled.samples * TARGET_SAMPLE_WIDTH]


def _estimate_container_duration(
    container: av.container.InputContainer, stream: av.stream.Stream
) -> float:
    """Estimate duration in seconds from stream or container headers."""
    import av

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


def extract_wav(input_path: Path, keep_wav: bool = True) -> tuple[Path, float]:
    """Probe input audio/video and optionally extract a 16 kHz mono PCM WAV next to it.

    Returns:
        (audio_path_for_whisper, duration_seconds). The path is `input_path` itself
        unless a WAV was written.

    Notes:
        - If `input_path` is already a `.wav` file, it is never overwritten in place.
        - If `keep_wav` is False, no `.wav` file is written and `input_path` is returned directly.
        - Writes atomically via a `.tmp` file registered with cleanup handlers.
    """
    with _open_audio(input_path) as (container, stream):
        header_duration = _estimate_container_duration(container, stream)

        if input_path.suffix.lower() == ".wav":
            return input_path, header_duration or _probe_wav_duration(input_path)
        if not keep_wav:
            return input_path, header_duration

        wav_path = input_path.with_suffix(".wav")
        total_bytes = 0
        with atomic_path(wav_path) as tmp_path, wave.open(str(tmp_path), "wb") as wf:
            wf.setnchannels(TARGET_CHANNELS)
            wf.setsampwidth(TARGET_SAMPLE_WIDTH)
            wf.setframerate(TARGET_SAMPLE_RATE)
            for chunk in _iter_pcm16(container, stream):
                wf.writeframesraw(chunk)
                total_bytes += len(chunk)

        duration = total_bytes / (TARGET_SAMPLE_WIDTH * TARGET_SAMPLE_RATE)
        return wav_path, duration or header_duration


def load_audio_float32(audio_path: Path) -> np.ndarray:
    """Decode any audio/video file into a 16 kHz mono float32 array in [-1.0, 1.0].

    Fast-paths 16 kHz mono 16-bit PCM WAV files directly via stdlib `wave`, and
    decodes all other formats cleanly with PyAV (avoiding faster-whisper's
    PyAV 19 `metadata_errors` incompatibility).
    """
    import numpy as np

    pcm: bytes | None = None
    if audio_path.suffix.lower() == ".wav" and audio_path.is_file():
        with contextlib.suppress(wave.Error), wave.open(str(audio_path), "rb") as wf:
            if (
                wf.getnchannels() == TARGET_CHANNELS
                and wf.getsampwidth() == TARGET_SAMPLE_WIDTH
                and wf.getframerate() == TARGET_SAMPLE_RATE
            ):
                pcm = wf.readframes(wf.getnframes())

    if pcm is None:
        with _open_audio(audio_path) as (container, stream):
            pcm = b"".join(_iter_pcm16(container, stream))

    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    samples /= 32768.0  # in place, to avoid a second full-size array
    return samples
