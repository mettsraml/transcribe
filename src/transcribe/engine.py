"""faster-whisper transcription engine with CUDA->CPU fallback and clean teardown."""

from __future__ import annotations

import functools
import gc
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from transcribe.audio import load_audio_float32
from transcribe.cleanup import atomic_path


@dataclass
class SegmentEvent:
    start: float
    end: float
    text: str


@dataclass
class TranscriptionResult:
    device_used: str
    compute_type_used: str
    language: str
    language_probability: float
    audio_duration: float
    elapsed_seconds: float


def write_transcript_atomic(output_path: Path, lines: list[str]) -> None:
    """Atomically write plain-text transcript lines so interrupts never corrupt output."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(lines) + ("\n" if lines else "")
    with atomic_path(output_path) as tmp_path:
        tmp_path.write_text(content, encoding="utf-8")


def _load_whisper_model(model_dir: Path, device: str, compute_type: str) -> Any:
    from faster_whisper import WhisperModel

    return WhisperModel(
        str(model_dir),
        device=device,
        compute_type=compute_type,
        cpu_threads=os.cpu_count() or 4,
        local_files_only=True,
    )


def _run_inference(
    device: str,
    compute_type: str,
    *,
    model_dir: Path,
    audio: Any,
    vad_filter: bool,
    beam_size: int,
    language: str | None,
    on_segment: Callable[[SegmentEvent, float], None] | None,
) -> tuple[list[str], str, float, float]:
    """Load a model and transcribe with it. The model is released on return."""
    model = _load_whisper_model(model_dir, device, compute_type)
    segments_iter, info = model.transcribe(
        audio,
        beam_size=beam_size,
        vad_filter=vad_filter,
        language=language,
    )
    detected_lang = getattr(info, "language", language or "unknown")
    lang_prob = float(getattr(info, "language_probability", 0.0))
    duration = float(getattr(info, "duration", 0.0))

    lines: list[str] = []
    for seg in segments_iter:
        cleaned = seg.text.strip()
        if cleaned:
            lines.append(cleaned)
        if on_segment is not None:
            on_segment(
                SegmentEvent(start=float(seg.start), end=float(seg.end), text=cleaned),
                duration,
            )
    return lines, detected_lang, lang_prob, duration


def transcribe_audio(
    *,
    audio_path: Path,
    output_path: Path,
    model_dir: Path,
    device: str,
    compute_type: str,
    audio_duration: float,
    vad_filter: bool = True,
    beam_size: int = 5,
    language: str | None = None,
    allow_cpu_fallback: bool = True,
    on_segment: Callable[[SegmentEvent, float], None] | None = None,
    on_warning: Callable[[str], None] | None = None,
) -> TranscriptionResult:
    """Transcribe an audio file and write clean plain text atomically.

    The model lives only inside `_run_inference`, followed by `gc.collect()`, so
    CTranslate2 worker threads and CUDA VRAM are released immediately.
    """
    start_time = time.monotonic()
    run = functools.partial(
        _run_inference,
        model_dir=model_dir,
        audio=load_audio_float32(audio_path),
        vad_filter=vad_filter,
        beam_size=beam_size,
        language=language,
        on_segment=on_segment,
    )

    cuda_error: str | None = None
    try:
        try:
            output = run(device, compute_type)
        except (RuntimeError, OSError, ValueError) as exc:
            if device != "cuda" or not allow_cpu_fallback:
                raise
            cuda_error = str(exc)

        # Retry outside the `except` block: until it ends, the traceback keeps the
        # failed CUDA model alive.
        if cuda_error is not None:
            gc.collect()
            if on_warning is not None:
                on_warning(f"CUDA failed ({cuda_error}); falling back to CPU (int8)...")
            device, compute_type = "cpu", "int8"
            output = run(device, compute_type)
    finally:
        # Explicitly free CTranslate2 thread pools & CUDA contexts before exit
        gc.collect()

    lines, detected_lang, lang_prob, whisper_duration = output
    write_transcript_atomic(output_path, lines)

    return TranscriptionResult(
        device_used=device,
        compute_type_used=compute_type,
        language=detected_lang,
        language_probability=lang_prob,
        audio_duration=audio_duration if audio_duration > 0 else whisper_duration,
        elapsed_seconds=time.monotonic() - start_time,
    )
