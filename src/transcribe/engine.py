"""faster-whisper transcription engine with CUDA->CPU fallback and clean teardown."""

from __future__ import annotations

import gc
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from transcribe.audio import load_audio_float32
from transcribe.cleanup import register_temp_file, unregister_temp_file


@dataclass
class SegmentEvent:
    start: float
    end: float
    text: str


@dataclass
class TranscriptionResult:
    input_path: Path
    wav_path: Path | None
    output_path: Path
    model_name: str
    device_used: str
    compute_type_used: str
    language: str
    language_probability: float
    audio_duration: float
    elapsed_seconds: float
    segment_count: int
    fallback_reason: str | None = None


def write_transcript_atomic(output_path: Path, lines: list[str]) -> None:
    """Atomically write plain-text transcript lines so interrupts never corrupt output."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.tmp.{os.getpid()}")
    register_temp_file(tmp_path)
    content = "\n".join(lines) + ("\n" if lines else "")
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, output_path)
        unregister_temp_file(tmp_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        unregister_temp_file(tmp_path)
        raise


def _load_whisper_model(
    model_dir: Path,
    device: str,
    compute_type: str,
    cpu_threads: int,
) -> Any:
    from faster_whisper import WhisperModel

    return WhisperModel(
        str(model_dir),
        device=device,
        compute_type=compute_type,
        cpu_threads=cpu_threads,
        local_files_only=True,
    )


def _run_inference(
    model: Any,
    audio_input: Any,
    *,
    vad_filter: bool,
    beam_size: int,
    language: str | None,
    on_segment: Callable[[SegmentEvent, float], None] | None,
) -> tuple[list[str], str, float, float]:
    segments_iter, info = model.transcribe(
        audio_input,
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
    input_path: Path,
    audio_path: Path,
    wav_path: Path | None,
    output_path: Path,
    model_name: str,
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
    model_loader: Callable[[Path, str, str, int], Any] = _load_whisper_model,
) -> TranscriptionResult:
    """Transcribe an audio file and write clean plain text atomically.

    Guarantees explicit model teardown (`del model; gc.collect()`) in a `finally`
    block so CTranslate2 worker threads and CUDA VRAM are released immediately.
    """
    start_time = time.monotonic()
    cpu_threads = os.cpu_count() or 4
    active_device = device
    active_compute = compute_type
    fallback_reason: str | None = None

    audio_array = (
        load_audio_float32(audio_path)
        if model_loader is _load_whisper_model
        else str(audio_path)
    )

    model: Any = None
    try:
        try:
            model = model_loader(model_dir, active_device, active_compute, cpu_threads)
            lines, detected_lang, lang_prob, whisper_duration = _run_inference(
                model,
                audio_array,
                vad_filter=vad_filter,
                beam_size=beam_size,
                language=language,
                on_segment=on_segment,
            )
        except (RuntimeError, OSError, ValueError) as exc:
            if active_device != "cuda" or not allow_cpu_fallback:
                raise
            # Release any partial CUDA allocation before retrying on CPU
            model = None
            gc.collect()
            fallback_reason = str(exc)
            if on_warning is not None:
                on_warning(
                    f"CUDA failed ({exc}); falling back to CPU (int8)..."
                )
            active_device = "cpu"
            active_compute = "int8"
            model = model_loader(model_dir, active_device, active_compute, cpu_threads)
            lines, detected_lang, lang_prob, whisper_duration = _run_inference(
                model,
                audio_array,
                vad_filter=vad_filter,
                beam_size=beam_size,
                language=language,
                on_segment=on_segment,
            )
    finally:
        # Explicitly free CTranslate2 thread pools & CUDA contexts before exit
        model = None
        gc.collect()

    write_transcript_atomic(output_path, lines)
    elapsed = time.monotonic() - start_time
    final_duration = audio_duration if audio_duration > 0 else whisper_duration

    return TranscriptionResult(
        input_path=input_path,
        wav_path=wav_path,
        output_path=output_path,
        model_name=model_name,
        device_used=active_device,
        compute_type_used=active_compute,
        language=detected_lang,
        language_probability=lang_prob,
        audio_duration=final_duration,
        elapsed_seconds=elapsed,
        segment_count=len(lines),
        fallback_reason=fallback_reason,
    )
