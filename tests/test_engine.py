"""Tests for GPU/compute selection, engine fallback, atomic writes, and temp cleanup."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from transcribe.cleanup import cleanup_temp_files, register_temp_file, unregister_temp_file
from transcribe.cuda import GpuInfo, select_device_and_compute
from transcribe.engine import transcribe_audio, write_transcript_atomic


@dataclass
class _FakeSegment:
    start: float
    end: float
    text: str


@dataclass
class _FakeInfo:
    language: str = "en"
    language_probability: float = 0.98
    duration: float = 4.0


class _FakeModel:
    def __init__(self, segments: list[_FakeSegment], fail_on_transcribe: bool = False) -> None:
        self._segments = segments
        self._fail = fail_on_transcribe

    def transcribe(self, audio_path: str, **kwargs: Any) -> tuple[Any, _FakeInfo]:
        if self._fail:
            raise RuntimeError("CUDA out of memory")
        return iter(self._segments), _FakeInfo()


def test_select_device_and_compute_vram_aware() -> None:
    gpu_4gb = GpuInfo(
        available=True, device_count=1, name="NVIDIA T500", vram_mb=4096, cuda_libs_ready=True
    )
    gpu_12gb = GpuInfo(
        available=True, device_count=1, name="RTX 4070", vram_mb=12288, cuda_libs_ready=True
    )
    gpu_missing_libs = GpuInfo(
        available=True, device_count=1, name="NVIDIA T500", vram_mb=4096, cuda_libs_ready=False
    )
    no_gpu = GpuInfo(available=False)

    assert select_device_and_compute("auto", "auto", gpu_4gb) == ("cuda", "int8_float16")
    assert select_device_and_compute("auto", "auto", gpu_12gb) == ("cuda", "float16")
    assert select_device_and_compute("auto", "auto", gpu_missing_libs) == ("cpu", "int8")
    assert select_device_and_compute("auto", "auto", no_gpu) == ("cpu", "int8")
    assert select_device_and_compute("cpu", "auto", gpu_12gb) == ("cpu", "int8")
    assert select_device_and_compute("auto", "float16", gpu_4gb) == ("cuda", "float16")


def test_transcribe_audio_cuda_to_cpu_fallback(tmp_path: Path) -> None:
    calls: list[tuple[str, str]] = []
    warnings: list[str] = []

    def loader(model_dir: Path, device: str, compute_type: str, threads: int) -> Any:
        calls.append((device, compute_type))
        if device == "cuda":
            return _FakeModel([], fail_on_transcribe=True)
        return _FakeModel(
            [
                _FakeSegment(0.0, 2.0, "  Hello world. "),
                _FakeSegment(2.0, 4.0, " Second line. "),
            ]
        )

    inp = tmp_path / "clip.mp4"
    inp.write_bytes(b"fake")
    out = tmp_path / "clip.txt"

    result = transcribe_audio(
        input_path=inp,
        audio_path=inp,
        wav_path=tmp_path / "clip.wav",
        output_path=out,
        model_name="large-v3-turbo",
        model_dir=tmp_path / "model",
        device="cuda",
        compute_type="int8_float16",
        audio_duration=4.0,
        allow_cpu_fallback=True,
        on_warning=warnings.append,
        model_loader=loader,
    )

    assert calls == [("cuda", "int8_float16"), ("cpu", "int8")]
    assert result.device_used == "cpu"
    assert result.compute_type_used == "int8"
    assert result.fallback_reason is not None
    assert len(warnings) == 1
    assert out.read_text(encoding="utf-8") == "Hello world.\nSecond line.\n"
    assert not list(tmp_path.glob("*.tmp*"))


def test_write_transcript_atomic_and_temp_cleanup(tmp_path: Path) -> None:
    out = tmp_path / "notes.txt"
    write_transcript_atomic(out, ["Line one", "Line two"])
    assert out.read_text(encoding="utf-8") == "Line one\nLine two\n"

    tmp_file = tmp_path / ".partial.tmp.999"
    tmp_file.write_text("partial", encoding="utf-8")
    register_temp_file(tmp_file)
    cleanup_temp_files()
    assert not tmp_file.exists()

    other = tmp_path / ".other.tmp"
    other.write_text("keep", encoding="utf-8")
    register_temp_file(other)
    unregister_temp_file(other)
    cleanup_temp_files()
    assert other.exists()
