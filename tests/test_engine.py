"""Tests for GPU/compute selection, engine fallback, atomic writes, and temp cleanup."""

from __future__ import annotations

import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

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
    gpu_4gb = GpuInfo(available=True, name="NVIDIA T500", vram_mb=4096)
    gpu_12gb = GpuInfo(available=True, name="RTX 4070", vram_mb=12288)
    gpu_missing_libs = GpuInfo(
        available=True, name="NVIDIA T500", vram_mb=4096, missing_libs=["libcublas.so.12"]
    )
    no_gpu = GpuInfo(available=False)

    assert select_device_and_compute("auto", "auto", gpu_4gb) == ("cuda", "int8_float16")
    assert select_device_and_compute("auto", "auto", gpu_12gb) == ("cuda", "float16")
    assert select_device_and_compute("auto", "auto", gpu_missing_libs) == ("cpu", "int8")
    assert select_device_and_compute("auto", "auto", no_gpu) == ("cpu", "int8")
    assert select_device_and_compute("cpu", "auto", gpu_12gb) == ("cpu", "int8")
    assert select_device_and_compute("auto", "float16", gpu_4gb) == ("cuda", "float16")


def test_transcribe_audio_cuda_to_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[tuple[str, str]] = []
    warnings: list[str] = []
    cuda_models: list[weakref.ref[_FakeModel]] = []

    def loader(model_dir: Path, device: str, compute_type: str) -> Any:
        calls.append((device, compute_type))
        if device == "cuda":
            model = _FakeModel([], fail_on_transcribe=True)
            cuda_models.append(weakref.ref(model))
            return model
        # The failed CUDA model must be released before the CPU model is loaded.
        assert cuda_models[0]() is None
        return _FakeModel(
            [
                _FakeSegment(0.0, 2.0, "  Hello world. "),
                _FakeSegment(2.0, 4.0, " Second line. "),
            ]
        )

    monkeypatch.setattr("transcribe.engine._load_whisper_model", loader)
    monkeypatch.setattr("transcribe.engine.load_audio_float32", lambda path: "samples")
    out = tmp_path / "clip.txt"

    result = transcribe_audio(
        audio_path=tmp_path / "clip.mp4",
        output_path=out,
        model_dir=tmp_path / "model",
        device="cuda",
        compute_type="int8_float16",
        audio_duration=4.0,
        allow_cpu_fallback=True,
        on_warning=warnings.append,
    )

    assert calls == [("cuda", "int8_float16"), ("cpu", "int8")]
    assert result.device_used == "cpu"
    assert result.compute_type_used == "int8"
    assert len(warnings) == 1
    assert "CUDA out of memory" in warnings[0]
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
