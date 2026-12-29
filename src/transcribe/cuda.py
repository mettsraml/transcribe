"""Linux NVIDIA CUDA wheel discovery, GPU probing, and compute selection."""

from __future__ import annotations

import ctypes
import importlib.util
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

REEXEC_ENV_VAR = "_TRANSCRIBE_CUDA_REEXEC"
LOW_VRAM_THRESHOLD_MB = 4500


@dataclass
class GpuInfo:
    available: bool
    name: str | None = None
    vram_mb: int | None = None
    missing_libs: list[str] = field(default_factory=list)

    @property
    def cuda_libs_ready(self) -> bool:
        return self.available and not self.missing_libs


def find_nvidia_lib_dirs() -> list[Path]:
    """Locate `nvidia/*/lib` directories installed via Python CUDA wheels."""
    dirs: list[Path] = []
    seen: set[Path] = set()

    for pkg in ("nvidia.cublas", "nvidia.cudnn"):
        try:
            spec = importlib.util.find_spec(pkg)
        except (ModuleNotFoundError, ValueError):
            spec = None
        if spec and spec.submodule_search_locations:
            for loc in spec.submodule_search_locations:
                lib_dir = (Path(loc) / "lib").resolve()
                if lib_dir.is_dir() and lib_dir not in seen and any(lib_dir.glob("*.so*")):
                    seen.add(lib_dir)
                    dirs.append(lib_dir)

    return dirs


def ensure_cuda_library_path() -> None:
    """Re-exec with venv NVIDIA wheel `lib` directories in LD_LIBRARY_PATH.

    On Linux, glibc reads LD_LIBRARY_PATH only at process start. When
    `nvidia-cublas-cu12` and `nvidia-cudnn-cu12` are installed inside a uv tool
    venv, prepending their `lib/` directories before importing `ctranslate2`
    allows CUDA execution without system-wide CUDA toolkit installation.
    """
    if not sys.platform.startswith("linux"):
        return
    if os.environ.get(REEXEC_ENV_VAR) == "1":
        return

    lib_dirs = find_nvidia_lib_dirs()
    if not lib_dirs:
        return

    existing = [p for p in os.environ.get("LD_LIBRARY_PATH", "").split(":") if p]
    existing_resolved = {Path(p).resolve() for p in existing if Path(p).exists()}
    missing = [str(d) for d in lib_dirs if d not in existing_resolved]
    if not missing:
        return

    new_ld = ":".join(missing + existing)
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = new_ld
    env[REEXEC_ENV_VAR] = "1"
    os.execve(sys.executable, [sys.executable, *sys.argv], env)


def _query_nvidia_smi() -> tuple[str | None, int | None]:
    """Query primary GPU name and total VRAM (MiB) via nvidia-smi."""
    if not shutil.which("nvidia-smi"):
        return None, None
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None, None

    if proc.returncode != 0 or not proc.stdout.strip():
        return None, None

    first_line = proc.stdout.strip().splitlines()[0]
    parts = [p.strip() for p in first_line.split(",")]
    name = parts[0] if parts else None
    vram_mb: int | None = None
    if len(parts) >= 2:
        try:
            vram_mb = int(float(parts[1]))
        except ValueError:
            vram_mb = None
    return name, vram_mb


def _missing_cuda_libs() -> list[str]:
    """Return the CUDA runtime libraries the dynamic linker cannot load."""
    missing: list[str] = []
    # cuBLAS 12 and cuDNN 9 are required by CTranslate2 >= 4.x
    required = [
        ("libcublas.so.12", ("libcublas.so.12",)),
        ("libcudnn_ops.so.9", ("libcudnn_ops.so.9", "libcudnn.so.9")),
    ]
    for label, candidates in required:
        for soname in candidates:
            try:
                ctypes.CDLL(soname)
                break
            except OSError:
                continue
        else:
            missing.append(label)
    return missing


def probe_gpu() -> GpuInfo:
    """Detect NVIDIA GPU, VRAM, and shared library readiness."""
    name, vram_mb = _query_nvidia_smi()

    try:
        import ctranslate2

        available = ctranslate2.get_cuda_device_count() > 0
    except Exception:
        available = False

    missing_libs = _missing_cuda_libs() if available else []
    return GpuInfo(available=available, name=name, vram_mb=vram_mb, missing_libs=missing_libs)


def select_device_and_compute(
    device_pref: str,
    compute_pref: str,
    gpu_info: GpuInfo,
) -> tuple[str, str]:
    """Choose the best (device, compute_type) pair for the current hardware."""
    use_cuda = device_pref == "cuda" or (device_pref == "auto" and gpu_info.cuda_libs_ready)

    if not use_cuda:
        return "cpu", compute_pref if compute_pref != "auto" else "int8"
    if compute_pref != "auto":
        return "cuda", compute_pref
    if gpu_info.vram_mb is not None and gpu_info.vram_mb <= LOW_VRAM_THRESHOLD_MB:
        return "cuda", "int8_float16"
    return "cuda", "float16"


def free_ollama_vram() -> list[str]:
    """Unload any active Ollama models via `ollama stop` without killing the daemon."""
    if not shutil.which("ollama"):
        return []
    try:
        ps = subprocess.run(
            ["ollama", "ps"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return []

    if ps.returncode != 0:
        return []

    stopped: list[str] = []
    lines = ps.stdout.strip().splitlines()
    for line in lines[1:]:
        parts = line.split()
        if not parts:
            continue
        model_name = parts[0]
        try:
            stop = subprocess.run(
                ["ollama", "stop", model_name],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if stop.returncode == 0:
                stopped.append(model_name)
        except (OSError, subprocess.SubprocessError):
            continue
    return stopped
