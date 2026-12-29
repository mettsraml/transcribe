"""Signal handling, temporary file cleanup, and shutdown watchdog."""

from __future__ import annotations

import contextlib
import os
import signal
import sys
import threading
from collections.abc import Iterator
from pathlib import Path
from typing import Any

# Re-entrant: signal handlers run on the main thread and may interrupt a lock holder.
_lock = threading.RLock()
_temp_files: set[Path] = set()
_sigint_count = 0


def register_temp_file(path: Path) -> None:
    """Track a temporary file so it is removed on abnormal exit or signal."""
    with _lock:
        _temp_files.add(path)


def unregister_temp_file(path: Path) -> None:
    """Stop tracking a temporary file (e.g. after atomic rename or removal)."""
    with _lock:
        _temp_files.discard(path)


def cleanup_temp_files() -> None:
    """Best-effort deletion of all tracked temporary files."""
    with _lock:
        paths = list(_temp_files)
        _temp_files.clear()
    for path in paths:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


@contextlib.contextmanager
def atomic_path(dest: Path) -> Iterator[Path]:
    """Yield a tracked temp path next to `dest`, renaming it over `dest` on success."""
    tmp_path = dest.with_name(f".{dest.name}.tmp.{os.getpid()}")
    register_temp_file(tmp_path)
    try:
        yield tmp_path
        os.replace(tmp_path, dest)
    finally:
        tmp_path.unlink(missing_ok=True)
        unregister_temp_file(tmp_path)


def _write_stderr(msg: str) -> None:
    with contextlib.suppress(OSError):
        os.write(sys.stderr.fileno(), msg.encode("utf-8", errors="replace"))


def _handle_sigint(signum: int, frame: Any) -> None:
    global _sigint_count
    _sigint_count += 1
    cleanup_temp_files()
    if _sigint_count == 1:
        _write_stderr("\nInterrupted (Ctrl+C). Cleaning up... (press Ctrl+C again to force quit)\n")
        raise KeyboardInterrupt
    _write_stderr("\nForce quitting.\n")
    os._exit(130)


def _handle_terminate(signum: int, frame: Any) -> None:
    cleanup_temp_files()
    exit_code = 128 + signum
    _write_stderr(f"\nReceived signal {signum}. Cleaned up temporary files and exiting.\n")
    os._exit(exit_code)


def install_signal_handlers() -> None:
    """Install SIGINT, SIGTERM, and SIGHUP handlers to prevent orphaned processes."""
    global _sigint_count
    _sigint_count = 0
    signal.signal(signal.SIGINT, _handle_sigint)
    signal.signal(signal.SIGTERM, _handle_terminate)
    if hasattr(signal, "SIGHUP"):
        signal.signal(signal.SIGHUP, _handle_terminate)


def arm_shutdown_watchdog(seconds: int = 5) -> None:
    """Arm an OS-level SIGALRM watchdog before interpreter teardown.

    If a native C++/CUDA driver destructor deadlocks during Py_Finalize(),
    the kernel terminates the process after `seconds` instead of leaving a
    background process consuming CPU/GPU/battery.
    """
    if hasattr(signal, "SIGALRM") and hasattr(signal, "alarm"):
        signal.signal(signal.SIGALRM, signal.SIG_DFL)
        signal.alarm(seconds)
