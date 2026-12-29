"""Formatting helpers for `transcribe`."""

from __future__ import annotations


def format_duration(seconds: float) -> str:
    """Format a duration in seconds as a human-readable string."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def format_bytes(num_bytes: int) -> str:
    """Format a byte count in 1024-based units, or "-" when there is nothing to show."""
    if num_bytes <= 0:
        return "-"
    units = ("B", "KB", "MB", "GB", "TB")
    size = float(num_bytes)
    for unit in units:
        if size < 1024.0 or unit == units[-1]:
            return f"{size:.1f} {unit}" if unit != "B" else f"{int(size)} B"
        size /= 1024.0
