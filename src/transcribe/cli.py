"""Command-line interface for `transcribe`."""

from __future__ import annotations

import argparse
import platform
import shutil
import sys
from dataclasses import asdict
from pathlib import Path

from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table

from transcribe import __version__
from transcribe.audio import AudioError, extract_wav
from transcribe.cleanup import arm_shutdown_watchdog, cleanup_temp_files, install_signal_handlers
from transcribe.config import (
    VALID_COMPUTE_TYPES,
    VALID_DEVICES,
    config_path,
    load_config,
    models_dir,
    reset_config,
    save_config,
    set_config_value,
)
from transcribe.cuda import (
    ensure_cuda_library_path,
    free_ollama_vram,
    probe_gpu,
    select_device_and_compute,
)
from transcribe.engine import SegmentEvent, transcribe_audio
from transcribe.models import (
    canonical_model_name,
    download_model,
    format_bytes,
    get_model_dir,
    is_model_installed,
    list_models,
    remove_model,
    update_model,
)

SUBCOMMANDS = {"model", "models", "config", "doctor"}

console = Console()
err_console = Console(stderr=True)


def _format_duration(seconds: float) -> str:
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


def _build_top_level_help() -> str:
    return f"""transcribe {__version__} — Local audio/video to text CLI (faster-whisper)

Usage:
  transcribe <input_file> [options]     Transcribe an audio or video file to .txt
  transcribe model <action>             Manage Whisper models (list/download/default/update/remove)
  transcribe config <action>            View or update defaults (show, set, reset)
  transcribe doctor                     Check GPU/CUDA, models, and PATH

Transcription Options:
  -m, --model NAME          Whisper model name or HF repo ID (default from config)
  -l, --language CODE       Force language code (e.g. en, de); default: auto-detect
  --device auto|cuda|cpu    Override compute device
  --compute-type TYPE       Override CTranslate2 compute type
  --no-vad                  Disable Silero VAD silence filtering
  --no-wav                  Skip writing intermediate <name>.wav file
  --no-clobber              Refuse to overwrite an existing .txt file
  --live                    Stream transcribed text lines live to terminal
  --free-vram               Run `ollama stop` on active models before GPU inference
  -o, --output PATH         Custom output .txt path (default: <input_stem>.txt)
  -V, --version             Show version and exit
  -h, --help                Show this help message and exit
"""


def _build_transcribe_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="transcribe",
        description="Transcribe an audio or video file to clean plain text.",
    )
    parser.add_argument("input_file", type=Path, help="Path to audio or video file")
    parser.add_argument("-m", "--model", help="Whisper model name or Hugging Face repo ID")
    parser.add_argument("-l", "--language", help="Force language code (e.g. en, de)")
    parser.add_argument("--device", choices=VALID_DEVICES, help="Compute device override")
    parser.add_argument(
        "--compute-type", choices=VALID_COMPUTE_TYPES, help="CTranslate2 compute type override"
    )
    parser.add_argument("--no-vad", action="store_true", help="Disable Silero VAD filter")
    parser.add_argument("--no-wav", action="store_true", help="Do not write intermediate .wav file")
    parser.add_argument(
        "--no-clobber", action="store_true", help="Fail if output .txt already exists"
    )
    parser.add_argument(
        "--live", action="store_true", help="Print decoded text segments live to terminal"
    )
    parser.add_argument(
        "--free-vram",
        action="store_true",
        help="Unload active Ollama models via `ollama stop` before GPU transcription",
    )
    parser.add_argument("-o", "--output", type=Path, help="Custom output .txt path")
    return parser


def _build_model_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="transcribe model", description="Manage Whisper models.")
    sub = parser.add_subparsers(dest="action", required=True)

    sub.add_parser("list", help="List available and downloaded models")

    dl = sub.add_parser("download", help="Download a Whisper model into XDG storage")
    dl.add_argument("name", help="Model name (e.g. large-v3-turbo, small) or HF repo ID")
    dl.add_argument("--force", action="store_true", help="Re-download even if already installed")

    default = sub.add_parser("default", help="Set the default model (downloads if missing)")
    default.add_argument("name", help="Model name or HF repo ID")
    default.add_argument(
        "--no-download", action="store_true", help="Only update config without downloading now"
    )

    upd = sub.add_parser("update", help="Check Hugging Face for updates to a model")
    upd.add_argument("name", nargs="?", help="Model name (defaults to active default model)")

    rm = sub.add_parser("remove", help="Delete a downloaded model from local storage")
    rm.add_argument("name", help="Model name to remove")

    return parser


def _build_config_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="transcribe config", description="Manage defaults.")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("show", help="Show active configuration and XDG paths")

    set_p = sub.add_parser("set", help="Set a configuration value")
    set_p.add_argument(
        "key",
        help="Config key (model, device, compute_type, vad, beam_size, language, keep_wav)",
    )
    set_p.add_argument("value", help="New value")

    sub.add_parser("reset", help="Reset configuration to defaults")
    return parser


def _cmd_model(argv: list[str]) -> int:
    parser = _build_model_parser()
    args = parser.parse_args(argv)
    cfg = load_config()

    if args.action == "list":
        statuses = list_models(active_default=cfg.model)
        table = Table(title=f"Whisper Models ({models_dir()})")
        table.add_column("Model", style="bold")
        table.add_column("Status")
        table.add_column("Disk Size", justify="right")
        table.add_column("Approx Size", justify="right")
        table.add_column("Description")

        for item in statuses:
            label = f"{item.name} *" if item.is_default else item.name
            status = "[green]installed[/green]" if item.installed else "[dim]available[/dim]"
            table.add_row(
                label,
                status,
                format_bytes(item.disk_bytes),
                item.approx_size,
                item.description,
            )
        console.print(table)
        console.print("[dim]* active default model[/dim]")
        return 0

    if args.action == "download":
        canonical = canonical_model_name(args.name)
        model_path = get_model_dir(canonical)
        console.print(f"Downloading model [bold]{canonical}[/bold] into {model_path}...")
        path = download_model(canonical, force=args.force)
        console.print(f"[green]Model ready:[/green] {path}")
        return 0

    if args.action == "default":
        canonical = canonical_model_name(args.name)
        if not args.no_download and not is_model_installed(canonical):
            console.print(f"Downloading model [bold]{canonical}[/bold]...")
            download_model(canonical)
        cfg.model = canonical
        save_config(cfg)
        console.print(f"[green]Default model set to:[/green] [bold]{canonical}[/bold]")
        return 0

    if args.action == "update":
        target = canonical_model_name(args.name or cfg.model)
        console.print(f"Checking Hugging Face for updates to [bold]{target}[/bold]...")
        result = update_model(target)
        if result.updated:
            prev = (result.previous_revision or "none")[:8]
            curr = (result.current_revision or "latest")[:8]
            console.print(f"[green]Updated {result.name}[/green] ({prev} -> {curr})")
        else:
            curr = (result.current_revision or "unknown")[:8]
            console.print(f"[green]{result.name} is already up to date[/green] (rev {curr})")
        return 0

    if args.action == "remove":
        canonical = canonical_model_name(args.name)
        if remove_model(canonical):
            console.print(f"[green]Removed model:[/green] {canonical}")
            if canonical == canonical_model_name(cfg.model):
                console.print(
                    "[yellow]Note:[/yellow] This was your default model. "
                    "It will re-download on next run or switch with "
                    "`transcribe model default <name>`."
                )
            return 0
        err_console.print(f"[yellow]Model '{canonical}' is not installed.[/yellow]")
        return 1

    return 1


def _cmd_config(argv: list[str]) -> int:
    parser = _build_config_parser()
    args = parser.parse_args(argv)

    if args.action == "show":
        cfg = load_config()
        table = Table(title=f"Configuration ({config_path()})")
        table.add_column("Key", style="bold")
        table.add_column("Value")
        for key, value in asdict(cfg).items():
            table.add_row(key, "auto" if value is None else str(value))
        table.add_row("models_dir", str(models_dir()))
        console.print(table)
        return 0

    if args.action == "set":
        cfg = set_config_value(args.key, args.value)
        val = getattr(cfg, args.key)
        console.print(f"[green]Updated {args.key}[/green] = {'auto' if val is None else val}")
        return 0

    if args.action == "reset":
        reset_config()
        console.print(f"[green]Reset configuration to defaults:[/green] {config_path()}")
        return 0

    return 1


def _cmd_doctor() -> int:
    import av
    import ctranslate2
    import faster_whisper

    cfg = load_config()
    gpu = probe_gpu()
    device, compute_type = select_device_and_compute(cfg.device, cfg.compute_type, gpu)
    exe_path = shutil.which("transcribe") or "(not found in PATH)"
    model_ok = is_model_installed(cfg.model)

    table = Table(title=f"transcribe doctor (v{__version__})")
    table.add_column("Check", style="bold")
    table.add_column("Status")

    table.add_row("CLI binary", exe_path)
    table.add_row("Python", f"{platform.python_version()} ({sys.executable})")
    table.add_row(
        "Libraries",
        (
            f"faster-whisper {faster_whisper.__version__}, "
            f"ctranslate2 {ctranslate2.__version__}, PyAV {av.__version__}"
        ),
    )

    if gpu.available and gpu.cuda_libs_ready:
        vram = f", {gpu.vram_mb} MiB VRAM" if gpu.vram_mb else ""
        gpu_str = f"[green]Ready[/green] — {gpu.name or 'NVIDIA GPU'}{vram}"
    elif gpu.available and not gpu.cuda_libs_ready:
        missing = ", ".join(gpu.missing_libs)
        gpu_str = (
            f"[yellow]GPU found ({gpu.name}) but missing libs: {missing}[/yellow] "
            "(CPU fallback active)"
        )
    else:
        gpu_str = "[dim]No CUDA GPU detected — using CPU[/dim]"
    table.add_row("GPU / CUDA", gpu_str)
    table.add_row("Selected runtime", f"{device} ({compute_type})")

    model_str = (
        f"[green]{cfg.model} (installed)[/green] at {get_model_dir(cfg.model)}"
        if model_ok
        else f"[yellow]{cfg.model} (not downloaded yet)[/yellow]"
    )
    table.add_row("Default model", model_str)
    table.add_row("Config file", str(config_path()))

    console.print(table)
    return 0


def _cmd_transcribe(argv: list[str]) -> int:
    parser = _build_transcribe_parser()
    args = parser.parse_args(argv)
    cfg = load_config()

    input_path: Path = args.input_file.expanduser().resolve()
    if not input_path.is_file():
        err_console.print(f"[red]Error:[/red] Input file not found: {input_path}")
        return 1

    output_path: Path = (
        args.output.expanduser().resolve()
        if args.output
        else input_path.with_suffix(".txt")
    )
    if args.no_clobber and output_path.exists():
        err_console.print(
            f"[red]Error:[/red] Output already exists (--no-clobber): {output_path}"
        )
        return 1

    model_name = canonical_model_name(args.model or cfg.model)
    device_pref = args.device or cfg.device
    compute_pref = args.compute_type or cfg.compute_type
    vad_enabled = False if args.no_vad else cfg.vad
    keep_wav = False if args.no_wav else cfg.keep_wav
    language = args.language if args.language is not None else cfg.language

    if not is_model_installed(model_name):
        console.print(f"Model [bold]{model_name}[/bold] not cached locally. Downloading...")
        download_model(model_name)
    model_dir = get_model_dir(model_name)

    gpu = probe_gpu()
    device, compute_type = select_device_and_compute(device_pref, compute_pref, gpu)

    if args.free_vram and device == "cuda":
        stopped = free_ollama_vram()
        if stopped:
            console.print(f"[dim]Unloaded Ollama models to free VRAM: {', '.join(stopped)}[/dim]")

    # Step 1: Audio extraction / probing via PyAV
    if keep_wav and input_path.suffix.lower() != ".wav":
        console.print(
            f"[bold]Step 1/2:[/bold] Extracting 16 kHz mono WAV from {input_path.name}..."
        )
    else:
        console.print(f"[bold]Step 1/2:[/bold] Probing audio from {input_path.name}...")

    try:
        audio_for_whisper, audio_info, wav_created = extract_wav(input_path, keep_wav=keep_wav)
    except AudioError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        return 1

    wav_output = audio_for_whisper if wav_created else None

    # Step 2: Transcription with Rich progress bar
    device_label = f"{device} ({compute_type})"
    if device == "cuda" and gpu.name:
        device_label = f"{gpu.name} ({compute_type})"
    console.print(
        f"[bold]Step 2/2:[/bold] Transcribing with [cyan]{model_name}[/cyan] "
        f"on [cyan]{device_label}[/cyan]..."
    )

    total_dur = audio_info.duration_seconds if audio_info.duration_seconds > 0 else None

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
        transient=False,
    ) as progress:
        task_id = progress.add_task("Transcribing", total=total_dur)

        def _on_segment(seg: SegmentEvent, whisper_dur: float) -> None:
            if total_dur is None and whisper_dur > 0:
                progress.update(task_id, total=whisper_dur)
            target = min(seg.end, whisper_dur) if whisper_dur > 0 else seg.end
            progress.update(task_id, completed=target)
            if args.live and seg.text:
                ts = f"[{seg.start:6.1f}s -> {seg.end:6.1f}s]"
                progress.console.print(f"[dim]{ts}[/dim] {seg.text}")

        def _on_warning(msg: str) -> None:
            progress.console.print(f"[yellow]Warning:[/yellow] {msg}")

        result = transcribe_audio(
            input_path=input_path,
            audio_path=audio_for_whisper,
            wav_path=wav_output,
            output_path=output_path,
            model_name=model_name,
            model_dir=model_dir,
            device=device,
            compute_type=compute_type,
            audio_duration=audio_info.duration_seconds,
            vad_filter=vad_enabled,
            beam_size=cfg.beam_size,
            language=language,
            allow_cpu_fallback=(device_pref == "auto"),
            on_segment=_on_segment,
            on_warning=_on_warning,
        )
        if result.audio_duration > 0:
            progress.update(task_id, total=result.audio_duration, completed=result.audio_duration)

    speed_str = ""
    if result.audio_duration > 0 and result.elapsed_seconds > 0:
        speed = result.audio_duration / result.elapsed_seconds
        speed_str = f" ({speed:.1f}x realtime)"

    console.print("")
    console.print(
        f"[green bold]Done![/green bold] Transcribed {_format_duration(result.audio_duration)} "
        f"in {_format_duration(result.elapsed_seconds)}{speed_str}"
    )
    console.print(
        f"  Language: {result.language} ({result.language_probability:.0%})  |  "
        f"Device: {result.device_used} ({result.compute_type_used})  |  "
        f"VAD: {'on' if vad_enabled else 'off'}"
    )
    if result.wav_path:
        console.print(f"  Audio:    {result.wav_path}")
    console.print(f"  Output:   {result.output_path}")
    return 0


def dispatch(argv: list[str]) -> int:
    """Dispatch CLI arguments to subcommands or primary file transcription."""
    if not argv or argv[0] in {"-h", "--help"}:
        print(_build_top_level_help())
        return 0
    if argv[0] in {"-V", "--version"}:
        print(f"transcribe {__version__}")
        return 0

    first = argv[0]
    if first in SUBCOMMANDS and not Path(first).exists():
        if first in {"model", "models"}:
            return _cmd_model(argv[1:])
        if first == "config":
            return _cmd_config(argv[1:])
        if first == "doctor":
            return _cmd_doctor()

    return _cmd_transcribe(argv)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    # Only bootstrap LD_LIBRARY_PATH when running as the real CLI entrypoint
    if argv is None:
        ensure_cuda_library_path(sys.argv)
        install_signal_handlers()

    exit_code = 0
    try:
        exit_code = dispatch(args)
    except KeyboardInterrupt:
        cleanup_temp_files()
        exit_code = 130
    except ValueError as exc:
        err_console.print(f"[red]Error:[/red] {exc}")
        exit_code = 1
    finally:
        cleanup_temp_files()
        if argv is None:
            sys.stdout.flush()
            sys.stderr.flush()
            # Guard against buggy GPU/C++ teardown hangs during Py_Finalize()
            arm_shutdown_watchdog(5)

    return exit_code
