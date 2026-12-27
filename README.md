# transcribe

Portable Linux CLI for transcribing audio and video files to text locally using [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper) (CTranslate2).

Clone on any Linux machine, run `./setup.sh`, and run `transcribe <file>` from any directory.

## Features

- **One-command Linux setup**: `./setup.sh` installs [`uv`](https://docs.astral.sh/uv/) if needed, auto-detects NVIDIA GPUs, installs `transcribe` globally into `~/.local/bin`, and downloads the default `large-v3-turbo` model — no `cmake`, `g++`, `nvcc`, `sudo`, or system `ffmpeg` required.
- **Automatic GPU acceleration + CPU fallback**: Uses Python CUDA runtime wheels on NVIDIA GPUs (automatically selecting `int8_float16` on ≤ 4.5 GB VRAM GPUs to prevent OOM, `float16` on larger GPUs) and falls back cleanly to `int8` CPU on non-NVIDIA machines or on CUDA errors.
- **Zero lingering processes**: Runs single-process in memory with explicit model/CUDA teardown, atomic `.tmp` output writes, `SIGINT`/`SIGTERM`/`SIGHUP` cleanup, and a shutdown watchdog so nothing ever keeps burning CPU/GPU after finishing or canceling.
- **Clean outputs**: Extracts a 16 kHz mono PCM `<name>.wav` (via bundled PyAV) and writes clean plain text `<name>.txt` next to your input file, with Silero VAD enabled by default to skip silence and avoid repetition loops.
- **Self-contained XDG model management**: Models live in `~/.local/share/transcribe/models` and settings in `~/.config/transcribe/config.toml`.

## Quick Start

```bash
git clone <your-repo-url> transcribe
cd transcribe
./setup.sh
```

Then from **any** directory:

```bash
transcribe meeting.mp4
# Produces:
#   meeting.wav  (16 kHz mono PCM WAV)
#   meeting.txt  (clean plain text transcript)
```

### Setup Options

```bash
./setup.sh --cpu                  # Force CPU-only install (skip CUDA wheels)
./setup.sh --cuda                 # Force installing CUDA runtime wheels
./setup.sh --model small          # Download a different default model
./setup.sh --skip-model           # Install CLI without downloading a model yet
./setup.sh --dev                  # Editable install for local development
```

## Usage

### Transcribing Files

```bash
transcribe audio.mp3                        # Default: large-v3-turbo, auto GPU/CPU, VAD on
transcribe video.mp4 --live                 # Stream decoded text live while transcribing
transcribe interview.m4a -l en              # Force language instead of auto-detect
transcribe lecture.mp4 -m large-v3          # Override model for a single run
transcribe clip.mp3 --device cpu            # Force CPU for this run
transcribe audio.wav --no-vad               # Disable Silero VAD filter
transcribe clip.mp4 --no-wav                # Skip writing intermediate .wav file
transcribe clip.mp4 --no-clobber            # Refuse to overwrite existing .txt
transcribe clip.mp4 --free-vram             # Run `ollama stop` on loaded models before GPU run
transcribe clip.mp4 -o /tmp/notes.txt       # Custom output .txt path
```

### Managing Models

```bash
transcribe model list                       # List available & downloaded models with sizes
transcribe model download small             # Download a model
transcribe model default large-v3-turbo     # Set active default model (downloads if missing)
transcribe model update                     # Check Hugging Face for updates to default model
transcribe model update large-v3-turbo      # Check a specific model for updates
transcribe model remove small               # Delete a downloaded model to reclaim disk space
```

You can also use any CTranslate2 Whisper repository on Hugging Face directly, e.g. `transcribe model download owner/repo-name`.

### Configuration & Diagnostics

```bash
transcribe config show                      # Show current settings & XDG paths
transcribe config set language en           # Persist a default setting
transcribe config set vad false             # Disable Silero VAD by default
transcribe config reset                     # Reset config.toml to defaults
transcribe doctor                           # Verify GPU/CUDA, model, and PATH
```

## Development

```bash
uv run pytest -v
uv run ruff check src tests
```
