#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODE="auto"        # auto | cuda | cpu
MODEL=""           # empty -> use default from config (large-v3-turbo)
SKIP_MODEL=0
EDITABLE=0

usage() {
    cat <<'EOF'
Usage: ./setup.sh [options]

Bootstrap the `transcribe` CLI on Linux using uv.

Options:
  --cuda            Force installing NVIDIA CUDA runtime wheels
  --cpu             Force CPU-only installation (skip CUDA wheels)
  --model NAME      Download a specific Whisper model during setup (default: large-v3-turbo)
  --skip-model      Skip downloading the Whisper model during setup
  --dev             Install in editable mode for local development
  -h, --help        Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --cuda)
            MODE="cuda"
            shift
            ;;
        --cpu)
            MODE="cpu"
            shift
            ;;
        --model)
            if [[ $# -lt 2 ]]; then
                echo "Error: --model requires a model name." >&2
                exit 1
            fi
            MODEL="$2"
            shift 2
            ;;
        --skip-model)
            SKIP_MODEL=1
            shift
            ;;
        --dev)
            EDITABLE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Error: Unknown option '$1'" >&2
            usage >&2
            exit 1
            ;;
    esac
done

echo "==> Setting up transcribe CLI from: $SCRIPT_DIR"

# 1. Ensure ~/.local/bin is in PATH for this session
export PATH="$HOME/.local/bin:$PATH"

# 2. Install uv if not present
if ! command -v uv >/dev/null 2>&1; then
    echo "==> uv not found. Installing uv..."
    if command -v curl >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    elif command -v wget >/dev/null 2>&1; then
        wget -qO- https://astral.sh/uv/install.sh | sh
    else
        echo "Error: Neither curl nor wget is available to install uv." >&2
        exit 1
    fi
    export PATH="$HOME/.local/bin:$PATH"
fi

echo "==> Using uv: $(uv --version)"

# 3. Auto-detect NVIDIA GPU unless overridden
USE_CUDA=0
if [[ "$MODE" == "cuda" ]]; then
    USE_CUDA=1
elif [[ "$MODE" == "cpu" ]]; then
    USE_CUDA=0
else
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        USE_CUDA=1
        GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || true)"
        echo "==> NVIDIA GPU detected: ${GPU_NAME:-unknown} (installing with CUDA wheels)"
    else
        echo "==> No NVIDIA GPU detected (installing CPU-only build)"
    fi
fi

# 4. Install global `transcribe` CLI via uv tool
INSTALL_TARGET="$SCRIPT_DIR"
if [[ "$USE_CUDA" -eq 1 ]]; then
    INSTALL_TARGET="${SCRIPT_DIR}[cuda]"
fi

INSTALL_ARGS=(tool install --force --python 3.12)
if [[ "$EDITABLE" -eq 1 ]]; then
    INSTALL_ARGS+=(--editable)
fi
INSTALL_ARGS+=("$INSTALL_TARGET")

echo "==> Installing global 'transcribe' command into ~/.local/bin..."
uv "${INSTALL_ARGS[@]}"

TRANSCRIBE_BIN="$HOME/.local/bin/transcribe"
if [[ ! -x "$TRANSCRIBE_BIN" ]]; then
    echo "Error: Expected binary at $TRANSCRIBE_BIN after installation." >&2
    exit 1
fi

# 5. Ensure ~/.local/bin is configured in shell PATH
if ! echo ":$PATH:" | grep -q ":$HOME/.local/bin:"; then
    echo "==> Adding ~/.local/bin to your shell PATH..."
    uv tool update-shell || true
fi

# 6. Download Whisper model
if [[ "$SKIP_MODEL" -eq 0 ]]; then
    if [[ -n "$MODEL" ]]; then
        echo "==> Downloading Whisper model '$MODEL' and setting as default..."
        "$TRANSCRIBE_BIN" model default "$MODEL"
    else
        echo "==> Downloading default Whisper model (large-v3-turbo)..."
        "$TRANSCRIBE_BIN" model download large-v3-turbo
    fi
fi

# 7. Run self-check
echo ""
echo "==> Running self-check..."
"$TRANSCRIBE_BIN" doctor

echo ""
echo "Setup complete! You can now run 'transcribe <file>' from any directory."
