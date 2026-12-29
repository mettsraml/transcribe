"""Whisper CTranslate2 model registry and XDG local cache management."""

from __future__ import annotations

import contextlib
import shutil
from dataclasses import dataclass
from pathlib import Path

from transcribe.config import DEFAULT_MODEL, models_dir

MODEL_ALLOW_PATTERNS = [
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
]

REVISION_MARKER = ".hf_revision"


@dataclass(frozen=True)
class ModelSpec:
    name: str
    repo_id: str
    approx_size: str
    description: str


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "tiny": ModelSpec(
        name="tiny",
        repo_id="Systran/faster-whisper-tiny",
        approx_size="~75 MB",
        description="Fastest, lowest accuracy",
    ),
    "base": ModelSpec(
        name="base",
        repo_id="Systran/faster-whisper-base",
        approx_size="~145 MB",
        description="Fast, basic accuracy",
    ),
    "small": ModelSpec(
        name="small",
        repo_id="Systran/faster-whisper-small",
        approx_size="~485 MB",
        description="Good speed/accuracy balance for CPU",
    ),
    "medium": ModelSpec(
        name="medium",
        repo_id="Systran/faster-whisper-medium",
        approx_size="~1.5 GB",
        description="High accuracy, slower",
    ),
    "large-v3": ModelSpec(
        name="large-v3",
        repo_id="Systran/faster-whisper-large-v3",
        approx_size="~3.1 GB",
        description="Highest accuracy, slowest",
    ),
    "large-v3-turbo": ModelSpec(
        name="large-v3-turbo",
        repo_id="mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        approx_size="~1.6 GB",
        description="Default — near-large-v3 accuracy at 4-8x speed",
    ),
}

MODEL_ALIASES: dict[str, str] = {
    "turbo": "large-v3-turbo",
}


@dataclass
class ModelStatus:
    name: str
    approx_size: str
    description: str
    installed: bool
    is_default: bool
    disk_bytes: int


@dataclass
class UpdateResult:
    name: str
    updated: bool
    previous_revision: str | None
    current_revision: str | None


def canonical_model_name(name: str) -> str:
    cleaned = name.strip()
    return MODEL_ALIASES.get(cleaned, cleaned)


def resolve_repo_id(name: str) -> str:
    """Resolve a curated model name or alias to a Hugging Face repo ID."""
    canonical = canonical_model_name(name)
    if canonical in MODEL_REGISTRY:
        return MODEL_REGISTRY[canonical].repo_id
    if "/" in canonical and len(canonical.split("/")) == 2 and all(canonical.split("/")):
        return canonical
    valid = ", ".join(MODEL_REGISTRY.keys())
    raise ValueError(
        f"Unknown model '{name}'. Choose one of [{valid}] or a Hugging Face repo ID (owner/repo)."
    )


def get_model_dir(name: str) -> Path:
    """Return the XDG local storage directory for a given model name."""
    canonical = canonical_model_name(name)
    safe_dir = canonical.replace("/", "--")
    return models_dir() / safe_dir


def _has_model_files(model_path: Path) -> bool:
    return (model_path / "model.bin").is_file() and (model_path / "config.json").is_file()


def is_model_installed(name: str) -> bool:
    """Check whether required CTranslate2 Whisper model files exist locally."""
    return _has_model_files(get_model_dir(name))


def _dir_size_bytes(path: Path) -> int:
    if not path.is_dir():
        return 0
    total = 0
    for item in path.rglob("*"):
        if item.is_file() and not item.is_symlink():
            with contextlib.suppress(OSError):
                total += item.stat().st_size
    return total


def _read_revision(model_dir: Path) -> str | None:
    marker = model_dir / REVISION_MARKER
    if marker.is_file():
        text = marker.read_text(encoding="utf-8").strip()
        return text or None
    return None


def _write_revision(model_dir: Path, revision: str | None) -> None:
    if not revision:
        return
    (model_dir / REVISION_MARKER).write_text(f"{revision}\n", encoding="utf-8")


def _fetch_snapshot(
    repo_id: str, target_dir: Path, revision: str | None, force: bool = False
) -> None:
    """Download the model files into `target_dir` and record their revision."""
    from huggingface_hub import snapshot_download

    target_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        local_dir=str(target_dir),
        allow_patterns=MODEL_ALLOW_PATTERNS,
        force_download=force,
    )
    _write_revision(target_dir, revision)


def download_model(name: str, force: bool = False) -> Path:
    """Download a CTranslate2 Whisper model from Hugging Face into XDG models_dir."""
    canonical = canonical_model_name(name)
    repo_id = resolve_repo_id(canonical)
    target_dir = get_model_dir(canonical)

    if not force and is_model_installed(canonical):
        return target_dir

    from huggingface_hub import HfApi  # slow import, only needed to download

    # The revision is only bookkeeping, so a failed lookup must not block the download.
    remote_sha: str | None = None
    with contextlib.suppress(Exception):
        remote_sha = HfApi().model_info(repo_id).sha

    _fetch_snapshot(repo_id, target_dir, remote_sha, force=force)
    return target_dir


def update_model(name: str) -> UpdateResult:
    """Check Hugging Face for a newer revision of the model and download if changed."""
    from huggingface_hub import HfApi

    canonical = canonical_model_name(name)
    repo_id = resolve_repo_id(canonical)
    target_dir = get_model_dir(canonical)
    prev_rev = _read_revision(target_dir) if is_model_installed(canonical) else None

    remote_sha: str | None = HfApi().model_info(repo_id).sha
    updated = prev_rev is None or prev_rev != remote_sha
    if updated:
        _fetch_snapshot(repo_id, target_dir, remote_sha)

    return UpdateResult(
        name=canonical,
        updated=updated,
        previous_revision=prev_rev,
        current_revision=remote_sha,
    )


def remove_model(name: str) -> bool:
    """Remove a downloaded model directory from XDG storage."""
    canonical = canonical_model_name(name)
    target_dir = get_model_dir(canonical)
    if not target_dir.exists():
        return False
    shutil.rmtree(target_dir)
    return True


def list_models(active_default: str = DEFAULT_MODEL) -> list[ModelStatus]:
    """List curated models plus any custom locally installed Hugging Face models."""
    default_canonical = canonical_model_name(active_default)
    results: list[ModelStatus] = []
    seen_dirs: set[Path] = set()

    for spec in MODEL_REGISTRY.values():
        local_path = get_model_dir(spec.name)
        seen_dirs.add(local_path)
        installed = is_model_installed(spec.name)
        results.append(
            ModelStatus(
                name=spec.name,
                approx_size=spec.approx_size,
                description=spec.description,
                installed=installed,
                is_default=(spec.name == default_canonical),
                disk_bytes=_dir_size_bytes(local_path) if installed else 0,
            )
        )

    root = models_dir()
    if root.is_dir():
        for child in sorted(root.iterdir()):
            if child in seen_dirs or not _has_model_files(child):
                continue
            display_name = child.name.replace("--", "/")
            results.append(
                ModelStatus(
                    name=display_name,
                    approx_size="custom",
                    description="Custom Hugging Face model",
                    installed=True,
                    is_default=(display_name == default_canonical),
                    disk_bytes=_dir_size_bytes(child),
                )
            )

    return results
