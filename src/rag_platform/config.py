"""Central settings for the local RAG application."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# config.py is inside src/rag_platform, so the repository root is two levels
# above the package directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DeviceChoice = Literal["auto", "cpu", "cuda"]


def _project_path(environment_name: str, default: Path) -> Path:
    """Read a path setting, interpreting relative paths from the repository root."""
    configured_path = os.getenv(environment_name)
    path = Path(configured_path).expanduser() if configured_path else default

    # Anchoring relative paths here makes behavior independent of the shell's cwd.
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _required_text(environment_name: str, default: str) -> str:
    """Read a non-empty text setting and report a useful error if it is blank."""
    value = os.getenv(environment_name, default).strip()
    if not value:
        raise ValueError(f"{environment_name} must not be empty")
    return value


def _device_choice(value: str) -> DeviceChoice:
    """Validate device selection while keeping its allowed values type-safe."""
    if value == "auto":
        return value
    if value == "cpu":
        return value
    if value == "cuda":
        return value
    raise ValueError("RAG_DEVICE must be one of: auto, cpu, cuda")


@dataclass(frozen=True)
class Settings:
    """An immutable snapshot of configuration, created once at app startup.

    Keeping settings together avoids scattering model names and data paths
    throughout the modules that will use them.
    """

    project_root: Path
    model_cache_dir: Path
    chroma_persist_dir: Path
    collection_name: str
    embedding_model_name: str
    generation_model_name: str
    device: DeviceChoice

    @classmethod
    def from_environment(cls) -> "Settings":
        """Build settings from shell variables, with optional local .env overrides.

        Existing shell environment variables win over .env values. Defaults
        match the local models and Chroma collection used by our notebook.
        """
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")

        device = _device_choice(os.getenv("RAG_DEVICE", "auto").strip().lower())

        return cls(
            project_root=PROJECT_ROOT,
            model_cache_dir=_project_path(
                "RAG_MODEL_CACHE_DIR", PROJECT_ROOT / "models"
            ),
            chroma_persist_dir=_project_path(
                "RAG_CHROMA_DIR", PROJECT_ROOT / "chroma_db"
            ),
            collection_name=_required_text(
                "RAG_COLLECTION_NAME", "portfolio_project_rag"
            ),
            embedding_model_name=_required_text(
                "RAG_EMBEDDING_MODEL", "BAAI/bge-base-en-v1.5"
            ),
            generation_model_name=_required_text(
                "RAG_GENERATION_MODEL", "Qwen/Qwen3-4B-Instruct-2507"
            ),
            device=device,  # validated above so callers get a known value
        )