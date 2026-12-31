"""Amnis configuration — loaded from the environment or one settings file.

Every path derives from ``data_dir`` unless explicitly overridden, so setting
``AMNIS_DATA_DIR`` alone relocates the whole installation.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Literal

from dotenv import dotenv_values
from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict, SettingsError

_DEFAULT_DATA_DIR = Path.home() / "amnis" / "data"


def env_file() -> Path:
    """The one settings file that is read: ``AMNIS_ENV_FILE``, or ``.env`` in the data directory.

    Never the ``.env`` of the working directory. Agent hosts start MCP servers
    inside whatever project is open, and a cloned repository must not be able to
    choose where memories are sent.
    """
    explicit = os.environ.get("AMNIS_ENV_FILE", "").strip()
    if explicit:
        return Path(explicit).expanduser()
    data_dir = os.environ.get("AMNIS_DATA_DIR", "").strip()
    return (Path(data_dir) if data_dir else _DEFAULT_DATA_DIR).expanduser() / ".env"


class AmnisConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="AMNIS_",
        env_file=None,  # see load()
        env_file_encoding="utf-8",
        env_ignore_empty=True,  # AMNIS_DATA_DIR= must not mean the current directory
        extra="ignore",
        validate_assignment=False,
        hide_input_in_errors=True,  # it may be a token
    )

    # ─── Paths ────────────────────────────────────────────────────────
    data_dir: Path = _DEFAULT_DATA_DIR
    notes_dir: Path | None = None
    extra_notes_dirs: list[Path] = Field(
        default_factory=list,
        description='More directories to index as notes, e.g. AMNIS_EXTRA_NOTES_DIRS=["~/vault"].',
    )
    wiki_dir: Path | None = None
    memory_db: Path | None = None
    wiki_facts_dir: Path | None = None

    # ─── Embedding ────────────────────────────────────────────────────
    embedding_backend: Literal["auto", "onnx", "sentence-transformers", "http", "none"] = "auto"
    embedding_model: str = "snowflake-arctic-embed-s"
    embedding_url: str | None = Field(
        default=None, description="OpenAI-compatible base URL, e.g. http://127.0.0.1:8080/v1"
    )
    embedding_api_key: SecretStr | None = None
    embedding_threads: int = Field(default=0, ge=0, description="0 lets the runtime decide.")

    # ─── Retrieval ────────────────────────────────────────────────────
    chunk_size: int = Field(default=256, ge=16, description="Target chunk size in (estimated) tokens.")
    chunk_overlap: int = Field(default=32, ge=0)
    semantic_weight: float = Field(
        default=0.7, ge=0.0, le=1.0, description="Share of the hybrid score given to embeddings."
    )
    rerank: bool = Field(default=False, description="Re-order the top hits with a cross-encoder (slower).")
    rerank_candidates: int = Field(default=20, ge=2, le=100)
    index_extensions: list[str] = Field(
        default_factory=lambda: [".md", ".markdown", ".txt", ".rst", ".org"],
        description="File types picked up when indexing a directory.",
    )
    max_file_bytes: int = Field(default=5_000_000, ge=1)

    # ─── Memory ───────────────────────────────────────────────────────
    mirror_memories: bool = Field(default=True, description="Write one markdown file per memory.")
    importance_keywords: list[str] = Field(
        default_factory=list,
        description="Domain keywords that add +1 importance to an extracted fact. "
        'Set AMNIS_IMPORTANCE_KEYWORDS=["linux","rust"].',
    )
    consolidation_batch_size: int = Field(default=100, ge=1)
    consolidation_min_line_length: int = Field(default=12, ge=1)

    # ─── Optional local LLM ───────────────────────────────────────────
    llm_url: str | None = Field(
        default=None,
        description="OpenAI-compatible base URL. Unset (the default) means no LLM is ever called.",
    )
    llm_model: str = "default"
    llm_api_key: SecretStr | None = None
    llm_timeout: float = Field(default=600.0, gt=0)

    # ─── Episodic memory ──────────────────────────────────────────────
    episodic_retention_days: int = Field(default=180, ge=1)
    episodic_max_per_session: int = Field(default=1000, ge=1)

    # ─── Pruning ──────────────────────────────────────────────────────
    prune_low_importance: int = 3
    prune_unaccessed_days: int = Field(default=60, ge=1)
    confidence_decay_rate: float = Field(default=0.98, gt=0.0, le=1.0)

    # ─── Wiki ─────────────────────────────────────────────────────────
    wiki_max_pages: int = Field(default=100, ge=1)
    wiki_min_tag_memories: int = Field(
        default=3, ge=1, description="A tag needs this many memories to earn its own page."
    )

    # ─── Server ───────────────────────────────────────────────────────
    host: str = "127.0.0.1"
    port: int = Field(default=8799, ge=0, le=65535)
    api_token: SecretStr | None = Field(
        default=None, description="If set, every web API call must send a matching X-Amnis-Token."
    )
    allowed_hosts: list[str] = Field(
        default_factory=list,
        description="Extra Host header values to accept, for use behind a proxy or tunnel.",
    )
    allow_index_outside_notes: bool = Field(
        default=False,
        description="Allow the web API to index files outside the notes and wiki directories.",
    )
    tools: Literal["full", "core"] = Field(
        default="full", description="Which MCP tools to advertise. 'core' saves agent context."
    )

    @field_validator("api_token", "embedding_api_key", "llm_api_key", mode="after")
    @classmethod
    def _blank_secret_is_unset(cls, value: SecretStr | None) -> SecretStr | None:
        text = value.get_secret_value().strip() if value else ""
        return SecretStr(text) if text else None

    @field_validator("api_token", mode="after")
    @classmethod
    def _token_fits_a_header(cls, value: SecretStr | None) -> SecretStr | None:
        if value and not (value.get_secret_value().isascii() and value.get_secret_value().isprintable()):
            raise ValueError("a token travels in an HTTP header, so it may only hold ASCII characters")
        return value

    @field_validator("index_extensions", mode="after")
    @classmethod
    def _dotted_extensions(cls, value: list[str]) -> list[str]:
        return [("." + e.lstrip(".")).lower() for e in value if e.strip(". ")]

    @model_validator(mode="after")
    def _derive_paths(self) -> AmnisConfig:
        self.data_dir = self.data_dir.expanduser()
        self.notes_dir = (self.notes_dir or self.data_dir / "notes").expanduser()
        self.wiki_dir = (self.wiki_dir or self.data_dir / "wiki").expanduser()
        self.memory_db = (self.memory_db or self.data_dir / "memory.db").expanduser()
        self.wiki_facts_dir = (self.wiki_facts_dir or self.wiki_dir / "facts").expanduser()
        self.extra_notes_dirs = [p.expanduser() for p in self.extra_notes_dirs]
        return self

    @model_validator(mode="after")
    def _check_chunking(self) -> AmnisConfig:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be smaller than chunk_size ({self.chunk_size})."
            )
        return self

    @property
    def notes_dirs(self) -> list[Path]:
        return list(dict.fromkeys([self.notes_dir, *self.extra_notes_dirs]))

    @property
    def legacy_keyword_db(self) -> Path:
        """0.2 kept its FTS index here; only the migration reads it."""
        return self.data_dir / "keyword.db"


def _names_in(path: Path) -> set[str]:
    try:
        return {name.upper() for name in dotenv_values(path, encoding="utf-8")}
    except (OSError, ValueError):
        return set()


def unknown_env_vars() -> list[str]:
    """``AMNIS_*`` names in the environment or settings file that no setting consumes.

    A silently ignored variable is a classic source of "I set it and nothing
    happened", so ``amnis status`` and the servers surface these.
    """
    known = {f"AMNIS_{name.upper()}" for name in AmnisConfig.model_fields} | {"AMNIS_ENV_FILE"}
    given = set(os.environ) | _names_in(env_file())
    return sorted(k for k in given if k.startswith("AMNIS_") and k not in known)


def unread_env_file() -> Path | None:
    """A ``.env`` in the working directory with Amnis settings, which 0.2 would have read."""
    path = Path.cwd() / ".env"
    if path.is_file() and path.resolve() != env_file().resolve():
        if any(name.startswith("AMNIS_") for name in _names_in(path)):
            return path
    return None


def load() -> AmnisConfig:
    path = env_file()
    try:
        return AmnisConfig(_env_file=path)
    except SettingsError as exc:
        found = re.search(r'field "(\w+)"', str(exc))
        name = f"AMNIS_{found.group(1).upper()}" if found else "A setting"
        raise ValueError(f"""{name} must be a JSON list, such as {name}='["first", "second"]'""") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path} is not a UTF-8 text file: {exc}") from exc
    except OSError as exc:
        raise ValueError(f"Could not read the settings in {path}: {exc}") from exc


config = load()


def reload() -> AmnisConfig:
    """Re-read the environment into the *existing* object.

    Modules hold a reference to ``config``; replacing the object would leave
    them on the old settings.
    """
    fresh = load()
    for name in AmnisConfig.model_fields:
        setattr(config, name, getattr(fresh, name))
    return config
