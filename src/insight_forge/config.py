"""insight_forge.config - centralized, typed configuration.

Purpose
-------
Every other module reads its settings (model names, paths, temperatures, etc.)
from a single ``Settings`` object exposed by :func:`get_settings`. This means
you change behaviour in **one place** instead of grepping for hard-coded
strings.

Why pydantic-settings?
----------------------
``pydantic-settings`` (the spiritual successor to ``BaseSettings`` from v1)
gives you:

- Type-checked configuration (an int field is guaranteed to be an int).
- Automatic loading from environment variables and ``.env`` files.
- A single source of truth that doubles as documentation.

Alternatives considered:

- Plain ``os.getenv``: no validation, no defaults, no docs.
- A ``config.yaml`` file: adds a parser dependency and makes per-environment
  overrides annoying.
- ``dynaconf`` / ``hydra``: powerful but heavier than this project warrants.

Further reading
---------------
- pydantic-settings: https://docs.pydantic.dev/latest/concepts/pydantic_settings/
- Twelve-Factor "Config": https://12factor.net/config
- python-dotenv: https://github.com/theskumar/python-dotenv
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


REPO_ROOT = Path(__file__).resolve().parents[2]
"""Absolute path to the repository root.

We compute it from ``__file__`` so the package works whether it's run from the
repo root, a notebook, or installed as a wheel. ``parents[2]`` walks
``config.py`` -> ``insight_forge/`` -> ``src/`` -> repo root.
"""


class Settings(BaseSettings):
    """Strongly-typed settings, populated from env vars and ``.env``.

    Every field has a default that lets the package import even without a
    ``.env`` file (useful for ``pytest`` collection). The defaults are
    deliberately *non-secret*; the OpenAI key has no real default and must
    be supplied before any LLM call.
    """

    # --- Provider credentials ---------------------------------------------
    openai_api_key: str = Field(
        default="",
        description="OpenAI API key. Required before any LLM/embedding call.",
        alias="OPENAI_API_KEY",
    )

    # --- Model selection --------------------------------------------------
    chat_model: str = Field(
        default="gpt-4o-mini",
        description="Chat completion model. See https://platform.openai.com/docs/models",
        alias="INSIGHT_FORGE_CHAT_MODEL",
    )
    embedding_model: str = Field(
        default="text-embedding-3-small",
        description="Embedding model used for the PDF vector store.",
        alias="INSIGHT_FORGE_EMBEDDING_MODEL",
    )
    temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for the chat model.",
        alias="INSIGHT_FORGE_TEMPERATURE",
    )

    # --- Paths ------------------------------------------------------------
    data_dir: Path = Field(
        default=REPO_ROOT / "data",
        description="Root data directory.",
        alias="INSIGHT_FORGE_DATA_DIR",
    )
    chroma_dir: Path = Field(
        default=REPO_ROOT / "data" / "processed" / "chroma_db",
        description="Persistence directory for the Chroma collection.",
        alias="INSIGHT_FORGE_CHROMA_DIR",
    )

    # --- pydantic-settings configuration ----------------------------------
    model_config = SettingsConfigDict(
        env_file=str(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        populate_by_name=True,
    )

    # --- Convenience accessors -------------------------------------------
    @property
    def raw_dir(self) -> Path:
        """Where the unprocessed `sales_data.csv` and `PDF Folder/` live."""
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        """Derived artifacts (chunked docs, indexes)."""
        return self.data_dir / "processed"

    @property
    def sales_csv_path(self) -> Path:
        return self.raw_dir / "sales_data.csv"

    @property
    def pdf_dir(self) -> Path:
        # Note: keep the original "PDF Folder" name (with space) so the file
        # paths match what the course shipped in `Datasets_New/`.
        return self.raw_dir / "PDF Folder"

    def resolve_paths(self) -> "Settings":
        """Make every path absolute. Returns ``self`` to chain in callers."""
        self.data_dir = self.data_dir.resolve()
        self.chroma_dir = self.chroma_dir.resolve()
        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a process-wide singleton ``Settings`` instance.

    Cached so the ``.env`` file is only parsed once per process. Tests that
    need to override values should call ``get_settings.cache_clear()`` first
    or construct a fresh ``Settings(...)`` directly.
    """
    return Settings().resolve_paths()


def resolved_openai_api_key() -> str | None:
    """Non-empty OpenAI API key as a plain string for sync LangChain clients.

    ``get_settings()`` is cached, so keys set later on ``os.environ`` (e.g. in
    a notebook) are invisible on ``Settings.openai_api_key``. Reading
    ``OPENAI_API_KEY`` here keeps that workflow working.

    Passing ``api_key=None`` into ``ChatOpenAI`` / ``OpenAIEmbeddings`` can
    select an async key provider in recent ``langchain-openai``, which breaks
    classic sync chains such as ``QAEvalChain`` (``apply`` / ``invoke`` only).
    """
    s = get_settings()
    from_settings = (s.openai_api_key or "").strip()
    if from_settings:
        return from_settings
    from_env = (os.environ.get("OPENAI_API_KEY") or "").strip()
    return from_env or None
