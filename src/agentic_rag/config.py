"""Runtime configuration, read from environment variables and an optional `.env` file.

MCP clients (Claude Desktop, Cursor, ...) launch the server from an arbitrary working
directory, so every relative path here is resolved against the project root rather than
the current directory.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(os.environ.get("AGENTIC_RAG_HOME", Path(__file__).resolve().parents[2]))

SearchMode = Literal["dense", "sparse", "hybrid"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Vector database -------------------------------------------------------------
    qdrant_url: str | None = Field(
        default=None,
        description="URL of a Qdrant server. When unset, an embedded on-disk Qdrant is used.",
    )
    qdrant_api_key: str | None = None
    qdrant_path: Path = Field(
        default=Path("storage/qdrant"),
        description="Storage folder for embedded Qdrant (ignored when QDRANT_URL is set).",
    )
    qdrant_collection: str = "knowledge_base"

    # --- Embeddings ------------------------------------------------------------------
    dense_model: str = "BAAI/bge-base-en-v1.5"
    sparse_model: str = "Qdrant/bm25"
    model_cache_dir: Path = Path(".cache/fastembed")

    # --- Retrieval -------------------------------------------------------------------
    search_mode: SearchMode = "hybrid"
    top_k: int = Field(default=3, ge=1, le=20)
    relevance_threshold: float = Field(
        default=0.60,
        ge=0.0,
        le=1.0,
        description=(
            "Minimum cosine similarity of the best knowledge-base match for smart_search to "
            "answer from the knowledge base instead of the web. Tuned by `agentic-rag eval`."
        ),
    )

    # --- Ingestion -------------------------------------------------------------------
    knowledge_base_dir: Path = Path("data/knowledge_base")
    chunk_size: int = Field(default=1000, ge=100, description="Max characters per chunk.")
    chunk_overlap: int = Field(default=150, ge=0)

    # --- Web search (Firecrawl) ------------------------------------------------------
    firecrawl_api_key: str | None = None
    firecrawl_base_url: str = "https://api.firecrawl.dev/v2"
    firecrawl_timeout: float = 60.0
    web_max_chars: int = Field(
        default=3000, description="Truncate scraped page markdown to this many characters."
    )

    @field_validator("qdrant_path", "model_cache_dir", "knowledge_base_dir")
    @classmethod
    def _resolve_path(cls, value: Path) -> Path:
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

    @field_validator("qdrant_url", "qdrant_api_key", "firecrawl_api_key")
    @classmethod
    def _blank_to_none(cls, value: str | None) -> str | None:
        return value.strip() or None if value else None

    @property
    def web_search_enabled(self) -> bool:
        return self.firecrawl_api_key is not None


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
