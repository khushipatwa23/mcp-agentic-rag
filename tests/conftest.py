"""Shared fixtures. Tests run offline: deterministic hashing embedders replace the ONNX
models, Qdrant runs in memory, and the web client is a fake."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from pathlib import Path

import pytest
from qdrant_client import QdrantClient, models

from agentic_rag.config import Settings
from agentic_rag.models import WebResult
from agentic_rag.service import RAGService

_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def _bucket(token: str, size: int) -> int:
    return int(hashlib.md5(token.encode()).hexdigest(), 16) % size


class HashingDense:
    """Bag-of-words hashed into a fixed-size, L2-normalised vector."""

    model_name = "test/hashing-dense"

    def __init__(self, dim: int = 256):
        self._dim = dim

    @property
    def dim(self) -> int:
        return self._dim

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self._dim
        for token in _tokens(text):
            vector[_bucket(token, self._dim)] += 1.0
        norm = math.sqrt(sum(x * x for x in vector)) or 1.0
        return [x / norm for x in vector]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class HashingSparse:
    model_name = "test/hashing-sparse"

    def _embed(self, text: str) -> models.SparseVector:
        counts: dict[int, float] = {}
        for token in _tokens(text):
            index = _bucket(token, 2**20)
            counts[index] = counts.get(index, 0.0) + 1.0
        return models.SparseVector(indices=list(counts), values=list(counts.values()))

    def embed_documents(self, texts: Sequence[str]) -> list[models.SparseVector]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> models.SparseVector:
        return self._embed(text)


class FakeWeb:
    def __init__(
        self,
        results: list[WebResult] | None = None,
        error: Exception | None = None,
        pages: dict[str, tuple[str, str]] | None = None,
    ):
        self.results = results or [
            WebResult(title="Example result", url="https://example.com", description="snippet")
        ]
        self.error = error
        self.pages = pages or {}
        self.calls: list[tuple[str, int, bool]] = []

    def search(self, query: str, limit: int = 5, scrape: bool = False) -> list[WebResult]:
        self.calls.append((query, limit, scrape))
        if self.error:
            raise self.error
        return self.results[:limit]

    def scrape(self, url: str) -> tuple[str, str]:
        return self.pages[url]


KB_MARKDOWN = """\
# Test knowledge base

## How do I avoid overfitting?

Use cross-validation, regularization and dropout to avoid overfitting.

## How do I handle missing values?

Impute missing values with the mean or median, or add a missing-value indicator.

## What is a confusion matrix?

A table of predicted versus actual classes with true positives and false negatives.

## What is retrieval-augmented generation?

Retrieval-augmented generation grounds a language model in retrieved documents.
"""


@pytest.fixture
def kb_dir(tmp_path: Path) -> Path:
    directory = tmp_path / "kb"
    directory.mkdir()
    (directory / "faq.md").write_text(KB_MARKDOWN)
    return directory


@pytest.fixture
def settings(tmp_path: Path, kb_dir: Path) -> Settings:
    return Settings(
        _env_file=None,
        qdrant_url=None,
        qdrant_path=tmp_path / "qdrant",
        qdrant_collection="test",
        knowledge_base_dir=kb_dir,
        relevance_threshold=0.5,
        firecrawl_api_key=None,
        search_mode="hybrid",
    )


def make_service(settings: Settings, web=None) -> RAGService:
    return RAGService(
        settings,
        client=QdrantClient(":memory:"),
        dense=HashingDense(),
        sparse=HashingSparse(),
        web=web,
    )


@pytest.fixture
def service(settings: Settings):
    svc = make_service(settings)
    svc.ingest_paths()
    yield svc
    svc.close()


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"
