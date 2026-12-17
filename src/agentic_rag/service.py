"""Composition root: wires settings, embedders, Qdrant, Firecrawl and the router.

The CLI and the MCP server both work through `RAGService`, so they behave the same.
Every dependency can be injected, which is how the tests run fully offline against an
in-memory Qdrant with deterministic fake embedders.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from pathlib import Path

from qdrant_client import QdrantClient

from .config import PROJECT_ROOT, SearchMode, Settings, get_settings
from .embeddings import DenseEmbedder, FastEmbedDense, FastEmbedSparse, SparseEmbedder
from .ingestion import (
    chunk_documents,
    document_from_text,
    document_from_web_page,
    load_documents,
)
from .models import (
    Document,
    IngestResult,
    KnowledgeBaseStats,
    RetrievalResult,
    SmartSearchResult,
    WebSearchResult,
)
from .retriever import Retriever
from .router import AgenticRouter
from .vector_store import QdrantStore, create_client
from .web_search import FirecrawlClient, WebClient, WebSearchError

_UNSET = object()


class WebSearchUnavailable(WebSearchError):
    """Raised when a web feature is used without FIRECRAWL_API_KEY."""


class RAGService:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        client: QdrantClient | None = None,
        dense: DenseEmbedder | None = None,
        sparse: SparseEmbedder | None = None,
        web: WebClient | object | None = _UNSET,
    ):
        self.settings = settings or get_settings()
        s = self.settings
        self.dense = dense or FastEmbedDense(s.dense_model, cache_dir=s.model_cache_dir)
        self.sparse = sparse or FastEmbedSparse(s.sparse_model, cache_dir=s.model_cache_dir)
        if web is _UNSET:
            web = (
                FirecrawlClient(
                    s.firecrawl_api_key,
                    base_url=s.firecrawl_base_url,
                    timeout=s.firecrawl_timeout,
                    max_chars=s.web_max_chars,
                )
                if s.firecrawl_api_key
                else None
            )
        self.web: WebClient | None = web  # type: ignore[assignment]
        self._client = client
        self._store: QdrantStore | None = None
        self._dimensions_checked = False
        # Embedded Qdrant is not built for concurrent writers; MCP runs sync tools in
        # worker threads, so storage access is serialised.
        self._lock = threading.RLock()

    # --- lazily built components -----------------------------------------------------

    @property
    def store(self) -> QdrantStore:
        if self._store is None:
            with self._lock:
                if self._store is None:
                    client = self._client or create_client(self.settings)
                    self._client = client
                    self._store = QdrantStore(
                        client, self.settings.qdrant_collection, self.dense.dim
                    )
        return self._store

    @property
    def retriever(self) -> Retriever:
        return Retriever(self.store, self.dense, self.sparse, mode=self.settings.search_mode)

    @property
    def router(self) -> AgenticRouter:
        # Only the local search takes the storage lock; the web call runs outside it.
        return AgenticRouter(
            lambda query, top_k: self.search(query, top_k=top_k),
            self.web,
            self.settings.relevance_threshold,
        )

    def _require_web(self) -> WebClient:
        if self.web is None:
            raise WebSearchUnavailable(
                "Web search is disabled: set FIRECRAWL_API_KEY in .env "
                "(free key at https://www.firecrawl.dev)."
            )
        return self.web

    # --- ingestion -------------------------------------------------------------------

    def ingest_documents(
        self, documents: Sequence[Document], source: str, recreate: bool = False
    ) -> IngestResult:
        s = self.settings
        chunks = chunk_documents(documents, s.chunk_size, s.chunk_overlap)
        texts = [c.text for c in chunks]
        dense_vectors = self.dense.embed_documents(texts)
        sparse_vectors = self.sparse.embed_documents(texts)
        with self._lock:
            self.store.ensure_collection(recreate=recreate)
            self.store.delete_documents(sorted({d.id for d in documents}))
            if chunks:
                self.store.upsert(chunks, dense_vectors, sparse_vectors)
            total = self.store.count()
        return IngestResult(
            source=source,
            documents=len(documents),
            chunks=len(chunks),
            collection=s.qdrant_collection,
            total_points=total,
        )

    def ingest_paths(
        self, paths: Sequence[Path] | None = None, recreate: bool = False
    ) -> IngestResult:
        paths = list(paths or [self.settings.knowledge_base_dir])
        documents = load_documents(paths, root=PROJECT_ROOT)
        if not documents:
            raise ValueError(f"No .md/.txt documents found in: {', '.join(map(str, paths))}")
        return self.ingest_documents(
            documents, source=", ".join(str(p) for p in paths), recreate=recreate
        )

    def ingest_url(self, url: str) -> IngestResult:
        title, markdown = self._require_web().scrape(url)
        document = document_from_web_page(url, markdown, title=title)
        return self.ingest_documents([document], source=url)

    def ingest_text(self, text: str, source: str, title: str | None = None) -> IngestResult:
        if not text.strip():
            raise ValueError("text must not be empty")
        return self.ingest_documents([document_from_text(text, source, title)], source=source)

    # --- querying --------------------------------------------------------------------

    def search(
        self, query: str, top_k: int | None = None, mode: SearchMode | None = None
    ) -> RetrievalResult:
        with self._lock:
            if not self._dimensions_checked and self.store.exists():
                self.store.check_dimensions()
                self._dimensions_checked = True
            return self.retriever.retrieve(query, top_k=top_k or self.settings.top_k, mode=mode)

    def web_search(
        self, query: str, limit: int = 5, include_page_content: bool = False
    ) -> WebSearchResult:
        if not query.strip():
            raise ValueError("query must be a non-empty string")
        start = time.perf_counter()
        results = self._require_web().search(query, limit=limit, scrape=include_page_content)
        return WebSearchResult(
            query=query,
            results=results,
            latency_ms=round((time.perf_counter() - start) * 1000, 2),
        )

    def smart_search(
        self, query: str, top_k: int | None = None, include_page_content: bool = False
    ) -> SmartSearchResult:
        return self.router.route(
            query, top_k=top_k or self.settings.top_k, scrape_web=include_page_content
        )

    def stats(self) -> KnowledgeBaseStats:
        s = self.settings
        with self._lock:
            points = self.store.count()
        return KnowledgeBaseStats(
            collection=s.qdrant_collection,
            points=points,
            dense_model=s.dense_model,
            sparse_model=s.sparse_model,
            search_mode=s.search_mode,
            relevance_threshold=s.relevance_threshold,
            backend=f"qdrant-server ({s.qdrant_url})" if s.qdrant_url else "qdrant-embedded",
            web_search_enabled=self.web is not None,
        )

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
        if isinstance(self.web, FirecrawlClient):
            self.web.close()
