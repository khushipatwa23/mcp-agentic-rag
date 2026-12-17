"""Query-time retrieval over the knowledge base.

RRF scores depend only on rank, so they say nothing about whether the knowledge base
actually covers the question. Every query therefore also runs a dense search, and the
best cosine similarity becomes the `confidence` that the router uses to decide whether
to fall back to the web.
"""

from __future__ import annotations

import time

from .config import SearchMode
from .embeddings import DenseEmbedder, SparseEmbedder
from .models import RetrievalResult, SearchHit
from .vector_store import QdrantStore


class Retriever:
    def __init__(
        self,
        store: QdrantStore,
        dense: DenseEmbedder,
        sparse: SparseEmbedder,
        mode: SearchMode = "hybrid",
        prefetch_limit: int = 20,
    ):
        self.store = store
        self.dense = dense
        self.sparse = sparse
        self.mode = mode
        self.prefetch_limit = prefetch_limit

    def retrieve(
        self, query: str, top_k: int = 3, mode: SearchMode | None = None
    ) -> RetrievalResult:
        query = query.strip()
        if not query:
            raise ValueError("query must be a non-empty string")
        mode = mode or self.mode
        start = time.perf_counter()

        if not self.store.exists():
            return RetrievalResult(query=query, mode=mode, hits=[], confidence=0.0, latency_ms=0.0)

        dense_vector = self.dense.embed_query(query)
        dense_hits = self.store.search_dense(dense_vector, limit=max(top_k, self.prefetch_limit))
        confidence = max(0.0, dense_hits[0].similarity or 0.0) if dense_hits else 0.0

        hits: list[SearchHit]
        if mode == "dense":
            hits = dense_hits[:top_k]
        else:
            sparse_vector = self.sparse.embed_query(query)
            if mode == "sparse":
                hits = self.store.search_sparse(sparse_vector, limit=top_k)
            else:
                hits = self.store.search_hybrid(
                    dense_vector, sparse_vector, limit=top_k, prefetch_limit=self.prefetch_limit
                )
            similarity = {(h.doc_id, h.text): h.similarity for h in dense_hits}
            hits = [
                h.model_copy(update={"similarity": similarity.get((h.doc_id, h.text))})
                for h in hits
            ]

        latency_ms = (time.perf_counter() - start) * 1000
        return RetrievalResult(
            query=query,
            mode=mode,
            hits=hits,
            confidence=round(confidence, 4),
            latency_ms=round(latency_ms, 2),
        )
