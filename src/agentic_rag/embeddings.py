"""Dense and sparse text embedders.

Both are thin wrappers around FastEmbed (ONNX runtime, no PyTorch), loaded lazily and
exactly once per process. The original prototype rebuilt its embedding model on every
tool call. Loading once removes that from the per-query cost (see results/RESULTS.md).
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, runtime_checkable

from qdrant_client import models

# Some models are trained with task prefixes and lose accuracy without them.
# (query prefix, document prefix)
_TASK_PREFIXES: dict[str, tuple[str, str]] = {
    "nomic-ai/nomic-embed-text-v1": ("search_query: ", "search_document: "),
    "nomic-ai/nomic-embed-text-v1.5": ("search_query: ", "search_document: "),
}


@runtime_checkable
class DenseEmbedder(Protocol):
    model_name: str

    @property
    def dim(self) -> int: ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


@runtime_checkable
class SparseEmbedder(Protocol):
    model_name: str

    def embed_documents(self, texts: Sequence[str]) -> list[models.SparseVector]: ...

    def embed_query(self, text: str) -> models.SparseVector: ...


class FastEmbedDense:
    """Dense sentence embeddings, e.g. `BAAI/bge-base-en-v1.5` (768-d)."""

    def __init__(self, model_name: str, cache_dir: Path | None = None, batch_size: int = 64):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self.batch_size = batch_size
        self.query_prefix, self.document_prefix = _TASK_PREFIXES.get(model_name, ("", ""))
        self._model = None
        self._lock = threading.Lock()

    @property
    def model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import TextEmbedding

                    self._model = TextEmbedding(
                        self.model_name,
                        cache_dir=str(self.cache_dir) if self.cache_dir else None,
                    )
        return self._model

    @property
    def dim(self) -> int:
        from fastembed import TextEmbedding

        return TextEmbedding.get_embedding_size(self.model_name)

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        texts = [self.document_prefix + t for t in texts]
        return [v.tolist() for v in self.model.passage_embed(texts, batch_size=self.batch_size)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self.model.query_embed(self.query_prefix + text))).tolist()


class FastEmbedSparse:
    """Sparse lexical embeddings. `Qdrant/bm25` gives BM25 scoring with Qdrant's IDF modifier."""

    def __init__(self, model_name: str = "Qdrant/bm25", cache_dir: Path | None = None):
        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model = None
        self._lock = threading.Lock()

    @property
    def model(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    from fastembed import SparseTextEmbedding

                    self._model = SparseTextEmbedding(
                        self.model_name,
                        cache_dir=str(self.cache_dir) if self.cache_dir else None,
                    )
        return self._model

    @staticmethod
    def _to_qdrant(embedding) -> models.SparseVector:
        return models.SparseVector(
            indices=embedding.indices.tolist(), values=embedding.values.tolist()
        )

    def embed_documents(self, texts: Sequence[str]) -> list[models.SparseVector]:
        if not texts:
            return []
        return [self._to_qdrant(e) for e in self.model.passage_embed(list(texts))]

    def embed_query(self, text: str) -> models.SparseVector:
        return self._to_qdrant(next(iter(self.model.query_embed(text))))
