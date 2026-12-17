"""Qdrant storage and search.

Each point carries two named vectors:
  * `dense`: a sentence embedding (cosine similarity), good at paraphrases;
  * `bm25`: a sparse lexical vector with Qdrant's IDF modifier, good at exact terms.

Hybrid search runs both as prefetches and merges them server-side with Reciprocal Rank
Fusion (RRF) through Qdrant's Query API. The same code runs against an embedded,
on-disk Qdrant (no Docker needed) or a Qdrant server.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence

from qdrant_client import QdrantClient, models

from .config import Settings
from .models import Chunk, SearchHit

DENSE_VECTOR = "dense"
SPARSE_VECTOR = "bm25"


def point_id(chunk_id: str) -> str:
    """Deterministic point id, so re-ingesting the same chunk overwrites it."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def create_client(settings: Settings) -> QdrantClient:
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    settings.qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(settings.qdrant_path))


class QdrantStore:
    def __init__(self, client: QdrantClient, collection: str, dense_dim: int):
        self.client = client
        self.collection = collection
        self.dense_dim = dense_dim

    # --- collection lifecycle --------------------------------------------------------

    def exists(self) -> bool:
        return self.client.collection_exists(self.collection)

    def ensure_collection(self, recreate: bool = False) -> None:
        if recreate and self.exists():
            self.client.delete_collection(self.collection)
        if not self.exists():
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={
                    DENSE_VECTOR: models.VectorParams(
                        size=self.dense_dim, distance=models.Distance.COSINE
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR: models.SparseVectorParams(modifier=models.Modifier.IDF)
                },
            )
            return
        self.check_dimensions()

    def check_dimensions(self) -> None:
        """Fail clearly if the collection was built with a different embedding model."""
        vectors = self.client.get_collection(self.collection).config.params.vectors
        existing = vectors.get(DENSE_VECTOR) if isinstance(vectors, dict) else None
        if existing is None or existing.size != self.dense_dim:
            found = existing.size if existing else "unknown"
            raise ValueError(
                f"Collection '{self.collection}' stores {found}-d dense vectors but the "
                f"embedding model produces {self.dense_dim}-d vectors. "
                "Re-run `agentic-rag ingest --recreate`."
            )

    def count(self) -> int:
        if not self.exists():
            return 0
        return self.client.count(self.collection, exact=True).count

    # --- writes ----------------------------------------------------------------------

    def delete_documents(self, doc_ids: Sequence[str]) -> None:
        if not doc_ids or not self.exists():
            return
        self.client.delete(
            collection_name=self.collection,
            points_selector=models.FilterSelector(
                filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="doc_id", match=models.MatchAny(any=list(doc_ids))
                        )
                    ]
                )
            ),
        )

    def upsert(
        self,
        chunks: Sequence[Chunk],
        dense_vectors: Sequence[Sequence[float]],
        sparse_vectors: Sequence[models.SparseVector],
        batch_size: int = 128,
    ) -> int:
        if not (len(chunks) == len(dense_vectors) == len(sparse_vectors)):
            raise ValueError("chunks, dense_vectors and sparse_vectors must have equal length")
        points = [
            models.PointStruct(
                id=point_id(chunk.id),
                vector={DENSE_VECTOR: list(dense), SPARSE_VECTOR: sparse},
                payload={
                    "text": chunk.text,
                    "doc_id": chunk.doc_id,
                    "chunk_id": chunk.id,
                    "chunk_index": chunk.chunk_index,
                    "source": chunk.source,
                    "title": chunk.title,
                    "metadata": chunk.metadata,
                },
            )
            for chunk, dense, sparse in zip(chunks, dense_vectors, sparse_vectors, strict=True)
        ]
        for start in range(0, len(points), batch_size):
            self.client.upsert(self.collection, points=points[start : start + batch_size])
        return len(points)

    # --- search ----------------------------------------------------------------------

    @staticmethod
    def _to_hits(points: Sequence[models.ScoredPoint], dense: bool = False) -> list[SearchHit]:
        hits = []
        for p in points:
            payload = p.payload or {}
            hits.append(
                SearchHit(
                    text=payload.get("text", ""),
                    score=round(float(p.score), 4),
                    similarity=round(float(p.score), 4) if dense else None,
                    doc_id=payload.get("doc_id", ""),
                    source=payload.get("source", ""),
                    title=payload.get("title"),
                )
            )
        return hits

    def search_dense(self, vector: Sequence[float], limit: int) -> list[SearchHit]:
        response = self.client.query_points(
            self.collection, query=list(vector), using=DENSE_VECTOR, limit=limit, with_payload=True
        )
        return self._to_hits(response.points, dense=True)

    def search_sparse(self, vector: models.SparseVector, limit: int) -> list[SearchHit]:
        response = self.client.query_points(
            self.collection, query=vector, using=SPARSE_VECTOR, limit=limit, with_payload=True
        )
        return self._to_hits(response.points)

    def search_hybrid(
        self,
        dense: Sequence[float],
        sparse: models.SparseVector,
        limit: int,
        prefetch_limit: int = 20,
    ) -> list[SearchHit]:
        response = self.client.query_points(
            self.collection,
            prefetch=[
                models.Prefetch(query=list(dense), using=DENSE_VECTOR, limit=prefetch_limit),
                models.Prefetch(query=sparse, using=SPARSE_VECTOR, limit=prefetch_limit),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return self._to_hits(response.points)
