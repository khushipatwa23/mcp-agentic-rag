"""Data models shared by ingestion, retrieval, the router and the MCP tools.

The MCP server returns these models directly, so each tool gets a typed JSON output
schema that clients can validate.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class Document(BaseModel):
    """A logical unit of source text, e.g. one FAQ entry or one scraped web page."""

    id: str
    text: str
    source: str
    title: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Chunk(BaseModel):
    """A piece of a document small enough to embed. One document yields one or more chunks."""

    id: str
    doc_id: str
    text: str
    source: str
    title: str | None = None
    chunk_index: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchHit(BaseModel):
    """One retrieved chunk."""

    text: str
    score: float = Field(description="Ranking score of the search mode used (RRF in hybrid).")
    similarity: float | None = Field(
        default=None, description="Dense cosine similarity to the query, when known."
    )
    doc_id: str
    source: str
    title: str | None = None


class RetrievalResult(BaseModel):
    query: str
    mode: str
    hits: list[SearchHit]
    confidence: float = Field(
        description="Cosine similarity of the closest chunk in the knowledge base (0-1)."
    )
    latency_ms: float


class WebResult(BaseModel):
    title: str
    url: str
    description: str = ""
    content: str | None = Field(default=None, description="Page markdown, when scraped.")


class WebSearchResult(BaseModel):
    query: str
    results: list[WebResult]
    latency_ms: float


class RouteDecision(BaseModel):
    route: Literal["knowledge_base", "web", "none"] = Field(
        description=(
            "Where the context came from. 'none' means neither source can answer: the "
            "knowledge base does not cover the question and web search is unavailable."
        )
    )
    confidence: float
    threshold: float
    reason: str


class SmartSearchResult(BaseModel):
    """Output of the agentic router: where the answer context came from, and why."""

    query: str
    decision: RouteDecision
    knowledge_base_hits: list[SearchHit] = Field(default_factory=list)
    web_results: list[WebResult] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    latency_ms: float


class IngestResult(BaseModel):
    source: str
    documents: int
    chunks: int
    collection: str
    total_points: int


class KnowledgeBaseStats(BaseModel):
    collection: str
    points: int
    dense_model: str
    sparse_model: str
    search_mode: str
    relevance_threshold: float
    backend: str
    web_search_enabled: bool
