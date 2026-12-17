"""MCP server exposing the agentic RAG system to any MCP client.

Tools
  smart_search              KB first, web fallback when KB confidence is low (recommended)
  search_knowledge_base     hybrid (dense + BM25) search over the Qdrant knowledge base
  web_search                Firecrawl web search
  add_url_to_knowledge_base scrape a page with Firecrawl and index it
  add_text_to_knowledge_base index a note or snippet
Resource
  kb://stats                collection size, models, threshold, backend
Prompt
  answer_with_sources       instructs the model to use smart_search and cite sources

Run with stdio (default, for Claude Desktop / Claude Code / Cursor) or Streamable HTTP:
    agentic-rag-server
    agentic-rag-server --transport streamable-http --port 8000
"""

from __future__ import annotations

import argparse
import functools
from collections.abc import Callable
from typing import Annotated, ParamSpec, TypeVar

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from pydantic import Field

from . import __version__
from .models import (
    IngestResult,
    RetrievalResult,
    SmartSearchResult,
    WebSearchResult,
)
from .service import RAGService
from .web_search import WebSearchError

P = ParamSpec("P")
R = TypeVar("R")

INSTRUCTIONS = """\
This server answers questions from a curated knowledge base (machine-learning best
practices by default) and falls back to live web search when the knowledge base does not
cover the question.

Prefer `smart_search`: it searches the knowledge base, checks how relevant the best match
is, and only searches the web when needed. Its `decision` field says which source was used
and why. A route of `none` means neither source covers the question: tell the user that
instead of guessing. Use `search_knowledge_base` or `web_search` only when you need one
source explicitly. Cite the `source` of every result you use. Use `add_url_to_knowledge_base` when
the user asks you to remember or learn from a web page.
"""

Query = Annotated[str, Field(min_length=1, max_length=500, description="The user's question.")]
TopK = Annotated[int, Field(ge=1, le=10, description="Number of chunks to return.")]


def _tool_errors(fn: Callable[P, R]) -> Callable[P, R]:
    """Expose expected failures to the client as readable tool errors.

    The SDK replaces the text of any other exception with a generic message, which would
    hide actionable problems such as a missing API key or an empty knowledge base.
    """

    @functools.wraps(fn)
    def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        try:
            return fn(*args, **kwargs)
        except (ValueError, WebSearchError) as exc:
            raise ToolError(str(exc)) from exc

    return wrapper


def build_server(service: RAGService | None = None) -> MCPServer:
    svc = service or RAGService()
    mcp = MCPServer(
        name="agentic-rag",
        title="Agentic RAG (Qdrant + Firecrawl)",
        version=__version__,
        instructions=INSTRUCTIONS,
    )

    @mcp.tool(
        title="Smart search (knowledge base → web fallback)",
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=True),
    )
    @_tool_errors
    def smart_search(
        query: Query,
        top_k: TopK = 3,
        include_page_content: Annotated[
            bool, Field(description="When falling back to the web, also fetch page markdown.")
        ] = False,
    ) -> SmartSearchResult:
        """Answer-context retrieval with automatic routing.

        Searches the knowledge base first. When the best match is relevant enough (cosine
        similarity at or above the configured threshold), returns knowledge-base chunks.
        Otherwise searches the web with Firecrawl. If web search is unavailable, returns
        route `none` with no results rather than unrelated chunks. The `decision` field
        explains the route taken. Use this tool by default.
        """
        return svc.smart_search(query, top_k=top_k, include_page_content=include_page_content)

    @mcp.tool(
        title="Search knowledge base",
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False),
    )
    @_tool_errors
    def search_knowledge_base(query: Query, top_k: TopK = 3) -> RetrievalResult:
        """Search only the local knowledge base (hybrid dense + BM25 search in Qdrant).

        Returns the top chunks with their source, ranking score and cosine similarity, plus
        a `confidence` value (similarity of the closest chunk) to judge coverage.
        """
        return svc.search(query, top_k=top_k)

    @mcp.tool(
        title="Web search (Firecrawl)",
        annotations=ToolAnnotations(read_only_hint=True, open_world_hint=True),
    )
    @_tool_errors
    def web_search(
        query: Query,
        limit: Annotated[int, Field(ge=1, le=10, description="Number of results.")] = 5,
        include_page_content: Annotated[
            bool, Field(description="Also fetch each page as markdown (slower, more credits).")
        ] = False,
    ) -> WebSearchResult:
        """Search the live web with Firecrawl. Use for recent events or topics outside the
        knowledge base."""
        return svc.web_search(query, limit=limit, include_page_content=include_page_content)

    @mcp.tool(
        title="Add web page to knowledge base",
        annotations=ToolAnnotations(
            read_only_hint=False, destructive_hint=False, idempotent_hint=True, open_world_hint=True
        ),
    )
    @_tool_errors
    def add_url_to_knowledge_base(
        url: Annotated[str, Field(description="An http(s) URL to scrape and index.")],
    ) -> IngestResult:
        """Scrape a web page with Firecrawl, chunk it, embed it and add it to the knowledge
        base. Re-adding the same URL replaces its previous chunks."""
        return svc.ingest_url(url)

    @mcp.tool(
        title="Add text to knowledge base",
        annotations=ToolAnnotations(
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=True,
            open_world_hint=False,
        ),
    )
    @_tool_errors
    def add_text_to_knowledge_base(
        text: Annotated[str, Field(min_length=1, description="The text to index.")],
        source: Annotated[str, Field(description="Where the text came from, for citations.")],
        title: Annotated[str | None, Field(description="Optional title.")] = None,
    ) -> IngestResult:
        """Add a note, snippet or document text to the knowledge base."""
        return svc.ingest_text(text, source=source, title=title)

    @mcp.resource(
        "kb://stats",
        name="knowledge_base_stats",
        title="Knowledge base statistics",
        mime_type="application/json",
    )
    def kb_stats() -> str:
        """Collection size, embedding models, search mode, routing threshold and backend."""
        return svc.stats().model_dump_json(indent=2)

    @mcp.prompt(title="Answer with sources")
    def answer_with_sources(question: str) -> str:
        """Answer a question from retrieved context and cite every source used."""
        return (
            "Answer the question below. First call the `smart_search` tool with the question. "
            "Base your answer only on the returned context; if the context does not answer "
            "the question, say so. Say whether the context came from the knowledge base or "
            "the web, and cite each source you use.\n\n"
            f"Question: {question}"
        )

    return mcp


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the agentic RAG MCP server.")
    parser.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    server = build_server()
    if args.transport == "stdio":
        server.run("stdio")
    else:
        server.run("streamable-http", host=args.host, port=args.port)


if __name__ == "__main__":
    main()
