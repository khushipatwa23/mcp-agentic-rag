"""Command-line interface: `agentic-rag <command>`.

agentic-rag ingest [PATH ...] [--recreate]   index files (default: data/knowledge_base)
agentic-rag add-url URL                      scrape a page with Firecrawl and index it
agentic-rag search "question" [--mode ...]   search the knowledge base only
agentic-rag ask "question"                   smart search: KB first, web fallback
agentic-rag web "question"                   Firecrawl web search only
agentic-rag stats                            collection statistics
agentic-rag serve [--transport ...]          run the MCP server
agentic-rag eval [--models ...]              run the evaluation, write results/
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

from pydantic import BaseModel

from .config import get_settings
from .models import SearchHit, WebResult
from .web_search import WebSearchError


def _print_json(model: BaseModel) -> None:
    print(model.model_dump_json(indent=2))


def _snippet(text: str, width: int = 96, max_lines: int = 3) -> str:
    flat = " ".join(text.split())
    return textwrap.indent(
        "\n".join(textwrap.wrap(flat, width=width, max_lines=max_lines, placeholder=" …")), "    "
    )


def _print_hits(hits: list[SearchHit]) -> None:
    if not hits:
        print("  (no results; run `agentic-rag ingest` first?)")
    for rank, hit in enumerate(hits, 1):
        sim = f"{hit.similarity:.3f}" if hit.similarity is not None else "  -  "
        print(f"  [{rank}] {hit.doc_id:<14} score={hit.score:<7.4f} cos_sim={sim}  {hit.source}")
        print(_snippet(hit.text))


def _print_web(results: list[WebResult]) -> None:
    for rank, r in enumerate(results, 1):
        print(f"  [{rank}] {r.title}\n      {r.url}")
        if r.description:
            print(_snippet(r.description, max_lines=2))


def _service():
    from .service import RAGService

    return RAGService(get_settings())


def cmd_ingest(args: argparse.Namespace) -> None:
    service = _service()
    paths = [Path(p) for p in args.paths] or None
    result = service.ingest_paths(paths, recreate=args.recreate)
    print(
        f"Indexed {result.documents} documents as {result.chunks} chunks into "
        f"'{result.collection}' ({result.total_points} points total)."
    )


def cmd_add_url(args: argparse.Namespace) -> None:
    result = _service().ingest_url(args.url)
    print(f"Indexed {args.url}: {result.chunks} chunks ({result.total_points} points total).")


def cmd_search(args: argparse.Namespace) -> None:
    result = _service().search(args.query, top_k=args.top_k, mode=args.mode)
    if args.json:
        return _print_json(result)
    print(
        f"mode={result.mode}  confidence={result.confidence:.3f}  "
        f"latency={result.latency_ms:.1f} ms"
    )
    _print_hits(result.hits)


def cmd_ask(args: argparse.Namespace) -> None:
    result = _service().smart_search(args.query, top_k=args.top_k)
    if args.json:
        return _print_json(result)
    d = result.decision
    print(f"route={d.route}  confidence={d.confidence:.3f}  threshold={d.threshold:.2f}")
    print(f"reason: {d.reason}")
    if d.route == "none":
        print("No answer found.")
        for warning in result.warnings:
            print(warning)
        return
    for warning in result.warnings:
        print(f"warning: {warning}")
    if d.route == "web":
        _print_web(result.web_results)
    else:
        _print_hits(result.knowledge_base_hits)


def cmd_web(args: argparse.Namespace) -> None:
    result = _service().web_search(args.query, limit=args.limit)
    if args.json:
        return _print_json(result)
    _print_web(result.results)


def cmd_stats(args: argparse.Namespace) -> None:
    _print_json(_service().stats())


def cmd_serve(args: argparse.Namespace) -> None:
    from .server import build_server

    server = build_server()
    if args.transport == "stdio":
        server.run("stdio")
    else:
        server.run("streamable-http", host=args.host, port=args.port)


def cmd_eval(args: argparse.Namespace) -> None:
    from .evaluation import run_evaluation

    run_evaluation(get_settings(), models=args.models, output_dir=Path(args.output))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agentic-rag", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("ingest", help="Index .md/.txt files into the knowledge base.")
    p.add_argument("paths", nargs="*", help="Files or folders (default: data/knowledge_base).")
    p.add_argument("--recreate", action="store_true", help="Drop and rebuild the collection.")
    p.set_defaults(func=cmd_ingest)

    p = sub.add_parser("add-url", help="Scrape a web page with Firecrawl and index it.")
    p.add_argument("url")
    p.set_defaults(func=cmd_add_url)

    for name, func, helptext in (
        ("search", cmd_search, "Search the knowledge base only."),
        ("ask", cmd_ask, "Smart search: knowledge base first, web fallback."),
    ):
        p = sub.add_parser(name, help=helptext)
        p.add_argument("query")
        p.add_argument("--top-k", type=int, default=None)
        p.add_argument("--json", action="store_true", help="Print the raw JSON result.")
        if name == "search":
            p.add_argument("--mode", choices=["dense", "sparse", "hybrid"], default=None)
        p.set_defaults(func=func)

    p = sub.add_parser("web", help="Firecrawl web search only.")
    p.add_argument("query")
    p.add_argument("--limit", type=int, default=5)
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_web)

    p = sub.add_parser("stats", help="Show knowledge base statistics.")
    p.set_defaults(func=cmd_stats)

    p = sub.add_parser("serve", help="Run the MCP server.")
    p.add_argument("--transport", choices=["stdio", "streamable-http"], default="stdio")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(func=cmd_serve)

    p = sub.add_parser("eval", help="Evaluate retrieval and routing; writes results/.")
    p.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Dense embedding models to compare (FastEmbed names).",
    )
    p.add_argument("--output", default="results")
    p.set_defaults(func=cmd_eval)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        args.func(args)
    except (ValueError, FileNotFoundError, WebSearchError) as exc:
        sys.exit(f"error: {exc}")
    except RuntimeError as exc:
        if "already accessed by another instance" in str(exc):
            sys.exit(
                "error: the embedded Qdrant storage is locked by another process (probably the "
                "MCP server). Stop it first, or run Qdrant with Docker and set QDRANT_URL so "
                "several processes can share it."
            )
        raise


if __name__ == "__main__":
    main()
