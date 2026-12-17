"""Drive the MCP server the way an MCP host (Claude Desktop, Cursor, ...) does.

Starts `python -m agentic_rag.server` as a subprocess, talks to it over stdio with the
official MCP Python client, exercises every tool, resource and prompt, and writes a
Markdown transcript to results/demo_transcript.md.

    python scripts/demo_client.py

Run `agentic-rag ingest` first. Without FIRECRAWL_API_KEY the web steps show how the
server degrades instead of failing.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

from mcp import Client, StdioServerParameters

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "demo_transcript.md"


def _shorten(value: Any, limit: int = 220) -> Any:
    """Trim long strings so the transcript stays readable."""
    if isinstance(value, str):
        flat = " ".join(value.split())
        return flat if len(flat) <= limit else flat[:limit] + " …"
    if isinstance(value, list):
        return [_shorten(v, limit) for v in value]
    if isinstance(value, dict):
        return {k: _shorten(v, limit) for k, v in value.items()}
    return value


class Transcript:
    def __init__(self) -> None:
        self.lines: list[str] = [
            "# Demo transcript",
            "",
            "Produced by [`scripts/demo_client.py`](../scripts/demo_client.py): the MCP server "
            "runs as a subprocess and every call below goes over stdio through the official "
            "MCP Python client. Long text fields are shortened.",
            "",
        ]

    def section(self, title: str, note: str = "") -> None:
        self.lines += [f"## {title}", ""] + ([note, ""] if note else [])
        print(f"\n== {title}")

    def call(self, label: str, arguments: dict[str, Any] | None, payload: Any) -> None:
        if arguments is not None:
            self.lines += [f"**{label}** `{json.dumps(arguments)}`", ""]
        body = json.dumps(_shorten(payload), indent=2, ensure_ascii=False)
        self.lines += ["```json", body, "```", ""]
        print(body[:1500])

    def save(self) -> None:
        OUTPUT.parent.mkdir(exist_ok=True)
        OUTPUT.write_text("\n".join(self.lines), encoding="utf-8")
        print(f"\nwrote {OUTPUT}")


async def call_tool(client: Client, t: Transcript, name: str, arguments: dict[str, Any]) -> None:
    result = await client.call_tool(name, arguments)
    if result.is_error:
        t.call(f"{name} → error", arguments, {"is_error": True, "message": result.content[0].text})
    else:
        t.call(name, arguments, result.structured_content)


async def main() -> None:
    server = StdioServerParameters(
        command=sys.executable, args=["-m", "agentic_rag.server"], cwd=str(ROOT)
    )
    t = Transcript()
    async with Client(server, read_timeout_seconds=120) as client:
        info = client.server_info
        tools = (await client.list_tools()).tools
        t.section("1. Discovery", "What a host sees after connecting.")
        t.call(
            "server",
            None,
            {
                "name": info.name if info else None,
                "version": info.version if info else None,
                "tools": {tool.name: tool.title for tool in tools},
            },
        )

        stats = await client.read_resource("kb://stats")
        t.section("2. Resource `kb://stats`")
        t.call("kb://stats", None, json.loads(stats.contents[0].text))

        t.section(
            "3. Knowledge-base search",
            "A paraphrased question: it shares almost no words with the stored question "
            "'How do I avoid overfitting?'.",
        )
        await call_tool(
            client,
            t,
            "search_knowledge_base",
            {"query": "How can I stop my model from memorizing the training data?", "top_k": 2},
        )

        t.section(
            "4. Smart search: question covered by the knowledge base",
            "High confidence, so the router answers locally and does not spend a web search.",
        )
        await call_tool(
            client, t, "smart_search", {"query": "What does an AUC of 0.5 mean?", "top_k": 1}
        )

        t.section(
            "5. Smart search: question outside the knowledge base",
            "Low confidence, so the router falls back to Firecrawl web search. Without "
            "FIRECRAWL_API_KEY it abstains (route `none`) and explains why, instead of "
            "returning unrelated knowledge-base entries.",
        )
        await call_tool(
            client, t, "smart_search", {"query": "Who won the 2022 FIFA World Cup?", "top_k": 1}
        )

        t.section("6. Direct web search")
        await call_tool(client, t, "web_search", {"query": "latest PyTorch release", "limit": 3})

        t.section("7. Prompt `answer_with_sources`")
        prompt = await client.get_prompt("answer_with_sources", {"question": "What is RAG?"})
        t.call(
            "answer_with_sources",
            {"question": "What is RAG?"},
            {"messages": [m.content.text for m in prompt.messages]},
        )
    t.save()


if __name__ == "__main__":
    asyncio.run(main())
