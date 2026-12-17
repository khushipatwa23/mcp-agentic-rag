"""End-to-end tests through the MCP protocol, with an in-process client."""

import json

import pytest
from mcp import Client

from agentic_rag.server import build_server
from tests.conftest import FakeWeb, make_service

pytestmark = pytest.mark.anyio

EXPECTED_TOOLS = {
    "smart_search",
    "search_knowledge_base",
    "web_search",
    "add_url_to_knowledge_base",
    "add_text_to_knowledge_base",
}


async def test_tools_are_listed_with_typed_output(service):
    async with Client(build_server(service)) as client:
        tools = {t.name: t for t in (await client.list_tools()).tools}
    assert set(tools) == EXPECTED_TOOLS
    assert tools["smart_search"].output_schema is not None
    assert tools["search_knowledge_base"].annotations.read_only_hint is True
    assert tools["add_url_to_knowledge_base"].annotations.read_only_hint is False


async def test_search_knowledge_base_returns_structured_hits(service):
    async with Client(build_server(service)) as client:
        result = await client.call_tool(
            "search_knowledge_base", {"query": "How do I avoid overfitting?", "top_k": 2}
        )
    assert not result.is_error
    data = result.structured_content
    assert data["hits"][0]["doc_id"] == "faq-01"
    assert data["confidence"] > 0.5


async def test_smart_search_routes_off_topic_question_to_web(settings):
    web = FakeWeb()
    svc = make_service(settings, web=web)
    svc.ingest_paths()
    async with Client(build_server(svc)) as client:
        on_topic = await client.call_tool("smart_search", {"query": "How do I avoid overfitting?"})
        off_topic = await client.call_tool(
            "smart_search", {"query": "Who won the football world cup in Qatar?"}
        )
    assert on_topic.structured_content["decision"]["route"] == "knowledge_base"
    assert off_topic.structured_content["decision"]["route"] == "web"
    assert off_topic.structured_content["web_results"][0]["url"] == "https://example.com"


async def test_smart_search_abstains_when_no_source_covers_the_question(service):
    async with Client(build_server(service)) as client:
        result = await client.call_tool(
            "smart_search", {"query": "Who won the football world cup in Qatar?"}
        )
    data = result.structured_content
    assert not result.is_error
    assert data["decision"]["route"] == "none"
    assert data["knowledge_base_hits"] == [] and data["web_results"] == []
    assert "FIRECRAWL_API_KEY" in data["warnings"][0]


async def test_web_search_without_key_explains_how_to_enable_it(service):
    async with Client(build_server(service)) as client:
        result = await client.call_tool("web_search", {"query": "latest news"})
    assert result.is_error
    assert "FIRECRAWL_API_KEY" in result.content[0].text


async def test_invalid_arguments_are_rejected(service):
    async with Client(build_server(service)) as client:
        result = await client.call_tool("search_knowledge_base", {"query": "x", "top_k": 0})
    assert result.is_error


async def test_add_text_then_find_it(service):
    async with Client(build_server(service)) as client:
        added = await client.call_tool(
            "add_text_to_knowledge_base",
            {"text": "Label smoothing softens one-hot targets.", "source": "team-notes"},
        )
        found = await client.call_tool(
            "search_knowledge_base", {"query": "What does label smoothing do?", "top_k": 1}
        )
    assert added.structured_content["total_points"] == 5
    assert found.structured_content["hits"][0]["source"] == "team-notes"


async def test_add_url_uses_scraper(settings):
    web = FakeWeb(
        pages={"https://docs.example.com/x": ("Docs", "# Docs\n\nWarmup schedules help.")}
    )
    svc = make_service(settings, web=web)
    async with Client(build_server(svc)) as client:
        result = await client.call_tool(
            "add_url_to_knowledge_base", {"url": "https://docs.example.com/x"}
        )
    assert not result.is_error
    assert result.structured_content["chunks"] == 1


async def test_stats_resource_and_prompt(service):
    async with Client(build_server(service)) as client:
        resource = await client.read_resource("kb://stats")
        prompt = await client.get_prompt("answer_with_sources", {"question": "What is RAG?"})
    stats = json.loads(resource.contents[0].text)
    assert stats["points"] == 4
    assert stats["web_search_enabled"] is False
    assert "What is RAG?" in prompt.messages[0].content.text
    assert "smart_search" in prompt.messages[0].content.text
