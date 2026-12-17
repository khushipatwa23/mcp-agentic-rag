import json

import httpx
import pytest

from agentic_rag import web_search
from agentic_rag.web_search import FirecrawlClient, WebSearchError


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(web_search.time, "sleep", lambda _: None)


def client_with(handler, **kwargs) -> FirecrawlClient:
    return FirecrawlClient("fc-test", transport=httpx.MockTransport(handler), **kwargs)


def test_search_parses_v2_response_and_sends_auth():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers["authorization"]
        seen["path"] = request.url.path
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "success": True,
                "data": {
                    "web": [
                        {"url": "https://a.com", "title": "A", "description": "first"},
                        {"url": "https://b.com", "title": "B", "description": "second"},
                    ]
                },
            },
        )

    results = client_with(handler).search("qatar world cup", limit=2)
    assert [r.url for r in results] == ["https://a.com", "https://b.com"]
    assert results[0].content is None
    assert seen["auth"] == "Bearer fc-test"
    assert seen["path"] == "/v2/search"
    assert seen["body"] == {"query": "qatar world cup", "limit": 2, "sources": ["web"]}


def test_search_with_scrape_requests_and_truncates_markdown():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["scrapeOptions"]["formats"] == ["markdown"]
        return httpx.Response(
            200, json={"success": True, "data": {"web": [{"url": "u", "markdown": "x" * 50}]}}
        )

    result = client_with(handler, max_chars=10).search("q", scrape=True)[0]
    assert result.content.startswith("x" * 10) and result.content.endswith("[truncated]")


def test_search_accepts_v1_list_shape():
    def handler(request):
        return httpx.Response(200, json={"success": True, "data": [{"url": "u", "title": "t"}]})

    assert client_with(handler).search("q")[0].title == "t"


def test_unauthorized_is_explained():
    with pytest.raises(WebSearchError, match="FIRECRAWL_API_KEY"):
        client_with(lambda r: httpx.Response(401, json={"error": "bad key"})).search("q")


def test_rate_limit_is_retried():
    responses = iter(
        [
            httpx.Response(429, headers={"retry-after": "1"}),
            httpx.Response(200, json={"success": True, "data": {"web": []}}),
        ]
    )
    assert client_with(lambda r: next(responses)).search("q") == []


def test_persistent_server_error_raises_after_retries():
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(503, json={"error": "down"})

    with pytest.raises(WebSearchError, match="503"):
        client_with(handler, max_retries=2).search("q")
    assert len(calls) == 3


def test_network_error_raises_web_search_error():
    def handler(request):
        raise httpx.ConnectError("no route")

    with pytest.raises(WebSearchError, match="Could not reach"):
        client_with(handler, max_retries=0).search("q")


def test_unsuccessful_body_raises():
    with pytest.raises(WebSearchError, match="quota"):
        client_with(
            lambda r: httpx.Response(200, json={"success": False, "error": "quota"})
        ).search("q")


def test_scrape_returns_title_and_markdown():
    def handler(request):
        assert request.url.path == "/v2/scrape"
        return httpx.Response(
            200,
            json={"success": True, "data": {"markdown": "# Hi", "metadata": {"title": ["T1"]}}},
        )

    assert client_with(handler).scrape("https://example.com") == ("T1", "# Hi")


def test_scrape_rejects_non_http_urls():
    with pytest.raises(ValueError):
        client_with(lambda r: httpx.Response(200)).scrape("file:///etc/passwd")


def test_scrape_with_no_content_raises():
    def handler(request):
        return httpx.Response(200, json={"success": True, "data": {"markdown": ""}})

    with pytest.raises(WebSearchError, match="no content"):
        client_with(handler).scrape("https://example.com")


def test_api_key_is_required():
    with pytest.raises(ValueError):
        FirecrawlClient("")
