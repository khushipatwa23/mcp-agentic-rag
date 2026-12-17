"""Firecrawl client for web search and page scraping (Firecrawl API v2).

Talks to the REST API directly with httpx: two endpoints don't justify an SDK
dependency, and the client stays easy to test with `httpx.MockTransport`.
"""

from __future__ import annotations

import time
from typing import Any, Protocol
from urllib.parse import urlparse

import httpx

from .models import WebResult

_RETRY_STATUS = {429, 500, 502, 503, 504}


class WebSearchError(RuntimeError):
    """Firecrawl could not complete a request."""


class WebClient(Protocol):
    def search(self, query: str, limit: int = 5, scrape: bool = False) -> list[WebResult]: ...

    def scrape(self, url: str) -> tuple[str, str]: ...


class FirecrawlClient:
    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.firecrawl.dev/v2",
        timeout: float = 60.0,
        max_retries: int = 2,
        max_chars: int = 3000,
        transport: httpx.BaseTransport | None = None,
    ):
        if not api_key:
            raise ValueError("A Firecrawl API key is required")
        self.max_retries = max_retries
        self.max_chars = max_chars
        self._http = httpx.Client(
            base_url=base_url.rstrip("/"),
            timeout=timeout,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    # --- HTTP ------------------------------------------------------------------------

    @staticmethod
    def _error_message(response: httpx.Response) -> str:
        try:
            body = response.json()
        except ValueError:
            return response.text[:200]
        return str(body.get("error") or body.get("message") or body)[:200]

    def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        for attempt in range(self.max_retries + 1):
            last_try = attempt == self.max_retries
            try:
                response = self._http.post(path, json=payload)
            except httpx.TransportError as exc:
                if last_try:
                    raise WebSearchError(f"Could not reach Firecrawl: {exc}") from exc
                time.sleep(min(2**attempt, 8))
                continue

            if response.status_code in _RETRY_STATUS and not last_try:
                retry_after = response.headers.get("retry-after", "")
                time.sleep(float(retry_after) if retry_after.isdigit() else min(2**attempt, 8))
                continue
            if response.status_code == 401:
                raise WebSearchError(
                    "Firecrawl rejected the API key (401). Check FIRECRAWL_API_KEY."
                )
            if response.status_code >= 400:
                raise WebSearchError(
                    f"Firecrawl {path} returned {response.status_code}: "
                    f"{self._error_message(response)}"
                )
            body = response.json()
            if body.get("success") is False:
                raise WebSearchError(
                    f"Firecrawl {path} failed: {body.get('error', 'unknown error')}"
                )
            return body
        raise WebSearchError("unreachable")  # pragma: no cover

    def _truncate(self, text: str | None) -> str | None:
        if not text:
            return None
        text = text.strip()
        return text if len(text) <= self.max_chars else text[: self.max_chars] + "\n…[truncated]"

    # --- API -------------------------------------------------------------------------

    def search(self, query: str, limit: int = 5, scrape: bool = False) -> list[WebResult]:
        """Search the web. With `scrape=True`, each result also carries the page markdown."""
        payload: dict[str, Any] = {"query": query, "limit": limit, "sources": ["web"]}
        if scrape:
            payload["scrapeOptions"] = {"formats": ["markdown"], "onlyMainContent": True}
        body = self._post("/search", payload)

        data = body.get("data") or {}
        items = data.get("web", []) if isinstance(data, dict) else data  # v2 vs v1 shape
        results = []
        for item in items[:limit]:
            metadata = item.get("metadata") or {}
            results.append(
                WebResult(
                    title=item.get("title") or metadata.get("title") or item.get("url", ""),
                    url=item.get("url") or metadata.get("sourceURL", ""),
                    description=item.get("description") or "",
                    content=self._truncate(item.get("markdown")),
                )
            )
        return results

    def scrape(self, url: str) -> tuple[str, str]:
        """Fetch one page as markdown. Returns `(title, markdown)`."""
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise ValueError(f"Only http(s) URLs can be scraped, got: {url!r}")
        body = self._post("/scrape", {"url": url, "formats": ["markdown"], "onlyMainContent": True})
        data = body.get("data") or {}
        markdown = (data.get("markdown") or "").strip()
        if not markdown:
            raise WebSearchError(f"Firecrawl returned no content for {url}")
        title = (data.get("metadata") or {}).get("title") or url
        if isinstance(title, list):
            title = title[0] if title else url
        return str(title), markdown
