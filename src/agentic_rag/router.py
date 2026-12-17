"""Confidence-gated routing between the knowledge base and the web.

In the original prototype the LLM picked a tool from the tool descriptions alone, so
an off-topic question could be answered from an irrelevant FAQ entry. `smart_search`
looks at the evidence first: when the closest knowledge-base chunk is similar enough to
the question it answers locally, otherwise it searches the web. If the web is not
available either, it abstains (route `none`) instead of passing unrelated chunks to the
model as if they were an answer. Every result explains its decision.
"""

from __future__ import annotations

import time
from collections.abc import Callable

from .models import RetrievalResult, RouteDecision, SmartSearchResult
from .web_search import WebClient, WebSearchError

RetrieveFn = Callable[[str, int], RetrievalResult]


class AgenticRouter:
    def __init__(
        self,
        retrieve: RetrieveFn,
        web: WebClient | None,
        threshold: float,
        web_limit: int = 5,
    ):
        self.retrieve = retrieve
        self.web = web
        self.threshold = threshold
        self.web_limit = web_limit

    def route(self, query: str, top_k: int = 3, scrape_web: bool = False) -> SmartSearchResult:
        start = time.perf_counter()
        kb = self.retrieve(query, top_k)
        confidence = kb.confidence

        def done(decision: RouteDecision, **fields) -> SmartSearchResult:
            elapsed = round((time.perf_counter() - start) * 1000, 2)
            return SmartSearchResult(
                query=kb.query, decision=decision, latency_ms=elapsed, **fields
            )

        if confidence >= self.threshold:
            return done(
                RouteDecision(
                    route="knowledge_base",
                    confidence=confidence,
                    threshold=self.threshold,
                    reason=(
                        f"Closest knowledge-base chunk has similarity {confidence:.2f}, at or "
                        f"above the {self.threshold:.2f} threshold."
                    ),
                ),
                knowledge_base_hits=kb.hits,
            )

        reason = (
            f"Closest knowledge-base chunk has similarity {confidence:.2f}, below the "
            f"{self.threshold:.2f} threshold: the knowledge base likely does not cover this."
        )
        # Below the threshold the closest chunks are most likely unrelated. Returning them
        # as context would invite the model to build an answer on the wrong material, so
        # when the web cannot be searched either, the router abstains.
        abstain = RouteDecision(
            route="none", confidence=confidence, threshold=self.threshold, reason=reason
        )
        if self.web is None:
            return done(
                abstain,
                warnings=[
                    "No source can answer this question: the knowledge base does not cover "
                    "it and web search is off. Set FIRECRAWL_API_KEY in .env to search the web."
                ],
            )
        try:
            web_results = self.web.search(kb.query, limit=self.web_limit, scrape=scrape_web)
        except WebSearchError as exc:
            return done(
                abstain,
                warnings=[
                    "No source can answer this question: the knowledge base does not cover "
                    f"it and web search failed ({exc})."
                ],
            )
        return done(
            RouteDecision(
                route="web", confidence=confidence, threshold=self.threshold, reason=reason
            ),
            web_results=web_results,
        )
