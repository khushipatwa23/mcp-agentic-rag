from agentic_rag.models import RetrievalResult, SearchHit
from agentic_rag.router import AgenticRouter
from agentic_rag.web_search import WebSearchError
from tests.conftest import FakeWeb

HIT = SearchHit(text="kb text", score=1.0, similarity=0.9, doc_id="faq-01", source="faq.md")


def retrieve_with(confidence: float):
    def retrieve(query: str, top_k: int) -> RetrievalResult:
        return RetrievalResult(
            query=query, mode="hybrid", hits=[HIT], confidence=confidence, latency_ms=1.0
        )

    return retrieve


def test_confident_query_is_answered_from_knowledge_base():
    web = FakeWeb()
    result = AgenticRouter(retrieve_with(0.8), web, threshold=0.6).route("q")
    assert result.decision.route == "knowledge_base"
    assert result.knowledge_base_hits == [HIT]
    assert web.calls == []


def test_threshold_is_inclusive():
    result = AgenticRouter(retrieve_with(0.6), FakeWeb(), threshold=0.6).route("q")
    assert result.decision.route == "knowledge_base"


def test_low_confidence_falls_back_to_web():
    web = FakeWeb()
    result = AgenticRouter(retrieve_with(0.3), web, threshold=0.6, web_limit=3).route(
        "latest news", scrape_web=True
    )
    assert result.decision.route == "web"
    assert result.web_results and result.knowledge_base_hits == []
    assert web.calls == [("latest news", 3, True)]
    assert "below" in result.decision.reason


def test_low_confidence_without_web_abstains():
    """Unrelated chunks must not be passed off as an answer."""
    result = AgenticRouter(retrieve_with(0.3), None, threshold=0.6).route("q")
    assert result.decision.route == "none"
    assert result.knowledge_base_hits == [] and result.web_results == []
    assert "FIRECRAWL_API_KEY" in result.warnings[0]


def test_web_failure_abstains_and_reports_the_error():
    web = FakeWeb(error=WebSearchError("rate limited"))
    result = AgenticRouter(retrieve_with(0.3), web, threshold=0.6).route("q")
    assert result.decision.route == "none"
    assert result.knowledge_base_hits == []
    assert "rate limited" in result.warnings[0]


def test_confident_answer_still_works_without_web():
    result = AgenticRouter(retrieve_with(0.8), None, threshold=0.6).route("q")
    assert result.decision.route == "knowledge_base"
    assert result.knowledge_base_hits == [HIT]
    assert result.warnings == []


def test_service_smart_search_uses_settings_threshold(settings):
    from tests.conftest import make_service

    web = FakeWeb()
    svc = make_service(settings, web=web)
    svc.ingest_paths()
    assert svc.smart_search("How do I avoid overfitting?").decision.route == "knowledge_base"
    off_topic = svc.smart_search("Who won the football world cup in Qatar?")
    assert off_topic.decision.route == "web"
    assert web.calls[0][0] == "Who won the football world cup in Qatar?"
