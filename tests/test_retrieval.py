import pytest
from qdrant_client import QdrantClient

from agentic_rag.vector_store import QdrantStore
from tests.conftest import make_service


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid"])
def test_each_mode_finds_the_matching_entry(service, mode):
    result = service.search("How do I handle missing values?", top_k=2, mode=mode)
    assert result.mode == mode
    assert result.hits[0].doc_id == "faq-02"
    assert result.hits[0].source.endswith("faq.md")


def test_confidence_is_best_dense_similarity(service):
    in_kb = service.search("How do I avoid overfitting?", top_k=3)
    off_topic = service.search("Who won the football world cup?", top_k=3)
    assert in_kb.confidence > 0.6
    assert off_topic.confidence < in_kb.confidence


def test_hybrid_hits_carry_dense_similarity(service):
    result = service.search("confusion matrix table", top_k=2, mode="hybrid")
    assert result.hits[0].similarity is not None


def test_reingest_is_idempotent(service):
    before = service.stats().points
    result = service.ingest_paths()
    assert result.total_points == before == 4


def test_ingest_text_adds_a_document(service):
    service.ingest_text("Gradient clipping caps the gradient norm.", source="notes")
    result = service.search("What does gradient clipping do?", top_k=1)
    assert result.hits[0].source == "notes"
    assert service.stats().points == 5


def test_search_before_ingest_returns_nothing(settings):
    svc = make_service(settings)
    result = svc.search("anything")
    assert result.hits == [] and result.confidence == 0.0


def test_empty_query_is_rejected(service):
    with pytest.raises(ValueError):
        service.search("   ")


def test_dimension_mismatch_is_reported():
    client = QdrantClient(":memory:")
    QdrantStore(client, "c", dense_dim=8).ensure_collection()
    with pytest.raises(ValueError, match="--recreate"):
        QdrantStore(client, "c", dense_dim=16).ensure_collection()


def test_recreate_drops_existing_points(service):
    service.store.ensure_collection(recreate=True)
    assert service.store.count() == 0


def test_search_reports_model_change_clearly(settings):
    from tests.conftest import HashingDense

    client = QdrantClient(":memory:")
    first = make_service(settings)
    first._client = client
    first.ingest_paths()
    changed = make_service(settings)
    changed._client = client
    changed.dense = HashingDense(dim=128)
    with pytest.raises(ValueError, match="--recreate"):
        changed.search("overfitting")
