import pytest

from agentic_rag.config import PROJECT_ROOT, Settings
from agentic_rag.evaluation import (
    EVAL_DIR,
    choose_threshold,
    hit_at_k,
    load_queries,
    percentile,
    reciprocal_rank,
    routing_metrics,
    split_dev_test,
    sweep_thresholds,
)
from agentic_rag.ingestion import load_documents


def test_rank_metrics():
    ranked = ["a", "b", "c"]
    assert hit_at_k(ranked, "b", 1) == 0.0
    assert hit_at_k(ranked, "b", 2) == 1.0
    assert reciprocal_rank(ranked, "c") == pytest.approx(1 / 3)
    assert reciprocal_rank(ranked, "z") == 0.0
    assert reciprocal_rank(ranked, "c", k=2) == 0.0


def test_percentile_and_split():
    assert percentile([5, 1, 3], 50) == 3
    assert percentile([], 95) == 0.0
    assert split_dev_test([0, 1, 2, 3, 4]) == ([0, 2, 4], [1, 3])


def test_routing_metrics():
    m = routing_metrics(in_conf=[0.9, 0.8, 0.4], out_conf=[0.3, 0.7], threshold=0.5)
    assert m["kb_recall"] == pytest.approx(2 / 3)
    assert m["web_recall"] == pytest.approx(1 / 2)
    assert m["accuracy"] == pytest.approx(3 / 5)


def test_threshold_choice_takes_middle_of_best_plateau():
    sweep = sweep_thresholds([0.9, 0.8], [0.2, 0.3], thresholds=[0.1, 0.4, 0.5, 0.6, 0.85])
    # 0.4, 0.5 and 0.6 all separate the sets perfectly → pick the middle one
    assert choose_threshold(sweep) == 0.5


def test_eval_labels_point_at_real_knowledge_base_entries():
    kb_ids = {d.id for d in load_documents([PROJECT_ROOT / "data" / "knowledge_base"])}
    in_domain = load_queries(EVAL_DIR / "in_domain.jsonl")
    out_domain = load_queries(EVAL_DIR / "out_of_domain.jsonl")
    assert len(kb_ids) == 40
    assert {q.expected_id for q in in_domain} == kb_ids  # every entry is tested
    assert all(q.expected_id is None for q in out_domain)
    assert {q.category for q in out_domain} == {"general", "near_domain"}


def test_relative_paths_resolve_against_project_root():
    s = Settings(_env_file=None, qdrant_path="storage/x", firecrawl_api_key="  ")
    assert s.qdrant_path == (PROJECT_ROOT / "storage" / "x").resolve()
    assert s.firecrawl_api_key is None
    assert s.web_search_enabled is False
