"""Offline evaluation: retrieval quality, routing accuracy and latency.

Retrieval: each in-domain question is labelled with the knowledge-base entry that
answers it. We report Hit@k (is that entry in the top k?) and MRR@10 for every
embedding model and search mode (dense, BM25 sparse, hybrid RRF).

Routing: `smart_search` answers from the knowledge base when the best cosine similarity
is at or above a threshold, and from the web otherwise. Questions are split into
interleaved dev/test halves; the threshold is chosen on dev (best balanced accuracy)
and reported on the held-out test half.

Latency: warm per-query latency, and the cost of loading the embedding model on every
call (what the original prototype did) compared with loading it once.

Everything runs against an in-memory Qdrant, so the evaluation never touches the
persistent knowledge base.
"""

from __future__ import annotations

import json
import platform
import statistics
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient

from .config import PROJECT_ROOT, Settings
from .embeddings import FastEmbedDense
from .service import RAGService

DEFAULT_MODELS = [
    "BAAI/bge-base-en-v1.5",  # project default
    "BAAI/bge-small-en-v1.5",
    "sentence-transformers/all-MiniLM-L6-v2",
    "nomic-ai/nomic-embed-text-v1.5",  # the model used by the original prototype
]
EVAL_DIR = PROJECT_ROOT / "data" / "eval"
THRESHOLDS = [round(0.30 + 0.01 * i, 2) for i in range(66)]  # 0.30 .. 0.95


@dataclass(frozen=True)
class EvalQuery:
    query: str
    expected_id: str | None = None
    category: str = "in_domain"


def load_queries(path: Path) -> list[EvalQuery]:
    queries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            queries.append(
                EvalQuery(row["query"], row.get("expected_id"), row.get("category", "in_domain"))
            )
    return queries


# --------------------------------------------------------------------------------------
# Metrics (pure functions)
# --------------------------------------------------------------------------------------


def hit_at_k(ranked: Sequence[str], expected: str, k: int) -> float:
    return 1.0 if expected in ranked[:k] else 0.0


def reciprocal_rank(ranked: Sequence[str], expected: str, k: int = 10) -> float:
    for rank, doc_id in enumerate(ranked[:k], start=1):
        if doc_id == expected:
            return 1.0 / rank
    return 0.0


def percentile(values: Sequence[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(q / 100 * (len(ordered) - 1))))
    return ordered[index]


def split_dev_test(items: Sequence[Any]) -> tuple[list[Any], list[Any]]:
    """Interleaved split: even positions → dev, odd positions → test."""
    return list(items[0::2]), list(items[1::2])


def routing_metrics(
    in_conf: Sequence[float], out_conf: Sequence[float], threshold: float
) -> dict[str, float]:
    kb_recall = sum(c >= threshold for c in in_conf) / len(in_conf) if in_conf else 0.0
    web_recall = sum(c < threshold for c in out_conf) / len(out_conf) if out_conf else 0.0
    correct = sum(c >= threshold for c in in_conf) + sum(c < threshold for c in out_conf)
    total = len(in_conf) + len(out_conf)
    return {
        "threshold": threshold,
        "kb_recall": kb_recall,
        "web_recall": web_recall,
        "balanced_accuracy": (kb_recall + web_recall) / 2,
        "accuracy": correct / total if total else 0.0,
    }


def sweep_thresholds(
    in_conf: Sequence[float], out_conf: Sequence[float], thresholds: Sequence[float] = THRESHOLDS
) -> list[dict[str, float]]:
    return [routing_metrics(in_conf, out_conf, t) for t in thresholds]


def choose_threshold(sweep: Sequence[dict[str, float]]) -> float:
    """Best balanced accuracy; among ties, the middle threshold (largest margin)."""
    best = max(row["balanced_accuracy"] for row in sweep)
    tied = [row["threshold"] for row in sweep if row["balanced_accuracy"] >= best - 1e-9]
    return tied[len(tied) // 2]


def _dedupe(ids: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    return [i for i in ids if not (i in seen or seen.add(i))]


# --------------------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------------------


def evaluate_model(
    model: str,
    settings: Settings,
    in_domain: Sequence[EvalQuery],
    out_domain: Sequence[EvalQuery],
    modes: Sequence[str],
) -> dict[str, Any]:
    s = settings.model_copy(update={"dense_model": model, "qdrant_collection": "eval"})
    service = RAGService(s, client=QdrantClient(":memory:"), web=None)

    start = time.perf_counter()
    _ = service.dense.model, service.sparse.model
    load_s = time.perf_counter() - start

    start = time.perf_counter()
    ingest = service.ingest_paths([s.knowledge_base_dir])
    ingest_s = time.perf_counter() - start
    service.search("warm-up query", top_k=1)

    retrieval = []
    for mode in modes:
        hits1, hits3, hits5, rrs, latencies, misses = [], [], [], [], [], []
        for q in in_domain:
            result = service.search(q.query, top_k=10, mode=mode)  # type: ignore[arg-type]
            ranked = _dedupe([h.doc_id for h in result.hits])
            hits1.append(hit_at_k(ranked, q.expected_id, 1))
            hits3.append(hit_at_k(ranked, q.expected_id, 3))
            hits5.append(hit_at_k(ranked, q.expected_id, 5))
            rrs.append(reciprocal_rank(ranked, q.expected_id, 10))
            latencies.append(result.latency_ms)
            if ranked[:1] != [q.expected_id]:
                misses.append({"query": q.query, "expected": q.expected_id, "got": ranked[:3]})
        retrieval.append(
            {
                "model": model,
                "mode": mode,
                "hit@1": statistics.mean(hits1),
                "hit@3": statistics.mean(hits3),
                "hit@5": statistics.mean(hits5),
                "mrr@10": statistics.mean(rrs),
                "latency_p50_ms": percentile(latencies, 50),
                "latency_p95_ms": percentile(latencies, 95),
                "misses_at_1": misses,
            }
        )

    in_conf = [service.search(q.query, top_k=1, mode="dense").confidence for q in in_domain]
    out_conf = [service.search(q.query, top_k=1, mode="dense").confidence for q in out_domain]

    in_dev, in_test = split_dev_test(in_conf)
    out_pairs_dev, out_pairs_test = split_dev_test(
        list(zip(out_conf, [q.category for q in out_domain], strict=True))
    )
    out_dev = [c for c, _ in out_pairs_dev]
    out_test = [c for c, _ in out_pairs_test]
    dev_sweep = sweep_thresholds(in_dev, out_dev)
    threshold = choose_threshold(dev_sweep)
    test = routing_metrics(in_test, out_test, threshold)
    for category in ("general", "near_domain"):
        subset = [c for c, cat in out_pairs_test if cat == category]
        test[f"web_recall_{category}"] = sum(c < threshold for c in subset) / len(subset)

    service.close()
    return {
        "model": model,
        "dim": service.dense.dim,
        "model_load_s": round(load_s, 2),
        "ingest_s": round(ingest_s, 2),
        "chunks": ingest.chunks,
        "retrieval": retrieval,
        "routing": {
            "threshold": threshold,
            "dev_sweep": dev_sweep,
            "test": test,
            "confidence_in_domain": in_conf,
            "confidence_out_of_domain": out_conf,
            "out_of_domain_categories": [q.category for q in out_domain],
        },
    }


def measure_reload_cost(
    model: str, cache_dir: Path, query: str, n_cold: int = 5, n_warm: int = 50
) -> dict[str, float]:
    """Per-query cost of embedding a query when the model is built on every call
    (original prototype) versus once per process (this project)."""
    cold = []
    for _ in range(n_cold):
        start = time.perf_counter()
        FastEmbedDense(model, cache_dir=cache_dir).embed_query(query)
        cold.append((time.perf_counter() - start) * 1000)
    embedder = FastEmbedDense(model, cache_dir=cache_dir)
    embedder.embed_query(query)
    warm = []
    for _ in range(n_warm):
        start = time.perf_counter()
        embedder.embed_query(query)
        warm.append((time.perf_counter() - start) * 1000)
    cold_ms, warm_ms = statistics.median(cold), statistics.median(warm)
    return {
        "model": model,
        "reload_per_call_ms": round(cold_ms, 1),
        "loaded_once_ms": round(warm_ms, 2),
        "speedup": round(cold_ms / warm_ms, 1),
    }


def run_evaluation(
    settings: Settings, models: Sequence[str] | None = None, output_dir: Path | None = None
) -> dict[str, Any]:
    models = list(models or DEFAULT_MODELS)
    output_dir = (output_dir or PROJECT_ROOT / "results").resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    in_domain = load_queries(EVAL_DIR / "in_domain.jsonl")
    out_domain = load_queries(EVAL_DIR / "out_of_domain.jsonl")

    per_model = []
    for i, model in enumerate(models):
        modes = ["dense", "sparse", "hybrid"] if i == 0 else ["dense", "hybrid"]
        print(f"[{i + 1}/{len(models)}] evaluating {model} ({', '.join(modes)}) …", flush=True)
        per_model.append(evaluate_model(model, settings, in_domain, out_domain, modes))

    print("measuring model reload cost …", flush=True)
    reload_cost = measure_reload_cost(
        settings.dense_model, settings.model_cache_dir, in_domain[0].query
    )

    results = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "environment": {
            "python": sys.version.split()[0],
            "platform": f"{platform.system()} {platform.machine()}",
            "processor": platform.processor() or platform.machine(),
            "packages": {
                name: package_version(name) for name in ("fastembed", "qdrant-client", "mcp")
            },
        },
        "dataset": {
            "knowledge_base_documents": per_model[0]["chunks"],
            "in_domain_queries": len(in_domain),
            "out_of_domain_queries": len(out_domain),
            "out_of_domain_general": sum(q.category == "general" for q in out_domain),
            "out_of_domain_near_domain": sum(q.category == "near_domain" for q in out_domain),
        },
        "models": per_model,
        "reload_cost": reload_cost,
    }
    (output_dir / "metrics.json").write_text(json.dumps(results, indent=2))

    from .report import write_report

    write_report(results, output_dir, default_model=settings.dense_model)
    print(f"wrote {output_dir / 'RESULTS.md'}")
    return results
