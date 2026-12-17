"""Experiment: does a cross-encoder reranker improve retrieval on this knowledge base?

Takes the top 10 hybrid candidates for each in-domain question and re-orders them with a
cross-encoder. Writes results/reranking_experiment.md.

    python scripts/experiments/reranking.py

Outcome (see the results file): on this FAQ data every reranker tried was worse than
plain hybrid search and added 30-180 ms per query, so reranking is not part of the
pipeline. Cross-encoders trained on MS MARCO web passages do not transfer well to
short, paraphrased FAQ questions.
"""

from __future__ import annotations

import statistics
import time

from fastembed.rerank.cross_encoder import TextCrossEncoder
from qdrant_client import QdrantClient

from agentic_rag.config import PROJECT_ROOT, get_settings
from agentic_rag.evaluation import EVAL_DIR, hit_at_k, load_queries, reciprocal_rank
from agentic_rag.service import RAGService

RERANKERS = [
    "Xenova/ms-marco-MiniLM-L-6-v2",
    "jinaai/jina-reranker-v1-turbo-en",
    "BAAI/bge-reranker-base",
]
CANDIDATES = 10


def main() -> None:
    settings = get_settings().model_copy(update={"qdrant_collection": "rerank-exp"})
    service = RAGService(settings, client=QdrantClient(":memory:"), web=None)
    service.ingest_paths()
    queries = load_queries(EVAL_DIR / "in_domain.jsonl")

    candidates = {
        q.query: service.search(q.query, top_k=CANDIDATES, mode="hybrid") for q in queries
    }

    def score(ranked_lists, extra_ms=None):
        pairs = list(zip(queries, ranked_lists, strict=True))
        return {
            "hit@1": statistics.mean(hit_at_k(r, q.expected_id, 1) for q, r in pairs),
            "hit@3": statistics.mean(hit_at_k(r, q.expected_id, 3) for q, r in pairs),
            "mrr@10": statistics.mean(reciprocal_rank(r, q.expected_id) for q, r in pairs),
            "extra_ms": statistics.median(extra_ms) if extra_ms else 0.0,
        }

    rows = [
        (
            "none (hybrid only)",
            score([[h.doc_id for h in candidates[q.query].hits] for q in queries]),
        )
    ]
    for name in RERANKERS:
        encoder = TextCrossEncoder(name, cache_dir=str(settings.model_cache_dir))
        ranked_lists, timings = [], []
        for q in queries:
            hits = candidates[q.query].hits
            start = time.perf_counter()
            scores = list(encoder.rerank(q.query, [h.text for h in hits]))
            timings.append((time.perf_counter() - start) * 1000)
            order = sorted(zip(scores, hits, strict=True), key=lambda pair: -pair[0])
            ranked_lists.append([h.doc_id for _, h in order])
        rows.append((name, score(ranked_lists, timings)))
        print(f"{name}: {rows[-1][1]}")

    lines = [
        "# Experiment: cross-encoder reranking",
        "",
        f"Top {CANDIDATES} hybrid candidates from `{settings.dense_model}`, re-ordered by a "
        f"cross-encoder; {len(queries)} in-domain questions. Produced by "
        "[`scripts/experiments/reranking.py`](../scripts/experiments/reranking.py).",
        "",
        "| Reranker | Hit@1 | Hit@3 | MRR@10 | Added latency (median) |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, m in rows:
        lines.append(
            f"| `{name}` | {m['hit@1']:.1%} | {m['hit@3']:.1%} | {m['mrr@10']:.3f} "
            f"| {m['extra_ms']:.0f} ms |"
        )
    lines += [
        "",
        "**Conclusion:** none of the rerankers beat plain hybrid search on this data, and all "
        "of them add latency, so the pipeline does not rerank. Re-run this experiment if the "
        "knowledge base changes to longer, passage-style documents, which are closer to what "
        "these cross-encoders were trained on.",
        "",
    ]
    out = PROJECT_ROOT / "results" / "reranking_experiment.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
