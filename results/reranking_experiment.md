# Experiment: cross-encoder reranking

Top 10 hybrid candidates from `BAAI/bge-base-en-v1.5`, re-ordered by a cross-encoder; 62 in-domain questions. Produced by [`scripts/experiments/reranking.py`](../scripts/experiments/reranking.py).

| Reranker | Hit@1 | Hit@3 | MRR@10 | Added latency (median) |
|---|---:|---:|---:|---:|
| `none (hybrid only)` | 75.8% | 93.5% | 0.850 | 0 ms |
| `Xenova/ms-marco-MiniLM-L-6-v2` | 69.4% | 82.3% | 0.783 | 29 ms |
| `jinaai/jina-reranker-v1-turbo-en` | 54.8% | 82.3% | 0.702 | 34 ms |
| `BAAI/bge-reranker-base` | 66.1% | 88.7% | 0.787 | 178 ms |

**Conclusion:** none of the rerankers beat plain hybrid search on this data, and all of them add latency, so the pipeline does not rerank. Re-run this experiment if the knowledge base changes to longer, passage-style documents, which are closer to what these cross-encoders were trained on.
