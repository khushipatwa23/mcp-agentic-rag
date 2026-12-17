# Demo transcript

Produced by [`scripts/demo_client.py`](../scripts/demo_client.py): the MCP server runs as a subprocess and every call below goes over stdio through the official MCP Python client. Long text fields are shortened.

## 1. Discovery

What a host sees after connecting.

```json
{
  "name": "agentic-rag",
  "version": "0.1.0",
  "tools": {
    "smart_search": "Smart search (knowledge base → web fallback)",
    "search_knowledge_base": "Search knowledge base",
    "web_search": "Web search (Firecrawl)",
    "add_url_to_knowledge_base": "Add web page to knowledge base",
    "add_text_to_knowledge_base": "Add text to knowledge base"
  }
}
```

## 2. Resource `kb://stats`

```json
{
  "collection": "knowledge_base",
  "points": 40,
  "dense_model": "BAAI/bge-base-en-v1.5",
  "sparse_model": "Qdrant/bm25",
  "search_mode": "hybrid",
  "relevance_threshold": 0.6,
  "backend": "qdrant-embedded",
  "web_search_enabled": false
}
```

## 3. Knowledge-base search

A paraphrased question: it shares almost no words with the stored question 'How do I avoid overfitting?'.

**search_knowledge_base** `{"query": "How can I stop my model from memorizing the training data?", "top_k": 2}`

```json
{
  "query": "How can I stop my model from memorizing the training data?",
  "mode": "hybrid",
  "hits": [
    {
      "text": "How do I avoid overfitting? Use techniques like cross-validation, regularization, pruning (for trees), and dropout (for neural nets). Collecting more data, data augmentation, simpler models and early stopping also help.",
      "score": 1.0,
      "similarity": 0.6548,
      "doc_id": "ml_faq-09",
      "source": "data/knowledge_base/ml_faq.md",
      "title": "How do I avoid overfitting?"
    },
    {
      "text": "What is early stopping? Early stopping monitors performance on a validation set during training and stops when it has not improved for a set number of epochs (the patience). The weights from the best epoch are kept. It i …",
      "score": 0.4167,
      "similarity": 0.5601,
      "doc_id": "ml_faq-30",
      "source": "data/knowledge_base/ml_faq.md",
      "title": "What is early stopping?"
    }
  ],
  "confidence": 0.6548,
  "latency_ms": 143.95
}
```

## 4. Smart search: question covered by the knowledge base

High confidence, so the router answers locally and does not spend a web search.

**smart_search** `{"query": "What does an AUC of 0.5 mean?", "top_k": 1}`

```json
{
  "query": "What does an AUC of 0.5 mean?",
  "decision": {
    "route": "knowledge_base",
    "confidence": 0.7147,
    "threshold": 0.6,
    "reason": "Closest knowledge-base chunk has similarity 0.71, at or above the 0.60 threshold."
  },
  "knowledge_base_hits": [
    {
      "text": "What do the ROC curve and AUC tell me? The ROC curve plots the true positive rate against the false positive rate across all classification thresholds. The area under it (AUC) is the probability that the model ranks a ra …",
      "score": 1.0,
      "similarity": 0.7147,
      "doc_id": "ml_faq-26",
      "source": "data/knowledge_base/ml_faq.md",
      "title": "What do the ROC curve and AUC tell me?"
    }
  ],
  "web_results": [],
  "warnings": [],
  "latency_ms": 9.16
}
```

## 5. Smart search: question outside the knowledge base

Low confidence, so the router falls back to Firecrawl web search. Without FIRECRAWL_API_KEY it abstains (route `none`) and explains why, instead of returning unrelated knowledge-base entries.

**smart_search** `{"query": "Who won the 2022 FIFA World Cup?", "top_k": 1}`

```json
{
  "query": "Who won the 2022 FIFA World Cup?",
  "decision": {
    "route": "none",
    "confidence": 0.3912,
    "threshold": 0.6,
    "reason": "Closest knowledge-base chunk has similarity 0.39, below the 0.60 threshold: the knowledge base likely does not cover this."
  },
  "knowledge_base_hits": [],
  "web_results": [],
  "warnings": [
    "No source can answer this question: the knowledge base does not cover it and web search is off. Set FIRECRAWL_API_KEY in .env to search the web."
  ],
  "latency_ms": 8.28
}
```

## 6. Direct web search

**web_search → error** `{"query": "latest PyTorch release", "limit": 3}`

```json
{
  "is_error": true,
  "message": "Error executing tool web_search: Web search is disabled: set FIRECRAWL_API_KEY in .env (free key at https://www.firecrawl.dev)."
}
```

## 7. Prompt `answer_with_sources`

**answer_with_sources** `{"question": "What is RAG?"}`

```json
{
  "messages": [
    "Answer the question below. First call the `smart_search` tool with the question. Base your answer only on the returned context; if the context does not answer the question, say so. Say whether the context came from the k …"
  ]
}
```
