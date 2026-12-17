# Agentic RAG over MCP: hybrid search with a confidence-gated web fallback

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![MCP](https://img.shields.io/badge/MCP-Python%20SDK%202.x-black)
![Qdrant](https://img.shields.io/badge/vector%20DB-Qdrant-dc244c)
![License](https://img.shields.io/badge/license-MIT-green)

An [MCP](https://modelcontextprotocol.io) server that gives any MCP client (Claude Desktop,
Claude Code, Cursor, ...) a searchable knowledge base, and the judgement to notice when that
knowledge base doesn't have the answer. It searches a Qdrant collection with **hybrid dense +
BM25 retrieval**, measures how closely the best match fits the question, and **falls back to
live web search with Firecrawl** only when the match is weak. Every answer explains which
source it used and why.

This project rebuilds and extends
[`mcp-agentic-rag-firecrawl`](https://github.com/patchy631/ai-engineering-hub/tree/main/mcp-agentic-rag-firecrawl)
as a tested, evaluated Python package (see [what changed](#what-changed-from-the-original)).

## See it in action

Both screenshots are from Claude Code with this server connected over MCP. Claude makes one
`smart_search` call; the server decides where the context comes from and says why, and
Claude writes the answer from that context and cites it.

**A question the knowledge base covers is answered locally.** *"How can I stop my model from
memorizing the training data?"* shares almost no words with the stored entry *"How do I avoid
overfitting?"*, but semantic search still finds it. Confidence is 0.65, above the 0.60
threshold, so the server returns knowledge-base entries without spending a web search, and
Claude cites them (`ml_faq-09`, `-30`, `-08`, `-14`).

![Claude Code answering a machine-learning question from the knowledge base](docs/images/claude-code-knowledge-base.png)

**A question it doesn't cover falls back to the web.** *"Who won the 2022 FIFA World Cup?"*
scores only 0.39 against the knowledge base, so the server searches the web with Firecrawl
and returns pages from Wikipedia, FIFA and ESPN. Claude answers from them (Argentina, 4–2 on
penalties after a 3–3 draw with France) and lists them as sources.

![Claude Code answering a football question from a web search](docs/images/claude-code-web-fallback.png)

To try it yourself, see [Connect it to an MCP client](#connect-it-to-an-mcp-client).

## Results

Measured with the reproducible evaluation in [`results/RESULTS.md`](results/RESULTS.md):
62 paraphrased questions about a 40-entry ML knowledge base, plus 30 questions it does not
cover. Same knowledge base, questions and chunking for every configuration.

| | Original prototype's setup | This project |
|---|---|---|
| **Right entry in the top 3** (Hit@3) | 82.3% | **93.5%** |
| **Ranking quality** (MRR@10) | 0.758 | **0.850** |
| **Off-topic questions routed to the web** (held-out) | no routing: the LLM picks a tool from its description | **100%** (15 of 15, incl. ML-adjacent ones such as CUDA errors) |
| **In-domain questions answered locally** (held-out) | no routing | **93.5%** (29 of 31) |
| **Query embedding time** | 69 ms (model rebuilt on every call) | **9.4 ms** (loaded once, ~7x faster) |
| **Tests** | none | **59**, offline, < 1 s |

"Original prototype's setup" is its embedding model (`nomic-embed-text-v1.5`) with dense-only
search, re-run on this evaluation set. This project uses `bge-base-en-v1.5` with hybrid search.

![Retrieval quality by embedding model and search mode](results/retrieval_quality.png)

![Routing: best-match similarity separates covered from uncovered questions](results/routing.png)

What the numbers showed, and the decisions that followed:

- **Hybrid search is not automatically better.** It raised Hit@3 for all four embedding
  models, but cut MiniLM's Hit@1 from 83.9% to 75.8%. The default was chosen by measurement,
  not by assumption.
- **The best ranker was the worst router.** `all-MiniLM-L6-v2` ranks best (MRR 0.891), but its
  similarity scores separate covered from uncovered questions poorly: 87.0% balanced routing
  accuracy against 96.8% for `bge-base-en-v1.5`. Routing is the whole point of an agentic
  system, so the default is `bge-base-en-v1.5`.
- **Cross-encoder reranking made results worse.** Three rerankers lowered MRR to 0.70-0.79 and
  added 29-178 ms per query
  ([experiment](results/reranking_experiment.md)), so the pipeline does not rerank.
- **Two error patterns remain** ([error analysis](results/RESULTS.md#4-error-analysis-hit1-misses-bge-base-en-v15-hybrid)):
  closely related entries ("holdout split" vs "train/test ratio", "Adam step size" vs
  "gradient descent"), and one *hub* entry, "How to handle missing values?", whose answer
  mentions rows and columns and is wrongly ranked first for 5 of the 15 Hit@1 misses. The right
  entry is still among the 3 chunks retrieved 93.5% of the time.

> The evaluation set is small and hand-written, so treat the numbers as a comparison between
> configurations, not as a general benchmark.

## How it works

```mermaid
flowchart LR
    host["MCP host<br/>Claude Desktop · Claude Code · Cursor"]
    host -- "stdio or Streamable HTTP" --> server["MCP server<br/>5 tools · 1 resource · 1 prompt"]
    server --> retrieve["Hybrid retrieval<br/>dense + BM25, fused with RRF"]
    retrieve <--> kb[("Qdrant<br/>embedded or server")]
    retrieve --> gate{"best cosine similarity<br/>≥ 0.60?"}
    gate -- "yes" --> local["Knowledge-base chunks<br/>with sources"]
    gate -- "no" --> web["Firecrawl web search"]
    files["Markdown / text files"] --> ingest["Ingestion<br/>split → chunk → embed"]
    urls["URLs and notes<br/>(added through MCP tools)"] --> ingest
    ingest --> kb
```

1. **Ingestion** splits Markdown on `## ` headings (one FAQ entry = one document), chunks long
   sections with overlap, and stores two vectors per chunk in Qdrant: a dense
   `bge-base-en-v1.5` embedding (cosine) and a sparse BM25 vector (IDF computed by Qdrant).
   Point IDs are deterministic, so re-ingesting a file or URL replaces it instead of
   duplicating it.
2. **Retrieval** runs the dense and BM25 searches as prefetches and fuses them with
   Reciprocal Rank Fusion through Qdrant's Query API.
3. **Routing.** RRF scores come from ranks, not from how similar the text is, so they can't
   say whether the knowledge base covers a question at all. The router therefore uses the
   best dense cosine similarity as its confidence. At or above the threshold (0.60, tuned on a
   dev split) it answers from the knowledge base; below it, it searches the web. If the web
   can't be searched (no Firecrawl key, or the call fails), it **abstains**: it returns
   route `none` and says why, instead of handing the model unrelated chunks to build an
   answer on.

## Quickstart

Requires Python 3.11+. No Docker and no API key needed to start.

```bash
git clone https://github.com/khushipatwa23/mcp-agentic-rag.git
cd mcp-agentic-rag
make install                      # creates .venv and installs the package
source .venv/bin/activate
cp .env.example .env              # optional: add FIRECRAWL_API_KEY for web fallback

agentic-rag ingest                # first run downloads the embedding models (~0.2 GB)
agentic-rag ask "How can I stop my model from memorizing the training data?"
```

```text
route=knowledge_base  confidence=0.655  threshold=0.60
reason: Closest knowledge-base chunk has similarity 0.65, at or above the 0.60 threshold.
  [1] ml_faq-09      score=1.0000  cos_sim=0.655  data/knowledge_base/ml_faq.md
    How do I avoid overfitting? Use techniques like cross-validation, regularization, pruning (for
    trees), and dropout (for neural nets). Collecting more data, data augmentation, simpler models
  ...
```

Other commands: `agentic-rag search "..." --mode dense|sparse|hybrid`, `agentic-rag web "..."`,
`agentic-rag add-url <url>`, `agentic-rag stats`, `agentic-rag eval`. Run `make` targets for
the common workflows (`make test`, `make eval`, `make demo`, `make serve-http`).

## Connect it to an MCP client

Replace `/ABSOLUTE/PATH/TO/mcp-agentic-rag` with the folder you cloned into.

**Claude Code**

```bash
claude mcp add agentic-rag -- /ABSOLUTE/PATH/TO/mcp-agentic-rag/.venv/bin/agentic-rag-server
```

If your terminal says `claude: command not found` (common when you only use the VS Code
extension), run the `claude` program bundled with the extension instead:
`~/.vscode/extensions/anthropic.claude-code-<version>/resources/native-binary/claude mcp add ...`.
Then start a new Claude Code conversation so it picks up the new tools.

**Claude Desktop**: add [`configs/claude_desktop_config.json`](configs/claude_desktop_config.json)
to `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS) or
`%APPDATA%\Claude\claude_desktop_config.json` (Windows), then restart the app.

**Cursor**: add [`configs/cursor_mcp.json`](configs/cursor_mcp.json) to `~/.cursor/mcp.json`.

**Streamable HTTP** (any client that takes a URL):

```bash
agentic-rag serve --transport streamable-http --port 8000   # → http://127.0.0.1:8000/mcp
```

Then ask your assistant something like *"Using the agentic-rag tools, how should I handle a
dataset where only 2% of examples are fraud?"* or *"Remember this page:
https://scikit-learn.org/stable/modules/cross_validation.html"*.

To see the protocol without an AI client, `make demo` starts the server over stdio and calls
every tool with the official MCP client. Its output is saved in
[`results/demo_transcript.md`](results/demo_transcript.md).

> **Embedded Qdrant is single-process.** While an MCP client is running the server, stop it
> before using `agentic-rag ingest` from the terminal, or run `make qdrant` (Docker) and set
> `QDRANT_URL=http://localhost:6333` so both can share one database.

## MCP interface

| Kind | Name | What it does |
|---|---|---|
| Tool | `smart_search` | Searches the knowledge base, checks confidence, falls back to the web. Returns `decision {route, confidence, threshold, reason}` with the results; route `none` means neither source can answer. **The default tool.** |
| Tool | `search_knowledge_base` | Hybrid search only. Returns chunks with source, ranking score and cosine similarity. |
| Tool | `web_search` | Firecrawl web search, optionally with page markdown. |
| Tool | `add_url_to_knowledge_base` | Scrapes a page with Firecrawl, then chunks, embeds and indexes it. |
| Tool | `add_text_to_knowledge_base` | Indexes a note or snippet with a source for citation. |
| Resource | `kb://stats` | Collection size, models, search mode, threshold, backend. |
| Prompt | `answer_with_sources` | Asks the model to use `smart_search` and cite its sources. |

Every tool declares a typed **output schema** (from Pydantic models) and MCP **annotations**
(read-only, open-world, idempotent), and turns expected failures, such as a missing API key,
into readable tool errors the model can act on.

## Project structure

```text
mcp-agentic-rag/
├── src/agentic_rag/
│   ├── server.py         # MCP server: tools, resource, prompt; stdio + Streamable HTTP
│   ├── service.py        # composition root shared by the server and the CLI
│   ├── router.py         # confidence-gated routing: knowledge base vs web
│   ├── retriever.py      # dense / BM25 / hybrid retrieval + routing confidence
│   ├── vector_store.py   # Qdrant collection, upserts, Query API search with RRF
│   ├── embeddings.py     # FastEmbed dense + sparse embedders, loaded once
│   ├── ingestion.py      # Markdown section loader + recursive chunker with overlap
│   ├── web_search.py     # Firecrawl v2 client: search, scrape, retries
│   ├── models.py         # Pydantic models (also the MCP output schemas)
│   ├── config.py         # settings from environment / .env
│   ├── evaluation.py     # retrieval + routing + latency evaluation
│   ├── report.py         # writes results/RESULTS.md and the charts
│   └── cli.py            # `agentic-rag` command
├── data/
│   ├── knowledge_base/   # documents to index (ml_faq.md: 40 entries)
│   └── eval/             # labelled evaluation questions (in-domain, out-of-domain)
├── results/              # generated: RESULTS.md, metrics.json, charts, demo transcript
├── scripts/
│   ├── demo_client.py    # drives the server over stdio with the MCP client
│   └── experiments/      # reranking experiment
├── tests/                # 59 offline tests (fake embedders, in-memory Qdrant)
├── docs/images/          # screenshots used in this README
├── configs/              # MCP client configuration examples
├── .github/workflows/    # CI: ruff + pytest on Python 3.11-3.13
├── docker-compose.yml    # optional Qdrant server
├── Makefile
└── pyproject.toml
```

## Configuration

All settings are optional and read from the environment or `.env`
(see [`.env.example`](.env.example)).

| Variable | Default | Purpose |
|---|---|---|
| `FIRECRAWL_API_KEY` | unset | Enables web search, the web fallback and `add_url_to_knowledge_base`. |
| `QDRANT_URL` | unset | Use a Qdrant server instead of embedded storage in `storage/qdrant`. |
| `DENSE_MODEL` | `BAAI/bge-base-en-v1.5` | Any FastEmbed text model. Changing it needs `ingest --recreate`. |
| `SEARCH_MODE` | `hybrid` | `dense`, `sparse` (BM25) or `hybrid`. |
| `TOP_K` | `3` | Chunks returned per query. |
| `RELEVANCE_THRESHOLD` | `0.60` | Routing threshold. Re-tune with `agentic-rag eval` after changing the model or data. |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Chunking, in characters. |

## Use your own documents

1. Put `.md` or `.txt` files in `data/knowledge_base/`. In Markdown, each `## ` heading starts
   a new document, so FAQs, runbooks and notes split naturally.
2. Run `agentic-rag ingest --recreate`.
3. For a trustworthy threshold, write your own `data/eval/in_domain.jsonl`
   (`{"query": ..., "expected_id": "<file-stem>-<NN>"}`) and `out_of_domain.jsonl`, then run
   `agentic-rag eval` and copy the suggested threshold into `.env`.

## Evaluation

```bash
agentic-rag eval                       # all four embedding models → results/
agentic-rag eval --models BAAI/bge-small-en-v1.5
python scripts/experiments/reranking.py
```

The evaluation builds an in-memory index per embedding model (it never touches your
knowledge base) and measures:

- **Retrieval:** Hit@1/3/5 and MRR@10 for dense, BM25 and hybrid search, plus warm p50/p95
  latency.
- **Routing:** questions are split into interleaved dev/test halves; the threshold with the
  best balanced accuracy on dev is reported on the held-out test half, separately for
  general and ML-adjacent off-topic questions.
- **Model lifecycle:** query-embedding time when the model is rebuilt per call (the original
  design) vs loaded once.

## Development

```bash
make test     # 59 tests, offline: deterministic fake embedders + in-memory Qdrant
make lint     # ruff check + format check
```

The tests cover chunking edge cases, every search mode, idempotent re-ingestion, model and
collection mismatch, every routing branch (confident, web fallback, abstaining with no key or a failed web call), the
Firecrawl client (v2 parsing, retries on 429/5xx, auth errors, URL validation), and the MCP
server end to end through the official client (tool schemas, structured results, errors,
the resource and the prompt).

## What changed from the original

| Area | Original | This project |
|---|---|---|
| Code | 2 scripts + notebook | Installable package (`src/` layout), CLI, typed settings |
| Retrieval | Dense only | Hybrid dense + BM25 with RRF in Qdrant's Query API |
| Choosing a source | The LLM guesses from tool descriptions | Confidence-gated router with a held-out-tuned threshold and an explanation |
| Web search | Firecrawl v1, raw response text | Firecrawl v2, typed results, retries with backoff, graceful degradation |
| Knowledge base | 20 FAQs hard-coded in Python, loaded from a notebook | Markdown/text ingestion with chunking; URLs and notes can be added at runtime |
| Infrastructure | Qdrant in Docker required | Embedded Qdrant by default; Qdrant server optional |
| Embedding model | Rebuilt on every tool call | Loaded once per process (~7x faster queries) |
| MCP | 2 tools returning strings (`mcp` 1.x `FastMCP`) | 5 tools with output schemas and annotations, a resource and a prompt; `mcp` 2.x `MCPServer`; stdio + HTTP |
| Quality | No tests or evaluation | 59 tests, CI, reproducible evaluation with charts and error analysis |

## Limitations and next steps

- The evaluation set (92 questions) was written by the same person as the knowledge base. A
  larger, independently written set would give tighter numbers.
- One global threshold routes every query. A calibrated classifier over several signals (top
  similarity, margin to the second hit, BM25 overlap) could route ML-adjacent questions
  better.
- No answer-level evaluation yet: an LLM-as-judge pass over generated answers would measure
  end-to-end quality, not just retrieval.
- Embedded Qdrant allows one process at a time; use Qdrant server mode for shared use.

## Acknowledgements

Based on [`mcp-agentic-rag-firecrawl`](https://github.com/patchy631/ai-engineering-hub/tree/main/mcp-agentic-rag-firecrawl)
from **patchy631/ai-engineering-hub** (MIT). The first 20 knowledge-base entries are adapted
from that project. Built with [Qdrant](https://qdrant.tech), [FastEmbed](https://github.com/qdrant/fastembed),
[Firecrawl](https://www.firecrawl.dev) and the [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk).

## License

[MIT](LICENSE)
