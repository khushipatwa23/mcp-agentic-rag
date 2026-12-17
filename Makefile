VENV ?= .venv
BIN  := $(VENV)/bin

.PHONY: install ingest ask serve serve-http demo eval rerank-experiment test lint format qdrant clean

install:            ## create the virtualenv and install the package with dev extras
	python3 -m venv $(VENV)
	$(BIN)/pip install -U pip
	$(BIN)/pip install -e ".[dev]"

ingest:             ## (re)build the knowledge base from data/knowledge_base
	$(BIN)/agentic-rag ingest --recreate

ask:                ## example: make ask Q="How do I avoid overfitting?"
	$(BIN)/agentic-rag ask "$(Q)"

serve:              ## run the MCP server over stdio
	$(BIN)/agentic-rag serve

serve-http:         ## run the MCP server over Streamable HTTP on :8000/mcp
	$(BIN)/agentic-rag serve --transport streamable-http --port 8000

demo:               ## drive the server over stdio with the MCP client; writes results/demo_transcript.md
	$(BIN)/python scripts/demo_client.py

eval:               ## run the evaluation; writes results/
	$(BIN)/agentic-rag eval

rerank-experiment:  ## cross-encoder reranking experiment; writes results/reranking_experiment.md
	$(BIN)/python scripts/experiments/reranking.py

test:               ## run the offline test suite
	$(BIN)/pytest

lint:               ## ruff lint + format check
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .

format:             ## auto-format and fix lint
	$(BIN)/ruff format .
	$(BIN)/ruff check --fix .

qdrant:             ## start a Qdrant server in Docker (then set QDRANT_URL=http://localhost:6333)
	docker compose up -d qdrant

clean:              ## remove local vector storage and caches (keeps downloaded models)
	rm -rf storage .pytest_cache .ruff_cache
