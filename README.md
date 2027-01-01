# text-to-sql-rag-router

Router that answers questions over both a SQLite database and documents.

## Problem and purpose

Structured questions are best answered with SQL, while unstructured questions need document search. The router picks the right path for each question—or uses both—and merges the results into a single grounded answer. Retrieval is written **from scratch** (pure Python cosine similarity, no LangChain or vector database libraries) to make the underlying mechanics transparent.

## Status

**Phase 1 implemented** using **SQLite + Google Gemini**, with offline unit and integration tests covering routing, adversarial SQL validation, read-only SQLite execution, from-scratch vector search, and result merging.

## Features

| Feature | Status |
| --- | --- |
| Query routing (`SQL`, `RAG`, `BOTH` with deterministic fallback) | Implemented |
| Natural language to SQLite with validation & retry loop | Implemented |
| Strict read-only SQL validation + SQLite read-only URI mode | Implemented |
| Vector search from scratch (pure-Python cosine similarity + JSON store) | Implemented |
| Merging SQL results and document excerpts into one answer | Implemented |

## Tech stack

- Python 3.10+ (standard library for vector math, persistence, and SQLite)
- Google Gemini (`google-genai`) for routing, SQL generation, embeddings, and synthesis
- SQLite (opened with `?mode=ro` and `PRAGMA query_only = ON` for generated queries)
- `pytest` for automated tests

## Architecture

```mermaid
flowchart LR
    Q["Question"] --> Router["Router (SQL / RAG / BOTH)"]
    Router --> SQL["Text-to-SQL (validated read-only SQLite)"]
    Router --> RAG["Document retrieval (from-scratch cosine store)"]
    SQL --> Merger["Result merger"]
    RAG --> Merger
    Merger --> Answer["Grounded answer"]
```

## Project structure

```text
text-to-sql-rag-router/
├── src/
│   ├── config.py
│   ├── llm.py
│   ├── pipeline.py
│   ├── router/
│   │   └── query_router.py
│   ├── text_to_sql/
│   │   ├── validator.py
│   │   ├── database.py
│   │   └── generator.py
│   ├── retrieval/
│   │   ├── chunker.py
│   │   ├── vector_store.py
│   │   └── retriever.py
│   └── merger/
│       └── result_merger.py
├── data/
│   └── .gitkeep
├── tests/
├── .env.example
├── pyproject.toml
├── requirements.txt
└── README.md
```

## How to run

```bash
# 1. Install dependencies
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2. Configure environment
cp .env.example .env
# Set GEMINI_API_KEY and SQLITE_DB_PATH in .env

# 3. Index documents into the from-scratch JSON vector store
python -m src.pipeline index ./data/docs

# 4. Ask a question (automatically routes to SQL, RAG, or BOTH)
python -m src.pipeline ask "How many high priority tickets exist and what is the SLA policy?"
```

## Running tests

All tests run offline with zero API keys required:

```bash
pytest
```

## Roadmap

1. ~~Choose the SQL database and LLM API (SQLite + Gemini).~~ ✅
2. ~~Implement document embedding storage and vector search from scratch.~~ ✅
3. ~~Implement natural language to SQL generation with read-only SQL validation.~~ ✅
4. ~~Build the query router (SQL, documents, or both) and result merger.~~ ✅
5. ~~Add unit and integration tests along with setup documentation.~~ ✅
6. Next: Add an evaluation harness comparing LLM routing vs heuristic routing accuracy and SQL execution accuracy on a labeled test set.
