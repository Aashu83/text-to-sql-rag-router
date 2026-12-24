# text-to-sql-rag-router

Router that answers questions over both a SQL database and documents.

## Problem and purpose

Structured questions are best answered with SQL, while unstructured questions need document search. The router picks the right path for each question—or uses both—and merges the results into a single answer. Retrieval is written from scratch, without LangChain or vector database libraries, to understand the underlying mechanics.

## Status

Planned. There is no code in this repository yet; all features below are currently **Planned**.

## Features

| Feature | Status |
| --- | --- |
| Query routing | Planned |
| Natural language to SQL | Planned |
| Read-only SQL validation (proposed) | Planned |
| Vector search from scratch | Planned |
| Merging results into one answer | Planned |

## Tech stack

- Python
- LLM API (provider to be decided)
- SQL database (to be decided)

## Architecture

```mermaid
flowchart LR
    Q["Question"] --> Router["Router"]
    Router --> SQL["Text-to-SQL path"]
    Router --> RAG["Document retrieval path (from scratch)"]
    SQL --> Merger["Result merger"]
    RAG --> Merger
    Merger --> Answer["Answer"]
```

## Planned structure

```text
text-to-sql-rag-router/
├── src/
│   ├── router/
│   ├── text_to_sql/
│   ├── retrieval/
│   └── merger/
├── data/
├── tests/
├── .env.example
├── requirements.txt
└── README.md
```

## How to run

Coming soon.

## Roadmap

1. Choose the SQL database and LLM API.
2. Implement document embedding storage and vector search from scratch.
3. Implement natural language to SQL generation with read-only SQL validation (proposed).
4. Build the query router (SQL, documents, or both) and result merger.
5. Add unit and integration tests along with setup documentation.
