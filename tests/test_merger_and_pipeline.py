"""End-to-end tests for HybridRouterPipeline covering SQL, RAG, and BOTH paths."""

import sqlite3

from src.merger import ResultMerger
from src.pipeline import HybridRouterPipeline
from src.retrieval import DocumentRetriever, FromScratchVectorStore
from src.router import QueryRouter, Route
from src.text_to_sql import SQLiteDatabase, TextToSQLGenerator


class _MockEmbedder:
    """Tiny keyword-hash 4D embedder for deterministic offline tests."""

    def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            low = text.lower()
            vectors.append(
                [
                    1.0 if ("sla" in low or "policy" in low or "hours" in low) else 0.0,
                    1.0 if ("refund" in low or "billing" in low) else 0.0,
                    1.0 if ("ticket" in low or "priority" in low) else 0.0,
                    0.1,
                ]
            )
        return vectors


class _PromptAwareLLM:
    def __init__(self, route_label: str, sql_reply: str = "SELECT COUNT(*) AS cnt FROM tickets") -> None:
        self.route_label = route_label
        self.sql_reply = sql_reply
        self.last_merge_prompt = ""

    def generate(self, prompt: str) -> str:
        if prompt.rstrip().endswith("Route:"):
            return self.route_label
        if "Convert the user's question into ONE read-only SQLite query" in prompt:
            return self.sql_reply
        self.last_merge_prompt = prompt
        return "Merged grounded answer."


def _setup_pipeline(tmp_path, route_label: str):
    db_path = tmp_path / "helpdesk.db"
    with sqlite3.connect(db_path) as conn:
        conn.execute("CREATE TABLE tickets (id INTEGER PRIMARY KEY, priority TEXT)")
        conn.executemany(
            "INSERT INTO tickets (id, priority) VALUES (?, ?)",
            [(1, "HIGH"), (2, "HIGH"), (3, "LOW")],
        )

    database = SQLiteDatabase(db_path)
    retriever = DocumentRetriever(embedder=_MockEmbedder(), store=FromScratchVectorStore())
    retriever.index_texts(
        [
            ("sla_policy.md", "High priority ticket SLA policy requires response within 2 hours."),
            ("billing.md", "Billing refunds are processed within 5 business days."),
        ]
    )
    llm = _PromptAwareLLM(route_label=route_label)
    pipeline = HybridRouterPipeline(
        router=QueryRouter(llm=llm),
        sql_generator=TextToSQLGenerator(llm=llm, database=database, max_rows=20),
        retriever=retriever,
        merger=ResultMerger(llm=llm),
        database=database,
        rag_top_k=1,
    )
    return pipeline, llm


def test_pipeline_sql_only_path(tmp_path):
    pipeline, llm = _setup_pipeline(tmp_path, "SQL")
    out = pipeline.answer("How many tickets exist?")
    assert out.route == Route.SQL
    assert out.sql_result is not None
    assert out.sql_result.result.rows == [{"cnt": 3}]
    assert out.doc_results == []
    assert "SQL Results:" in llm.last_merge_prompt
    assert "Document Excerpts:" not in llm.last_merge_prompt


def test_pipeline_rag_only_path(tmp_path):
    pipeline, llm = _setup_pipeline(tmp_path, "RAG")
    out = pipeline.answer("What is the billing refund policy?")
    assert out.route == Route.RAG
    assert out.sql_result is None
    assert len(out.doc_results) == 1
    assert out.doc_results[0].source == "billing.md"
    assert "Document Excerpts:" in llm.last_merge_prompt
    assert "SQL Results:" not in llm.last_merge_prompt


def test_pipeline_both_path_merges_sql_and_docs(tmp_path):
    pipeline, llm = _setup_pipeline(tmp_path, "BOTH")
    out = pipeline.answer("How many high priority tickets exist and what is the SLA policy?")
    assert out.route == Route.BOTH
    assert out.sql_result is not None
    assert len(out.doc_results) == 1
    assert out.doc_results[0].source == "sla_policy.md"
    assert "SQL Results:" in llm.last_merge_prompt
    assert "Document Excerpts:" in llm.last_merge_prompt
