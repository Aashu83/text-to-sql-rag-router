"""Merges SQL results and retrieved documents into a single grounded answer."""

from __future__ import annotations

from dataclasses import dataclass

from src.llm import LLMClient
from src.retrieval.vector_store import SearchResult
from src.router.query_router import Route
from src.text_to_sql.generator import SQLGenerationResult


@dataclass(frozen=True)
class MergedAnswer:
    """Unified output returned by the hybrid router pipeline."""

    question: str
    route: Route
    answer: str
    sql_result: SQLGenerationResult | None
    doc_results: list[SearchResult]


class ResultMerger:
    """Synthesizes structured SQL rows and unstructured document chunks."""

    def __init__(self, llm: LLMClient) -> None:
        self.llm = llm

    def _build_prompt(
        self,
        question: str,
        sql_result: SQLGenerationResult | None,
        doc_results: list[SearchResult],
    ) -> str:
        sections: list[str] = [
            "Answer the user's question concisely using ONLY the evidence provided below. "
            "If SQL data is present, cite exact values. If document excerpts are present, "
            "reference their source name in brackets (e.g. [sla_policy.md])."
        ]
        if sql_result is not None:
            sections.append(
                f"SQL Query:\n{sql_result.sql}\n\n"
                f"SQL Results:\n{sql_result.result.to_markdown_table()}"
            )
        if doc_results:
            docs_block = "\n\n".join(
                f"[{item.source}] (score={item.score:.3f})\n{item.text}"
                for item in doc_results
            )
            sections.append(f"Document Excerpts:\n{docs_block}")

        sections.append(f"Question: {question.strip()}\n\nAnswer:")
        return "\n\n".join(sections)

    def merge(
        self,
        question: str,
        route: Route,
        sql_result: SQLGenerationResult | None = None,
        doc_results: list[SearchResult] | None = None,
    ) -> MergedAnswer:
        docs = list(doc_results or [])
        if sql_result is None and not docs:
            return MergedAnswer(
                question=question,
                route=route,
                answer="No database records or document excerpts were available to answer this question.",
                sql_result=None,
                doc_results=[],
            )
        prompt = self._build_prompt(question, sql_result, docs)
        answer = self.llm.generate(prompt).strip()
        return MergedAnswer(
            question=question,
            route=route,
            answer=answer,
            sql_result=sql_result,
            doc_results=docs,
        )
