"""Query routing across SQL, document RAG, or both paths."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from src.llm import LLMClient


class Route(str, Enum):
    """Execution paths supported by the hybrid router."""

    SQL = "sql"
    RAG = "rag"
    BOTH = "both"


@dataclass(frozen=True)
class RoutingDecision:
    """Router classification result with reasoning."""

    route: Route
    reason: str
    used_fallback: bool = False


_SQL_SIGNALS = (
    "count",
    "how many",
    "total",
    "average",
    "avg",
    "sum",
    "top ",
    "list all",
    "number of",
    "highest",
    "lowest",
    "revenue",
    "tickets",
    "orders",
    "users",
    "by status",
    "by priority",
    "per month",
)

_RAG_SIGNALS = (
    "policy",
    "guideline",
    "procedure",
    "runbook",
    "sla",
    "documentation",
    "doc",
    "explain",
    "why ",
    "how do i",
    "how does",
    "steps to",
    "troubleshoot",
    "meaning of",
)


def heuristic_route(question: str) -> RoutingDecision:
    """Deterministic keyword fallback classifier when LLM routing is unavailable/invalid."""
    lowered = question.lower()
    wants_sql = any(sig in lowered for sig in _SQL_SIGNALS)
    wants_rag = any(sig in lowered for sig in _RAG_SIGNALS)

    if wants_sql and wants_rag:
        return RoutingDecision(
            route=Route.BOTH,
            reason="Question matches both structured-query and document-policy signals.",
            used_fallback=True,
        )
    if wants_sql:
        return RoutingDecision(
            route=Route.SQL,
            reason="Question asks for structured counts/aggregations/table lookups.",
            used_fallback=True,
        )
    return RoutingDecision(
        route=Route.RAG,
        reason="Defaulted to document retrieval for unstructured/explanatory query.",
        used_fallback=True,
    )


class QueryRouter:
    """Routes each user question to SQL, RAG, or BOTH using an LLM with fallback."""

    def __init__(self, llm: LLMClient | None = None) -> None:
        self.llm = llm

    @staticmethod
    def _build_prompt(question: str, schema_summary: str) -> str:
        return (
            "Classify the user's question into exactly ONE route:\n"
            "- SQL: answerable solely from the SQLite database tables.\n"
            "- RAG: answerable solely from unstructured documents, policies, or guides.\n"
            "- BOTH: needs both database numbers/records AND document context/policy.\n\n"
            "Respond with ONLY one word: SQL, RAG, or BOTH.\n\n"
            f"Database schema:\n{schema_summary}\n\n"
            f"Question: {question.strip()}\n"
            "Route:"
        )

    def route(self, question: str, schema_summary: str = "") -> RoutingDecision:
        if self.llm is None:
            return heuristic_route(question)

        raw = self.llm.generate(self._build_prompt(question, schema_summary)).strip().upper()
        # Accept exact label or first token if the LLM adds punctuation.
        token = raw.split()[0].strip(".,:;\"'`") if raw else ""
        if token == "SQL":
            return RoutingDecision(route=Route.SQL, reason="LLM selected SQL path.")
        if token == "RAG":
            return RoutingDecision(route=Route.RAG, reason="LLM selected RAG path.")
        if token == "BOTH":
            return RoutingDecision(route=Route.BOTH, reason="LLM selected SQL + RAG paths.")
        return heuristic_route(question)
