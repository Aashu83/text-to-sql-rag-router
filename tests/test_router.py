"""Unit tests for query routing."""

from src.router import QueryRouter, Route, heuristic_route


class _FixedLLM:
    def __init__(self, output: str) -> None:
        self.output = output

    def generate(self, prompt: str) -> str:
        return self.output


def test_llm_router_parses_all_three_routes():
    assert QueryRouter(_FixedLLM("SQL")).route("q").route == Route.SQL
    assert QueryRouter(_FixedLLM("rag.")).route("q").route == Route.RAG
    assert QueryRouter(_FixedLLM("BOTH")).route("q").route == Route.BOTH


def test_llm_router_falls_back_on_unexpected_output():
    decision = QueryRouter(_FixedLLM("not sure maybe database")).route(
        "How many open tickets are there?"
    )
    assert decision.route == Route.SQL
    assert decision.used_fallback is True


def test_heuristic_router_classifies_sql_rag_and_both():
    assert heuristic_route("How many tickets are open by status?").route == Route.SQL
    assert heuristic_route("Explain our SLA escalation policy").route == Route.RAG
    assert (
        heuristic_route("How many high priority tickets violate our SLA policy?").route
        == Route.BOTH
    )
