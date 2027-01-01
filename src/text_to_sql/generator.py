"""Natural-language-to-SQLite generator with validation and retry loop."""

from __future__ import annotations

import re
from dataclasses import dataclass

from src.llm import LLMClient

from .database import SQLQueryResult, SQLiteDatabase
from .validator import SQLValidationError

_CODE_FENCE_RE = re.compile(r"```(?:sql)?\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)


def clean_sql_output(raw_output: str) -> str:
    """Strip markdown fences or leading 'SQL:' prefixes from LLM output."""
    text = raw_output.strip()
    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        text = fence_match.group(1).strip()
    if text.upper().startswith("SQL:"):
        text = text[4:].strip()
    return text


@dataclass(frozen=True)
class SQLGenerationResult:
    """Result of generating, validating, and executing a read-only SQL query."""

    question: str
    sql: str
    result: SQLQueryResult
    attempts: int


class TextToSQLGenerator:
    """Converts natural language questions into validated read-only SQLite queries."""

    def __init__(
        self,
        llm: LLMClient,
        database: SQLiteDatabase,
        max_rows: int = 50,
        max_retries: int = 2,
    ) -> None:
        self.llm = llm
        self.database = database
        self.max_rows = max_rows
        self.max_retries = max(0, max_retries)

    def _build_prompt(
        self,
        question: str,
        schema: str,
        previous_sql: str | None = None,
        error_message: str | None = None,
    ) -> str:
        base = (
            "You are a SQLite expert. Convert the user's question into ONE read-only SQLite query.\n"
            "Rules:\n"
            "- Output ONLY the SQL query (no explanation, no markdown).\n"
            "- Use only SELECT or WITH ... SELECT.\n"
            "- Never use INSERT, UPDATE, DELETE, DROP, ALTER, PRAGMA, or ATTACH.\n"
            f"- Limit results to at most {self.max_rows} rows.\n\n"
            f"Schema:\n{schema}\n\n"
            f"Question: {question.strip()}\n"
        )
        if previous_sql and error_message:
            base += (
                f"\nPrevious attempt failed validation/execution:\n{previous_sql}\n"
                f"Error: {error_message}\n"
                "Provide a corrected read-only SQLite query:\n"
            )
        return base

    def run(self, question: str) -> SQLGenerationResult:
        schema = self.database.get_schema_summary()
        previous_sql: str | None = None
        last_error: str | None = None

        total_attempts = self.max_retries + 1
        for attempt in range(1, total_attempts + 1):
            prompt = self._build_prompt(question, schema, previous_sql, last_error)
            raw_sql = self.llm.generate(prompt)
            candidate_sql = clean_sql_output(raw_sql)
            try:
                query_result = self.database.execute_read_only(
                    candidate_sql, max_rows=self.max_rows
                )
                return SQLGenerationResult(
                    question=question,
                    sql=query_result.sql,
                    result=query_result,
                    attempts=attempt,
                )
            except (SQLValidationError, Exception) as exc:
                previous_sql = candidate_sql
                last_error = str(exc)
                if attempt == total_attempts:
                    raise RuntimeError(
                        f"Text-to-SQL failed after {attempt} attempt(s): {last_error}"
                    ) from exc

        raise RuntimeError("Text-to-SQL exited unexpectedly.")  # pragma: no cover
