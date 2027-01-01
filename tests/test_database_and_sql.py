"""Integration tests for SQLite read-only execution and TextToSQLGenerator."""

import sqlite3
from pathlib import Path

import pytest

from src.text_to_sql import SQLiteDatabase, TextToSQLGenerator, clean_sql_output


class _SequenceLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls = 0

    def generate(self, prompt: str) -> str:
        idx = min(self.calls, len(self._responses) - 1)
        self.calls += 1
        return self._responses[idx]


def _seed_db(db_path: Path) -> SQLiteDatabase:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "CREATE TABLE tickets (id INTEGER PRIMARY KEY, status TEXT, priority TEXT)"
        )
        conn.executemany(
            "INSERT INTO tickets (id, status, priority) VALUES (?, ?, ?)",
            [
                (1, "OPEN", "HIGH"),
                (2, "OPEN", "LOW"),
                (3, "RESOLVED", "HIGH"),
            ],
        )
    return SQLiteDatabase(db_path)


def test_clean_sql_output_strips_fences_and_prefix():
    assert clean_sql_output("```sql\nSELECT 1\n```") == "SELECT 1"
    assert clean_sql_output("SQL: SELECT 2") == "SELECT 2"


def test_sqlite_schema_and_read_only_query(tmp_path):
    db = _seed_db(tmp_path / "app.db")
    schema = db.get_schema_summary()
    assert "CREATE TABLE tickets" in schema

    result = db.execute_read_only("SELECT status, COUNT(*) AS cnt FROM tickets GROUP BY status ORDER BY status")
    assert result.columns == ["status", "cnt"]
    assert result.rows == [
        {"status": "OPEN", "cnt": 2},
        {"status": "RESOLVED", "cnt": 1},
    ]
    assert "| OPEN | 2 |" in result.to_markdown_table()


def test_text_to_sql_retries_after_unsafe_sql(tmp_path):
    db = _seed_db(tmp_path / "app.db")
    llm = _SequenceLLM(
        [
            "DELETE FROM tickets WHERE id = 1",
            "```sql\nSELECT COUNT(*) AS open_count FROM tickets WHERE status = 'OPEN'\n```",
        ]
    )
    gen = TextToSQLGenerator(llm=llm, database=db, max_rows=10, max_retries=2)
    out = gen.run("How many open tickets are there?")

    assert out.attempts == 2
    assert llm.calls == 2
    assert out.result.rows == [{"open_count": 2}]


def test_text_to_sql_fails_after_exhausting_retries(tmp_path):
    db = _seed_db(tmp_path / "app.db")
    llm = _SequenceLLM(["DROP TABLE tickets", "DROP TABLE tickets"])
    gen = TextToSQLGenerator(llm=llm, database=db, max_rows=10, max_retries=1)

    with pytest.raises(RuntimeError, match="failed after 2 attempt"):
        gen.run("Delete everything")
