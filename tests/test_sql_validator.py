"""Adversarial unit tests for read-only SQL validation."""

import pytest

from src.text_to_sql import SQLValidationError, validate_read_only_sql


def test_allows_select_and_adds_limit():
    out = validate_read_only_sql("SELECT id, title FROM tickets;", max_rows=25)
    assert out == "SELECT id, title FROM tickets LIMIT 25"


def test_preserves_existing_limit():
    out = validate_read_only_sql("SELECT id FROM tickets LIMIT 5", max_rows=50)
    assert out == "SELECT id FROM tickets LIMIT 5"


def test_allows_cte_and_forbidden_words_inside_string_literal():
    sql = (
        "WITH open_tickets AS (SELECT id, title FROM tickets WHERE title != 'DROP TABLE') "
        "SELECT id, title FROM open_tickets"
    )
    out = validate_read_only_sql(sql, max_rows=10)
    assert out.endswith("LIMIT 10")


@pytest.mark.parametrize(
    "unsafe_sql",
    [
        "",
        "   ",
        "DROP TABLE tickets",
        "DELETE FROM tickets WHERE id = 1",
        "INSERT INTO tickets (title) VALUES ('x')",
        "UPDATE tickets SET status = 'CLOSED'",
        "ALTER TABLE tickets ADD COLUMN foo TEXT",
        "CREATE TABLE evil (id INT)",
        "PRAGMA table_info(tickets)",
        "ATTACH DATABASE 'other.db' AS other",
        "SELECT * FROM tickets; DROP TABLE tickets;",
        "WITH cte AS (SELECT 1) DELETE FROM tickets",
        "/* stealth */ DELETE FROM tickets",
        "-- comment\nDROP TABLE tickets",
        "SELECT 'unterminated",
        "/* unterminated comment SELECT 1",
    ],
)
def test_rejects_unsafe_or_malformed_sql(unsafe_sql):
    with pytest.raises(SQLValidationError):
        validate_read_only_sql(unsafe_sql, max_rows=50)
