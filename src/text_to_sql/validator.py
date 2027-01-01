"""Strict read-only SQL validation for LLM-generated SQLite queries."""

from __future__ import annotations

import re

# Keywords that mutate state, alter schema, access external DBs, or alter engine settings.
_FORBIDDEN_KEYWORDS = frozenset(
    {
        "INSERT",
        "UPDATE",
        "DELETE",
        "DROP",
        "ALTER",
        "CREATE",
        "REPLACE",
        "TRUNCATE",
        "ATTACH",
        "DETACH",
        "PRAGMA",
        "VACUUM",
        "REINDEX",
        "BEGIN",
        "COMMIT",
        "ROLLBACK",
        "SAVEPOINT",
        "RELEASE",
        "GRANT",
        "REVOKE",
        "ANALYZE",
    }
)

_ALLOWED_START_KEYWORDS = frozenset({"SELECT", "WITH"})
_LIMIT_RE = re.compile(r"\bLIMIT\s+\d+", re.IGNORECASE)
_FIRST_WORD_RE = re.compile(r"^\s*([A-Za-z]+)")
_WORD_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")


class SQLValidationError(ValueError):
    """Raised when generated SQL violates read-only safety rules."""


def _strip_comments_and_literals(sql: str) -> str:
    """Replace SQL comments and string literals with whitespace for safe token scanning.

    Preserves quotes/structure enough to detect stacked statements (`;`) and
    keyword smuggling hidden inside comments.
    """
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""

        # Line comment: -- ... \n
        if ch == "-" and nxt == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            out.append(" ")
            continue

        # Block comment: /* ... */
        if ch == "/" and nxt == "*":
            end = sql.find("*/", i + 2)
            if end == -1:
                raise SQLValidationError("Unterminated block comment in SQL query.")
            i = end + 2
            out.append(" ")
            continue

        # Single-quoted string literal ('...' with '' escapes)
        if ch == "'":
            i += 1
            closed = False
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                raise SQLValidationError("Unterminated string literal in SQL query.")
            out.append("''")
            continue

        out.append(ch)
        i += 1

    return "".join(out)


def validate_read_only_sql(sql: str, max_rows: int = 50) -> str:
    """Validate that `sql` is a single read-only SELECT/WITH query and enforce LIMIT.

    Returns the sanitized SQL string ready for execution in SQLite read-only mode.
    Raises `SQLValidationError` for unsafe, empty, malformed, or multi-statement SQL.
    """
    if not sql or not sql.strip():
        raise SQLValidationError("SQL query is empty.")
    if max_rows <= 0:
        raise SQLValidationError("max_rows must be positive.")

    raw = sql.strip()
    # Allow a single optional trailing semicolon only.
    stripped_trailing = raw[:-1].strip() if raw.endswith(";") else raw
    sanitized = _strip_comments_and_literals(stripped_trailing).strip()

    if not sanitized:
        raise SQLValidationError("SQL query contains no executable statement.")

    if ";" in sanitized:
        raise SQLValidationError("Multiple SQL statements are not allowed.")

    first_match = _FIRST_WORD_RE.match(sanitized)
    if not first_match:
        raise SQLValidationError("SQL query must start with SELECT or WITH.")

    start_kw = first_match.group(1).upper()
    if start_kw not in _ALLOWED_START_KEYWORDS:
        raise SQLValidationError(
            f"Only SELECT/WITH read-only queries are allowed; got '{start_kw}'."
        )

    for word_match in _WORD_RE.finditer(sanitized):
        keyword = word_match.group(1).upper()
        if keyword in _FORBIDDEN_KEYWORDS:
            raise SQLValidationError(f"Forbidden SQL keyword detected: '{keyword}'.")

    # Apply a safety row cap when the query does not already declare a LIMIT.
    final_sql = stripped_trailing
    if not _LIMIT_RE.search(sanitized):
        final_sql = f"{final_sql} LIMIT {max_rows}"

    return final_sql
