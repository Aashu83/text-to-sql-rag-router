"""SQLite wrapper providing schema introspection and read-only query execution."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .validator import validate_read_only_sql


@dataclass(frozen=True)
class SQLQueryResult:
    """Validated SQL statement paired with its returned rows."""

    sql: str
    columns: list[str]
    rows: list[dict[str, Any]]

    def to_markdown_table(self) -> str:
        if not self.columns:
            return "(no columns)"
        if not self.rows:
            return f"Columns: {', '.join(self.columns)}\n(0 rows)"
        header = "| " + " | ".join(self.columns) + " |"
        sep = "| " + " | ".join("---" for _ in self.columns) + " |"
        body = [
            "| " + " | ".join(str(row.get(col, "")) for col in self.columns) + " |"
            for row in self.rows
        ]
        return "\n".join([header, sep, *body])


class SQLiteDatabase:
    """Safe SQLite gateway that opens generated queries in read-only URI mode."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def _connect_readonly(self) -> sqlite3.Connection:
        if not self.db_path.exists():
            raise FileNotFoundError(f"SQLite database not found: {self.db_path}")
        # Read-only URI mode provides defense-in-depth beneath SQL validation.
        uri = f"{self.db_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON;")
        return conn

    def get_schema_summary(self) -> str:
        """Return CREATE TABLE statements for all non-internal SQLite tables."""
        with self._connect_readonly() as conn:
            rows = conn.execute(
                "SELECT name, sql FROM sqlite_master "
                "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
                "ORDER BY name"
            ).fetchall()
        if not rows:
            return "(empty database)"
        return "\n\n".join(row["sql"] for row in rows if row["sql"])

    def execute_read_only(self, sql: str, max_rows: int = 50) -> SQLQueryResult:
        """Validate SQL as read-only and execute against a read-only SQLite connection."""
        safe_sql = validate_read_only_sql(sql, max_rows=max_rows)
        with self._connect_readonly() as conn:
            cursor = conn.execute(safe_sql)
            columns = [desc[0] for desc in (cursor.description or ())]
            fetched = cursor.fetchmany(max_rows)
            rows = [dict(zip(columns, tuple(row))) for row in fetched]
        return SQLQueryResult(sql=safe_sql, columns=columns, rows=rows)
