"""Environment-backed configuration for text-to-sql-rag-router."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return int(raw)


@dataclass(frozen=True)
class Settings:
    """Runtime settings for SQLite, vector store, and Gemini API."""

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    gemini_embedding_model: str = "text-embedding-004"

    sqlite_db_path: Path = Path("./data/app.db")
    vector_store_path: Path = Path("./data/vector_store.json")

    rag_top_k: int = 4
    sql_max_rows: int = 50
    sql_max_retries: int = 2

    @classmethod
    def from_env(cls, env_file: str | Path | None = None) -> "Settings":
        if load_dotenv is not None:
            load_dotenv(dotenv_path=env_file, override=False)
        return cls(
            gemini_api_key=os.getenv("GEMINI_API_KEY", ""),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            gemini_embedding_model=os.getenv("GEMINI_EMBEDDING_MODEL", "text-embedding-004"),
            sqlite_db_path=Path(os.getenv("SQLITE_DB_PATH", "./data/app.db")),
            vector_store_path=Path(os.getenv("VECTOR_STORE_PATH", "./data/vector_store.json")),
            rag_top_k=_env_int("RAG_TOP_K", 4),
            sql_max_rows=_env_int("SQL_MAX_ROWS", 50),
            sql_max_retries=_env_int("SQL_MAX_RETRIES", 2),
        )
