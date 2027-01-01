"""Pure-Python cosine similarity vector store persisted to JSON.

Intentionally uses only the Python standard library — no LangChain, Chroma,
FAISS, or other vector database packages — to make retrieval mechanics explicit.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Compute cosine similarity between two equal-length vectors."""
    if len(vec_a) != len(vec_b):
        raise ValueError(
            f"Vector dimension mismatch: {len(vec_a)} != {len(vec_b)}"
        )
    if not vec_a:
        raise ValueError("Cannot compute cosine similarity on empty vectors")

    dot = 0.0
    norm_a_sq = 0.0
    norm_b_sq = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a_sq += a * a
        norm_b_sq += b * b

    denom = math.sqrt(norm_a_sq) * math.sqrt(norm_b_sq)
    if denom == 0.0:
        return 0.0
    return dot / denom


@dataclass(frozen=True)
class VectorRecord:
    """A stored document chunk paired with its embedding vector."""

    record_id: str
    text: str
    source: str
    embedding: list[float]
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class SearchResult:
    """A similarity-ranked result returned by `FromScratchVectorStore`."""

    record_id: str
    text: str
    source: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class FromScratchVectorStore:
    """Flat exact-search vector store using pure-Python cosine similarity."""

    def __init__(self, records: list[VectorRecord] | None = None) -> None:
        self._records: dict[str, VectorRecord] = {}
        self._dim: int | None = None
        if records:
            self.add_many(records)

    @property
    def dimension(self) -> int | None:
        return self._dim

    def add(self, record: VectorRecord) -> None:
        if not record.embedding:
            raise ValueError(f"Record '{record.record_id}' has an empty embedding")
        if self._dim is None:
            self._dim = len(record.embedding)
        elif len(record.embedding) != self._dim:
            raise ValueError(
                f"Expected embedding dim {self._dim}, got {len(record.embedding)}"
            )
        self._records[record.record_id] = record

    def add_many(self, records: list[VectorRecord]) -> int:
        for record in records:
            self.add(record)
        return len(records)

    def search(self, query_embedding: list[float], top_k: int = 4) -> list[SearchResult]:
        if not self._records or top_k <= 0:
            return []
        if self._dim is not None and len(query_embedding) != self._dim:
            raise ValueError(
                f"Query embedding dim {len(query_embedding)} does not match store dim {self._dim}"
            )

        scored = [
            SearchResult(
                record_id=rec.record_id,
                text=rec.text,
                source=rec.source,
                score=cosine_similarity(query_embedding, rec.embedding),
                metadata=dict(rec.metadata),
            )
            for rec in self._records.values()
        ]
        scored.sort(key=lambda r: (-r.score, r.record_id))
        return scored[:top_k]

    def __len__(self) -> int:
        return len(self._records)

    def save(self, path: str | Path) -> Path:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "dimension": self._dim,
            "records": [
                {
                    "record_id": rec.record_id,
                    "text": rec.text,
                    "source": rec.source,
                    "embedding": rec.embedding,
                    "metadata": rec.metadata,
                }
                for rec in self._records.values()
            ],
        }
        out_path.write_text(json.dumps(payload), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: str | Path) -> "FromScratchVectorStore":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        records = [
            VectorRecord(
                record_id=item["record_id"],
                text=item["text"],
                source=item["source"],
                embedding=[float(x) for x in item["embedding"]],
                metadata=dict(item.get("metadata") or {}),
            )
            for item in data.get("records", [])
        ]
        return cls(records=records)
