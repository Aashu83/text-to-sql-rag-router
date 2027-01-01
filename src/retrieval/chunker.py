"""Lightweight sliding-window text chunker written from scratch."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TextChunk:
    """A document slice with source metadata."""

    chunk_id: str
    text: str
    source: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)


def chunk_text(
    text: str,
    source: str,
    chunk_words: int = 120,
    overlap_words: int = 25,
    metadata: dict[str, Any] | None = None,
) -> list[TextChunk]:
    """Split text into overlapping word windows without external libraries."""
    if chunk_words <= 0:
        raise ValueError("chunk_words must be positive")
    if overlap_words < 0 or overlap_words >= chunk_words:
        raise ValueError("overlap_words must be >= 0 and < chunk_words")

    words = text.split()
    if not words:
        return []

    step = chunk_words - overlap_words
    base_meta = dict(metadata or {})
    source_hash = hashlib.sha256(source.encode("utf-8")).hexdigest()[:8]

    chunks: list[TextChunk] = []
    for idx, start in enumerate(range(0, len(words), step)):
        piece = " ".join(words[start : start + chunk_words])
        digest = hashlib.sha256(f"{source}|{idx}|{piece}".encode("utf-8")).hexdigest()[:10]
        chunks.append(
            TextChunk(
                chunk_id=f"{source_hash}-c{idx}-{digest}",
                text=piece,
                source=source,
                chunk_index=idx,
                metadata=dict(base_meta),
            )
        )
        if start + chunk_words >= len(words):
            break
    return chunks
