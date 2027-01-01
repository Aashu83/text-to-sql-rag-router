"""High-level retriever wrapping `EmbeddingClient` and `FromScratchVectorStore`."""

from __future__ import annotations

from pathlib import Path

from src.llm import EmbeddingClient

from .chunker import chunk_text
from .vector_store import FromScratchVectorStore, SearchResult, VectorRecord


class DocumentRetriever:
    """Indexes documents and runs from-scratch cosine similarity retrieval."""

    def __init__(
        self,
        embedder: EmbeddingClient,
        store: FromScratchVectorStore | None = None,
    ) -> None:
        self.embedder = embedder
        self.store = store if store is not None else FromScratchVectorStore()

    def index_texts(
        self,
        items: list[tuple[str, str]],
        chunk_words: int = 120,
        overlap_words: int = 25,
    ) -> int:
        """Chunk `(source, text)` pairs, embed them, and upsert into the vector store."""
        chunks = []
        for source, text in items:
            chunks.extend(
                chunk_text(
                    text,
                    source=source,
                    chunk_words=chunk_words,
                    overlap_words=overlap_words,
                )
            )
        if not chunks:
            return 0

        embeddings = self.embedder.embed([c.text for c in chunks])
        records = [
            VectorRecord(
                record_id=chunk.chunk_id,
                text=chunk.text,
                source=chunk.source,
                embedding=vec,
                metadata={"chunk_index": chunk.chunk_index, **chunk.metadata},
            )
            for chunk, vec in zip(chunks, embeddings)
        ]
        return self.store.add_many(records)

    def index_directory(self, directory: str | Path) -> int:
        root = Path(directory)
        if not root.is_dir():
            raise NotADirectoryError(f"Not a directory: {root}")
        items: list[tuple[str, str]] = []
        for path in sorted(root.rglob("*")):
            if path.is_file() and path.suffix.lower() in {".txt", ".md"}:
                items.append((path.as_posix(), path.read_text(encoding="utf-8")))
        return self.index_texts(items)

    def retrieve(self, query: str, top_k: int = 4) -> list[SearchResult]:
        if not query.strip() or len(self.store) == 0 or top_k <= 0:
            return []
        [query_embedding] = self.embedder.embed([query])
        return self.store.search(query_embedding, top_k=top_k)
