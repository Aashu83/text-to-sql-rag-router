"""Unit tests for the from-scratch cosine vector store and chunker."""

import math

import pytest

from src.retrieval import FromScratchVectorStore, VectorRecord, chunk_text, cosine_similarity


def test_cosine_similarity_properties():
    assert math.isclose(cosine_similarity([1.0, 0.0], [1.0, 0.0]), 1.0)
    assert math.isclose(cosine_similarity([1.0, 0.0], [0.0, 1.0]), 0.0)
    assert math.isclose(cosine_similarity([1.0, 0.0], [-1.0, 0.0]), -1.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0

    with pytest.raises(ValueError):
        cosine_similarity([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        cosine_similarity([], [])


def test_vector_store_search_and_dimension_check():
    store = FromScratchVectorStore(
        [
            VectorRecord("r1", "sla policy doc", "sla.md", [1.0, 0.0, 0.0]),
            VectorRecord("r2", "billing refund doc", "billing.md", [0.0, 1.0, 0.0]),
            VectorRecord("r3", "mixed doc", "mixed.md", [0.8, 0.6, 0.0]),
        ]
    )

    hits = store.search([1.0, 0.1, 0.0], top_k=2)
    assert [h.record_id for h in hits] == ["r1", "r3"]
    assert hits[0].score > hits[1].score

    with pytest.raises(ValueError):
        store.add(VectorRecord("bad", "wrong dim", "x.md", [1.0, 0.0]))
    with pytest.raises(ValueError):
        store.search([1.0, 0.0], top_k=1)


def test_vector_store_json_persistence_roundtrip(tmp_path):
    store = FromScratchVectorStore(
        [VectorRecord("r1", "escalation runbook", "ops.md", [0.6, 0.8], {"team": "sre"})]
    )
    path = tmp_path / "vector_store.json"
    store.save(path)

    loaded = FromScratchVectorStore.load(path)
    assert len(loaded) == 1
    assert loaded.dimension == 2
    hits = loaded.search([0.6, 0.8], top_k=1)
    assert hits[0].source == "ops.md"
    assert hits[0].metadata["team"] == "sre"
    assert math.isclose(hits[0].score, 1.0, rel_tol=1e-9)


def test_chunk_text_overlap_and_validation():
    text = " ".join(f"tok{i}" for i in range(12))
    chunks = chunk_text(text, source="guide.md", chunk_words=5, overlap_words=2)
    assert len(chunks) == 4
    assert "tok3 tok4" in chunks[0].text
    assert "tok3 tok4" in chunks[1].text

    with pytest.raises(ValueError):
        chunk_text(text, source="guide.md", chunk_words=5, overlap_words=5)
