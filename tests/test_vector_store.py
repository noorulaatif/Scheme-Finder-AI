"""Tests for the in-memory vector stores used by the retriever."""

from __future__ import annotations

import uuid

import pytest

from src.document_processor import Chunk
from src.vector_store import (
    ChromaVectorStore,
    NumpyVectorStore,
    build_vector_store,
    create_vector_store,
)


def make_chunks() -> list[Chunk]:
    return [
        Chunk(chunk_id="a", text="housing scheme text", page=3, chunk_index=0, char_start=0, char_end=10),
        Chunk(chunk_id="b", text="scholarship scheme text", page=7, chunk_index=1, char_start=0, char_end=10),
        Chunk(chunk_id="c", text="health insurance text", page=9, chunk_index=2, char_start=0, char_end=10),
    ]


VECTORS = [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0]]


def test_numpy_store_returns_best_matches_with_page_numbers() -> None:
    store = NumpyVectorStore()
    store.add(make_chunks(), VECTORS)

    assert store.count() == 3
    results = store.search([1.0, 0.0, 0.0], top_k=2)

    assert [result.chunk_id for result in results] == ["a", "b"]
    assert [result.page for result in results] == [3, 7]
    assert results[0].score == pytest.approx(1.0)
    assert results[1].score == pytest.approx(0.9 / (0.9**2 + 0.1**2) ** 0.5, rel=1e-4)
    assert results[0].score > results[1].score


def test_numpy_store_edge_cases() -> None:
    store = NumpyVectorStore()
    assert store.search([1.0, 0.0, 0.0], top_k=3) == []
    assert store.count() == 0

    store.add(make_chunks()[:1], VECTORS[:1])
    assert len(store.search([1.0, 0.0, 0.0], top_k=5)) == 1  # k > count is clamped
    assert store.search([0.0, 0.0, 0.0], top_k=3) == []  # zero query is safe


def test_numpy_store_rejects_mismatched_lengths() -> None:
    store = NumpyVectorStore()
    with pytest.raises(ValueError):
        store.add(make_chunks(), VECTORS[:1])


def test_chroma_store_cosine_search_roundtrip() -> None:
    pytest.importorskip("chromadb")
    name = f"test_schemes_{uuid.uuid4().hex[:12]}"
    try:
        store = ChromaVectorStore(name)
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"ChromaDB cannot start here: {exc}")

    store.add(make_chunks(), VECTORS)
    assert store.count() == 3

    results = store.search([1.0, 0.0, 0.0], top_k=2)
    assert [result.chunk_id for result in results] == ["a", "b"]
    assert results[0].page == 3
    assert results[0].score == pytest.approx(1.0, abs=1e-5)
    assert results[1].score == pytest.approx(0.994, abs=0.01)
    assert results[0].text == "housing scheme text"


def test_factory_falls_back_to_numpy_when_requested() -> None:
    store = create_vector_store("unused_name", prefer_chroma=False)
    assert isinstance(store, NumpyVectorStore)

    built = build_vector_store(make_chunks(), VECTORS, "unused_name", prefer_chroma=False)
    assert built.count() == 3
