"""In-memory vector databases (Objective 2, step 4).

ChromaDB is the primary store (cosine space, ephemeral/in-memory client).
A tiny NumPy cosine store is used automatically if ChromaDB cannot start, so
the app never dies because of a vector-DB import problem.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np

from src.document_processor import Chunk

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    page: int
    chunk_index: int
    score: float  # cosine similarity in [-1, 1]; higher is better


class VectorStore(Protocol):
    backend_name: str

    def add(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None: ...

    def search(self, query_embedding: Sequence[float], top_k: int) -> list[RetrievedChunk]: ...

    def count(self) -> int: ...


class NumpyVectorStore:
    """Fallback store: exact cosine search over a normalised NumPy matrix."""

    backend_name = "NumPy (in-memory fallback)"

    def __init__(self) -> None:
        self._matrix: np.ndarray | None = None
        self._chunks: list[Chunk] = []

    def add(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return
        vectors = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        vectors = vectors / norms
        self._matrix = vectors if self._matrix is None else np.vstack([self._matrix, vectors])
        self._chunks.extend(chunks)

    def search(self, query_embedding: Sequence[float], top_k: int) -> list[RetrievedChunk]:
        if self._matrix is None or not self._chunks or top_k <= 0:
            return []
        query = np.asarray(query_embedding, dtype=np.float32)
        norm = float(np.linalg.norm(query))
        if norm == 0:
            return []
        similarities = self._matrix @ (query / norm)
        k = min(int(top_k), len(self._chunks))
        order = np.argsort(-similarities)[:k]
        results: list[RetrievedChunk] = []
        for index in order:
            chunk = self._chunks[int(index)]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    text=chunk.text,
                    page=chunk.page,
                    chunk_index=chunk.chunk_index,
                    score=float(similarities[int(index)]),
                )
            )
        return results

    def count(self) -> int:
        return len(self._chunks)


class ChromaVectorStore:
    """Ephemeral ChromaDB collection configured for cosine similarity."""

    backend_name = "ChromaDB (in-memory)"

    def __init__(self, collection_name: str) -> None:
        import chromadb
        from chromadb.config import Settings

        self._client = chromadb.EphemeralClient(
            settings=Settings(anonymized_telemetry=False, allow_reset=True)
        )
        try:
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                configuration={"hnsw": {"space": "cosine"}},
                embedding_function=None,
            )
        except TypeError:
            # Older ChromaDB releases configure the distance via metadata.
            self._collection = self._client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
                embedding_function=None,
            )

    def add(self, chunks: Sequence[Chunk], embeddings: Sequence[Sequence[float]]) -> None:
        if len(chunks) != len(embeddings):
            raise ValueError("chunks and embeddings must have the same length")
        if not chunks:
            return
        batch_size = 1000
        for start in range(0, len(chunks), batch_size):
            chunk_batch = list(chunks[start : start + batch_size])
            vector_batch = [list(map(float, v)) for v in embeddings[start : start + batch_size]]
            self._collection.add(
                ids=[chunk.chunk_id for chunk in chunk_batch],
                documents=[chunk.text for chunk in chunk_batch],
                metadatas=[
                    {"page": int(chunk.page), "chunk_index": int(chunk.chunk_index)}
                    for chunk in chunk_batch
                ],
                embeddings=vector_batch,
            )

    def search(self, query_embedding: Sequence[float], top_k: int) -> list[RetrievedChunk]:
        total = self.count()
        if total == 0 or top_k <= 0:
            return []
        n_results = min(int(top_k), total)
        try:
            result = self._collection.query(
                query_embeddings=[list(map(float, query_embedding))],
                n_results=n_results,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Chroma query failed: %s", exc)
            return []

        ids = (result.get("ids") or [[]])[0]
        documents = (result.get("documents") or [[]])[0]
        metadatas = (result.get("metadatas") or [[]])[0]
        distances = (result.get("distances") or [[]])[0]

        retrieved: list[RetrievedChunk] = []
        for chunk_id, text, metadata, distance in zip(ids, documents, metadatas, distances):
            metadata = metadata or {}
            # Chroma cosine "distance" = 1 - cosine similarity.
            score = float(1.0 - float(distance))
            retrieved.append(
                RetrievedChunk(
                    chunk_id=str(chunk_id),
                    text=str(text or ""),
                    page=int(metadata.get("page", 0)),
                    chunk_index=int(metadata.get("chunk_index", 0)),
                    score=max(-1.0, min(1.0, score)),
                )
            )
        retrieved.sort(key=lambda item: item.score, reverse=True)
        return retrieved

    def count(self) -> int:
        return int(self._collection.count())


def create_vector_store(collection_name: str, *, prefer_chroma: bool = True) -> VectorStore:
    if prefer_chroma:
        try:
            return ChromaVectorStore(collection_name)
        except Exception as exc:  # noqa: BLE001
            logger.warning("ChromaDB unavailable (%s); using NumPy fallback.", exc)
    return NumpyVectorStore()


def build_vector_store(
    chunks: Sequence[Chunk],
    embeddings: Sequence[Sequence[float]],
    collection_name: str,
    *,
    prefer_chroma: bool = True,
) -> VectorStore:
    store = create_vector_store(collection_name, prefer_chroma=prefer_chroma)
    store.add(chunks, embeddings)
    return store
