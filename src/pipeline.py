"""End-to-end RAG pipeline builder (Objective 4).

    PDF -> pages -> chunks -> embeddings -> vector DB -> retriever + LLM engine
"""

from __future__ import annotations

from dataclasses import dataclass

from src import config
from src.document_processor import ProcessedDocument, process_pdf
from src.embeddings import BaseEmbedder, ProgressCallback, create_embedder
from src.rag_engine import RAGEngine
from src.utils import estimate_tokens
from src.vector_store import VectorStore, build_vector_store


@dataclass
class Pipeline:
    document: ProcessedDocument
    embedder: BaseEmbedder
    store: VectorStore
    engine: RAGEngine
    embedding_tokens: int

    @property
    def chunk_count(self) -> int:
        return self.document.chunk_count


def build_pipeline(
    pdf_bytes: bytes,
    filename: str,
    *,
    api_key: str | None,
    embedding_backend: str = config.DEFAULT_EMBEDDING_BACKEND,
    chat_model: str = config.DEFAULT_CHAT_MODEL,
    embedding_progress: ProgressCallback | None = None,
    prefer_chroma: bool = True,
) -> Pipeline:
    """Run every indexing step for one uploaded PDF."""
    # Step 1 & 2: read the PDF and create 500/50 overlapping chunks.
    document = process_pdf(pdf_bytes, filename)

    # Step 3: prepare the embedding model.
    embedder = create_embedder(embedding_backend, api_key=api_key)

    # Step 4: prepare the in-memory vector database.
    short_backend = "st" if embedding_backend == "sentence-transformers" else "gem"
    collection_name = f"schemes_{document.sha256[:16]}_{short_backend}"
    store = build_vector_store([], [], collection_name, prefer_chroma=prefer_chroma)

    # The engine is created before the expensive embedding call so a missing
    # API key fails fast with a clear message.
    engine = RAGEngine(
        model=chat_model,
        embedder=embedder,
        store=store,
        api_key=api_key,
        document_chunks=document.chunks,
    )

    # Step 5: embeddings for every chunk.
    texts = [chunk.text for chunk in document.chunks]
    embeddings = embedder.embed_documents(texts, progress_callback=embedding_progress)
    if len(embeddings) != len(document.chunks):
        raise RuntimeError(
            f"Embedding count mismatch: {len(embeddings)} vectors for {len(document.chunks)} chunks."
        )

    # Step 6: store vectors with page metadata.
    store.add(document.chunks, embeddings)

    embedding_tokens = embedder.last_token_count or estimate_tokens(" ".join(texts))
    return Pipeline(
        document=document,
        embedder=embedder,
        store=store,
        engine=engine,
        embedding_tokens=int(embedding_tokens),
    )
