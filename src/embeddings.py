"""Embedding providers (Objective 2, step 3).

Primary provider: Google Gemini embeddings (multilingual, good for Tanglish
queries against English source text). Optional provider: Sentence-Transformers
for fully local, key-free experiments.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import Callable, Sequence

from src import config
from src.utils import call_with_retry, estimate_tokens

try:
    from google import genai
    from google.genai import types
except ImportError as exc:  # pragma: no cover
    genai = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]
    _GENAI_IMPORT_ERROR: Exception | None = exc
else:
    _GENAI_IMPORT_ERROR = None


class EmbeddingError(RuntimeError):
    """User-presentable embedding failure."""


ProgressCallback = Callable[[int, int], None]


def _normalise(vector: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(value) ** 2 for value in vector))
    if norm == 0:
        return [0.0] * len(vector)
    return [float(value) / norm for value in vector]


class BaseEmbedder(ABC):
    backend_name: str = "base"
    model_name: str = "base"
    dimension: int = 0

    def __init__(self) -> None:
        self.last_character_count = 0
        self.last_token_count = 0

    @abstractmethod
    def embed_documents(
        self,
        texts: Sequence[str],
        progress_callback: ProgressCallback | None = None,
    ) -> list[list[float]]:
        ...

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        ...


class GeminiEmbedder(BaseEmbedder):
    backend_name = "Gemini embeddings"

    def __init__(
        self,
        api_key: str | None,
        model: str = config.GEMINI_EMBEDDING_MODEL,
        dimension: int = config.GEMINI_EMBEDDING_DIM,
        batch_size: int = 50,
    ) -> None:
        super().__init__()
        if _GENAI_IMPORT_ERROR is not None or genai is None:
            raise EmbeddingError(
                "google-genai package install aagala. 'pip install -r requirements.txt' run pannunga."
            )
        if not api_key:
            raise EmbeddingError(
                "GEMINI_API_KEY kedaikkala. Streamlit secrets (.streamlit/secrets.toml) "
                "la GEMINI_API_KEY add pannunga."
            )
        self.model_name = model
        self.dimension = dimension
        self.batch_size = batch_size
        self._client = genai.Client(api_key=api_key)

    def _embed_batch(self, batch: list[str], task_type: str) -> list[list[float]]:
        def call():
            return self._client.models.embed_content(
                model=self.model_name,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.dimension,
                ),
            )

        try:
            response = call_with_retry(call, label="Gemini embeddings")
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError(f"Gemini embedding API call fail aachu: {exc}") from exc

        embeddings = getattr(response, "embeddings", None) or []
        if len(embeddings) != len(batch):
            raise EmbeddingError(
                f"Embedding count mismatch: expected {len(batch)}, got {len(embeddings)}."
            )

        # Google reports per-embedding token counts in ``statistics``.
        vectors: list[list[float]] = []
        for item in embeddings:
            statistics = getattr(item, "statistics", None)
            if statistics is not None:
                self.last_token_count += int(getattr(statistics, "token_count", 0) or 0)
            vectors.append(_normalise(item.values))
        return vectors

    def embed_documents(
        self,
        texts: Sequence[str],
        progress_callback: ProgressCallback | None = None,
    ) -> list[list[float]]:
        texts = [text for text in texts if text and text.strip()]
        if not texts:
            return []

        self.last_character_count = 0
        self.last_token_count = 0
        vectors: list[list[float]] = []
        total = len(texts)
        for start in range(0, total, self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            vectors.extend(self._embed_batch(batch, task_type="RETRIEVAL_DOCUMENT"))
            self.last_character_count += sum(len(text) for text in batch)
            if progress_callback:
                progress_callback(min(start + len(batch), total), total)

        # If Google did not report token counts, estimate them.
        if self.last_token_count == 0:
            self.last_token_count = estimate_tokens(" ".join(texts))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        if not text or not text.strip():
            raise EmbeddingError("Kelvi empty ah irukku.")
        vectors = self._embed_batch([text], task_type="RETRIEVAL_QUERY")
        return vectors[0]


class SentenceTransformerEmbedder(BaseEmbedder):
    backend_name = "Sentence-Transformers"

    def __init__(self, model_name: str = config.SENTENCE_TRANSFORMER_MODEL) -> None:
        super().__init__()
        self.model_name = model_name
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbeddingError(
                "sentence-transformers install aagala. Optional install: "
                "'pip install -r requirements-optional.txt'. Streamlit Cloud ku "
                "Gemini embeddings recommend pannuren."
            ) from exc

        try:
            self._model = SentenceTransformer(model_name)
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError(f"Local embedding model load aagala: {exc}") from exc
        self.dimension = int(self._model.get_sentence_embedding_dimension() or 0)

    def embed_documents(
        self,
        texts: Sequence[str],
        progress_callback: ProgressCallback | None = None,
    ) -> list[list[float]]:
        texts = [text for text in texts if text and text.strip()]
        if not texts:
            return []

        self.last_character_count = sum(len(text) for text in texts)
        self.last_token_count = estimate_tokens(" ".join(texts))

        vectors: list[list[float]] = []
        batch_size = 32
        total = len(texts)
        for start in range(0, total, batch_size):
            batch = list(texts[start : start + batch_size])
            encoded = self._model.encode(
                batch,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
            vectors.extend([list(map(float, row)) for row in encoded])
            if progress_callback:
                progress_callback(min(start + batch_size, total), total)
        return vectors

    def embed_query(self, text: str) -> list[float]:
        if not text or not text.strip():
            raise EmbeddingError("Kelvi empty ah irukku.")
        encoded = self._model.encode(
            [text],
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return list(map(float, encoded[0]))


def create_embedder(
    backend: str,
    *,
    api_key: str | None = None,
    gemini_model: str = config.GEMINI_EMBEDDING_MODEL,
    sentence_transformer_model: str = config.SENTENCE_TRANSFORMER_MODEL,
) -> BaseEmbedder:
    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder(sentence_transformer_model)
    return GeminiEmbedder(api_key=api_key, model=gemini_model)
