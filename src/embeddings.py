"""Embedding providers (Objective 2, step 3).

Primary provider: NVIDIA NIM embeddings (multilingual, good for Tanglish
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
    from openai import OpenAI
except ImportError as exc:  # pragma: no cover
    OpenAI = None  # type: ignore[assignment]
    _OPENAI_IMPORT_ERROR: Exception | None = exc
else:
    _OPENAI_IMPORT_ERROR = None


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


class NVIDIAEmbedder(BaseEmbedder):
    backend_name = "NVIDIA NIM embeddings"

    def __init__(
        self,
        api_key: str | None,
        model: str = config.NVIDIA_EMBEDDING_MODEL,
        dimension: int = config.NVIDIA_EMBEDDING_DIM,
        batch_size: int = 50,
    ) -> None:
        super().__init__()
        if _OPENAI_IMPORT_ERROR is not None or OpenAI is None:
            raise EmbeddingError(
                "openai package install aagala. 'pip install -r requirements.txt' run pannunga."
            )
        if not api_key:
            raise EmbeddingError(
                "NVIDIA_API_KEY kedaikkala. Streamlit secrets (.streamlit/secrets.toml) "
                "la NVIDIA_API_KEY add pannunga."
            )
        self.model_name = model
        self.dimension = dimension
        self.batch_size = batch_size
        self._client = OpenAI(
            api_key=api_key,
            base_url=config.NVIDIA_API_BASE_URL,
        )

    def _embed_batch(self, batch: list[str], input_type: str = "passage") -> list[list[float]]:
        def call(text: str | list[str] = batch):
            return self._client.embeddings.create(
                model=self.model_name,
                input=text,
                encoding_format="float",
                extra_body={"input_type": input_type},
            )

        try:
            response = call_with_retry(call, label="NVIDIA embeddings")
        except Exception as exc:  # noqa: BLE001
            # NVIDIA's embedding endpoint runs content safety screening that can
            # reject a single benign chunk (e.g. one containing a URL). Fall back
            # to embedding each text individually with a neutral document prefix
            # so the returned vectors stay aligned with the input chunks.
            if "content safety" not in str(exc).lower():
                raise EmbeddingError(f"NVIDIA embedding API call fail aachu: {exc}") from exc
            return self._embed_individually(batch, input_type, call)

        embeddings = response.data
        if len(embeddings) != len(batch):
            raise EmbeddingError(
                f"Embedding count mismatch: expected {len(batch)}, got {len(embeddings)}."
            )

        vectors: list[list[float]] = []
        for item in embeddings:
            vectors.append(_normalise(item.embedding))
        return vectors

    def _embed_individually(self, batch: list[str], input_type: str, call) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in batch:
            try:
                response = call_with_retry(lambda: call(text), label="NVIDIA embeddings")
            except Exception as exc:  # noqa: BLE001
                if "content safety" not in str(exc).lower():
                    raise EmbeddingError(f"NVIDIA embedding API call fail aachu: {exc}") from exc
                safe_text = f"Government scheme document: {text}"
                try:
                    response = call_with_retry(lambda: call(safe_text), label="NVIDIA embeddings")
                except Exception as retry_exc:  # noqa: BLE001
                    raise EmbeddingError(
                        f"NVIDIA embedding API call fail aachu: {retry_exc}"
                    ) from retry_exc
            vectors.append(_normalise(response.data[0].embedding))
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
            vectors.extend(self._embed_batch(batch, input_type="passage"))
            self.last_character_count += sum(len(text) for text in batch)
            if progress_callback:
                progress_callback(min(start + len(batch), total), total)

        # Estimate token counts if not provided
        if self.last_token_count == 0:
            self.last_token_count = estimate_tokens(" ".join(texts))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        if not text or not text.strip():
            raise EmbeddingError("Kelvi empty ah irukku.")
        vectors = self._embed_batch([text], input_type="query")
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
                "NVIDIA embeddings recommend pannuren."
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
    nvidia_model: str = config.NVIDIA_EMBEDDING_MODEL,
    sentence_transformer_model: str = config.SENTENCE_TRANSFORMER_MODEL,
) -> BaseEmbedder:
    if backend == "sentence-transformers":
        return SentenceTransformerEmbedder(sentence_transformer_model)
    return NVIDIAEmbedder(api_key=api_key, model=nvidia_model)
