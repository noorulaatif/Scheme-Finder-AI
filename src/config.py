"""Central configuration for the AI Government Scheme Finder.

Everything that is likely to change (models, prices, chunk sizes) lives here so
the rest of the code stays free of magic numbers.
"""

from __future__ import annotations

import os

try:  # Optional: lets local development use a plain .env file.
    from dotenv import load_dotenv

    load_dotenv()
except Exception:  # pragma: no cover - dotenv is optional at runtime
    pass

APP_NAME = "Scheme Finder AI"
APP_TAGLINE = "India + Tamil Nadu Government Schemes Expert"
APP_VERSION = "2.0.0"

# ---------------------------------------------------------------------------
# NVIDIA NIM API Configuration
# ---------------------------------------------------------------------------
NVIDIA_API_BASE_URL = "https://integrate.api.nvidia.com/v1"

# ---------------------------------------------------------------------------
# Single-PDF lock: Scheme Finder AI answers from this one file only.
# ---------------------------------------------------------------------------
ALLOWED_PDF_FILENAME = "ALL_SCHEMES_FINAL.pdf"
ALLOWED_PDF_SCHEME_COUNT = 80
CENTRAL_SCHEME_COUNT = 60
TAMIL_NADU_SCHEME_COUNT = 20
PROFILE_SUGGESTION_COUNT = 3
# Profile matching looks at a wider candidate pool and always retrieves at
# least this many anchor chunks so the best 3 schemes are not crowded out by
# the PDF's duplicate English/Tanglish copies.
PROFILE_MIN_TOP_K = 5

# ---------------------------------------------------------------------------
# The exact fallback sentence required by Objective 1. Never paraphrase it.
# ---------------------------------------------------------------------------
FALLBACK_ANSWER = "Indha thagaval document la illa"

# Language modes: "tanglish" = Tamil written in Roman letters; "english" = English only.
TANGLISH_LANGUAGE = "tanglish"
ENGLISH_LANGUAGE = "english"
RESPONSE_LANGUAGES = (TANGLISH_LANGUAGE, ENGLISH_LANGUAGE)
DEFAULT_RESPONSE_LANGUAGE = TANGLISH_LANGUAGE

# ---------------------------------------------------------------------------
# Document processing (Objective 2)
# ---------------------------------------------------------------------------
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
MIN_EXTRACTED_CHARACTERS = 30

# ---------------------------------------------------------------------------
# Retrieval (Objective 3)
# ---------------------------------------------------------------------------
DEFAULT_TOP_K = 3
MIN_TOP_K = 1
MAX_TOP_K = 5
DEFAULT_SIMILARITY_THRESHOLD = 0.15
MAX_CONTEXT_CHARACTERS = 12_000

# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_OUTPUT_TOKENS = 800
MIN_OUTPUT_TOKENS = 100
MAX_OUTPUT_TOKENS = 1000

DEFAULT_CHAT_MODEL = "nvidia/nemotron-3.5-bolt-e4b"

# Prices are US$ per 1,000,000 tokens (published list prices, used for the
# in-app estimate only). NVIDIA NIM API offers free tier access.
# Update these values if NVIDIA changes its pricing.
# NOTE: only models verified live on this API key are listed. Reasoning models
# (Qwen4, MiniMax) spend the answer budget on reasoning tokens, and the 550B
# Nemotron Ultra times out on the hosted endpoint, so they are not offered.
CHAT_MODELS: dict[str, dict[str, object]] = {
    "nvidia/nemotron-3.5-bolt-e4b": {
        "label": "Nemotron 3.5 Bolt E4B (recommended)",
        "input_usd_per_mtok": 0.00,
        "output_usd_per_mtok": 0.00,
    },
    "minimaxai/minimax-m3.1-flash": {
        "label": "MiniMax M3.1 Flash (slower)",
        "input_usd_per_mtok": 0.00,
        "output_usd_per_mtok": 0.00,
    },
    "qwen/qwen4-35b-a3b": {
        "label": "Qwen4 35B (reasoning, needs more tokens)",
        "input_usd_per_mtok": 0.00,
        "output_usd_per_mtok": 0.00,
    },
}

DEFAULT_EMBEDDING_BACKEND = "nvidia"
EMBEDDING_BACKENDS = {
    "nvidia": "NVIDIA NIM embeddings (recommended)",
    "sentence-transformers": "Sentence-Transformers (local, optional)",
}
NVIDIA_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b"
NVIDIA_EMBEDDING_DIM = 2048
SENTENCE_TRANSFORMER_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# NVIDIA embeddings price (free tier on NVIDIA NIM API)
EMBEDDING_PRICE_USD_PER_MTOK = 0.00

# ---------------------------------------------------------------------------
# Cost tracker
# ---------------------------------------------------------------------------
DEFAULT_USD_TO_INR = 88.0


def get_usd_to_inr() -> float:
    """Read an optional exchange-rate override from the environment."""
    raw = os.getenv("USD_TO_INR")
    if not raw:
        return DEFAULT_USD_TO_INR
    try:
        value = float(raw)
        return value if value > 0 else DEFAULT_USD_TO_INR
    except (TypeError, ValueError):
        return DEFAULT_USD_TO_INR


def get_chat_pricing(model: str) -> tuple[float, float]:
    """Return (input_rate, output_rate) in USD per 1M tokens for a model."""
    info = CHAT_MODELS.get(model, CHAT_MODELS[DEFAULT_CHAT_MODEL])
    return float(info["input_usd_per_mtok"]), float(info["output_usd_per_mtok"])  # type: ignore[arg-type]


def is_allowed_pdf_filename(filename: str | os.PathLike[str] | None) -> bool:
    """Single-PDF lock: only ALL_SCHEMES_FINAL.pdf is accepted."""
    if not filename:
        return False
    base = os.path.basename(str(filename).replace("\\", "/")).strip()
    return base.casefold() == ALLOWED_PDF_FILENAME.casefold()
