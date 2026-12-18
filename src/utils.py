"""Small shared helpers: cleaning, retries, formatting, token estimates."""

from __future__ import annotations

import math
import re
import time
import unicodedata
from typing import Callable, TypeVar

T = TypeVar("T")

_WHITESPACE_RE = re.compile(r"[ \t\u00a0]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_MATCH_STRIP_RE = re.compile(r"[^a-z0-9\u0b80-\u0bff ]+")


def clean_text(text: str) -> str:
    """Normalise PDF text without destroying paragraph structure."""
    if not text:
        return ""
    text = text.replace("\x00", " ")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _WHITESPACE_RE.sub(" ", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


def normalize_for_match(text: str) -> str:
    """Lowercase + strip punctuation so names can be compared safely."""
    text = unicodedata.normalize("NFKC", text or "").lower()
    return _MATCH_STRIP_RE.sub(" ", text).strip()


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (about 4 characters per token)."""
    return max(1, math.ceil(len(text or "") / 4))


def format_inr(amount: float) -> str:
    """Format Indian rupee amounts, keeping tiny RAG costs visible."""
    try:
        value = float(amount)
    except (TypeError, ValueError):
        return "₹0.00"
    if abs(value) < 0.01:
        return f"₹{value:.4f}"
    if abs(value) < 1:
        return f"₹{value:.3f}"
    return f"₹{value:,.2f}"


def format_number(value: int) -> str:
    return f"{int(value):,}"


def truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1].rstrip() + "…"


def redact(text: str, secret: str | None) -> str:
    """Never leak an API key into an error message shown in the UI."""
    if secret:
        text = text.replace(secret, "***")
    return text


def is_retryable_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    markers = (
        "429",
        "resource exhausted",
        "rate limit",
        "500",
        "502",
        "503",
        "504",
        "unavailable",
        "deadline exceeded",
        "timeout",
        "timed out",
        "connection reset",
        "temporarily",
    )
    return any(marker in message for marker in markers)


def call_with_retry(
    fn: Callable[[], T],
    *,
    attempts: int = 3,
    base_delay: float = 2.0,
    label: str = "NVIDIA API",
) -> T:
    """Run an API call, retrying only transient failures with backoff."""
    last_error: BaseException | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - re-raised below
            last_error = exc
            if not is_retryable_error(exc) or attempt == attempts - 1:
                raise
            time.sleep(base_delay * (2**attempt))
    raise RuntimeError(f"{label} failed") from last_error
