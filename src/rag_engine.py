"""Retrieval-Augmented Generation engine (Objectives 1 & 3).

Flow for every question:
    question -> query embedding -> top-K cosine search -> similarity gate
    -> prompt containing ONLY the retrieved chunks -> Gemini structured JSON
    -> scheme-name cleanup + grounding check -> output-language check
    (one corrective rewrite at most) -> final answer object

Profile recommendations use a wider candidate pool, prefer chunks written in
the answer language and add neighbouring chunks so split scheme entries are
complete. Normal questions keep the strict top-K semantic search.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from src import config
from src.cost_tracker import TokenUsage
from src.document_processor import Chunk
from src.embeddings import BaseEmbedder, EmbeddingError
from src.language import (
    ENGLISH,
    TANGLISH,
    TANGLISH_MARKERS,
    chunk_language,
    normalize_language,
)
from src.profile import Profile
from src.prompts import (
    RESPONSE_SCHEMA,
    SYSTEM_PROMPT,
    build_language_correction,
    build_user_prompt,
    format_context,
)
from src.utils import call_with_retry, normalize_for_match, truncate
from src.vector_store import RetrievedChunk, VectorStore

try:
    from google import genai
    from google.genai import types
except ImportError as exc:  # pragma: no cover
    genai = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]
    _GENAI_IMPORT_ERROR: Exception | None = exc
else:
    _GENAI_IMPORT_ERROR = None


class RAGError(RuntimeError):
    """User-presentable generation/retrieval failure."""


MISSING_FIELD_LABELS: dict[str, str] = {
    ENGLISH: "Not mentioned in document",
    TANGLISH: "Document la illa",
}


@dataclass
class SchemeInfo:
    """One scheme in the required answer order: Scheme Name, Benefit, Eligibility, Documents Needed, How to Apply."""

    scheme_name: str
    benefits: str
    eligibility: str
    documents_needed: str
    how_to_apply: str

    def to_dict(self) -> dict[str, str]:
        return {
            "scheme_name": self.scheme_name,
            "benefits": self.benefits,
            "eligibility": self.eligibility,
            "documents_needed": self.documents_needed,
            "how_to_apply": self.how_to_apply,
        }


@dataclass
class RAGAnswer:
    found: bool
    answer: str
    schemes: list[SchemeInfo] = field(default_factory=list)
    sources: list[RetrievedChunk] = field(default_factory=list)
    usage: TokenUsage = field(default_factory=TokenUsage)
    model: str = ""
    best_score: float = 0.0
    warning: str | None = None
    raw: dict[str, Any] | None = None
    called_llm: bool = True
    grounded: bool = True
    language: str = config.DEFAULT_RESPONSE_LANGUAGE

    def to_record(self) -> dict[str, Any]:
        """Plain-dict form that is safe to keep in Streamlit session state."""
        return {
            "found": self.found,
            "answer": self.answer,
            "language": self.language,
            "schemes": [scheme.to_dict() for scheme in self.schemes],
            "sources": [
                {
                    "chunk_id": source.chunk_id,
                    "text": source.text,
                    "page": source.page,
                    "chunk_index": source.chunk_index,
                    "score": source.score,
                }
                for source in self.sources
            ],
            "usage": {
                "prompt_tokens": self.usage.prompt_tokens,
                "output_tokens": self.usage.billable_output_tokens,
                "total_tokens": self.usage.total_tokens,
            },
            "model": self.model,
            "best_score": self.best_score,
            "warning": self.warning,
            "raw": self.raw,
            "called_llm": self.called_llm,
            "grounded": self.grounded,
        }


# ---------------------------------------------------------------------------
# Pure helpers (covered by unit tests)
# ---------------------------------------------------------------------------
_STOPWORDS = {
    "the", "and", "for", "of", "to", "in", "on", "a", "an", "scheme", "schemes",
    "yojana", "thittam", "government", "govt", "tamil", "nadu",
}


def is_grounded(name: str, context: str) -> bool:
    """Heuristic check that a scheme name really occurs in the context."""
    normalized_name = normalize_for_match(name)
    normalized_context = normalize_for_match(context)
    if len(normalized_name) < 4:
        return False
    if normalized_name in normalized_context:
        return True

    words = [
        word
        for word in normalized_name.split()
        if len(word) >= 3 and word not in _STOPWORDS
    ]
    if not words:
        return False
    hits = sum(1 for word in words if word in normalized_context)
    return (hits / len(words)) >= 0.6


def parse_json_response(raw_text: str) -> dict[str, Any] | None:
    """Parse a JSON object, tolerating markdown code fences."""
    text = (raw_text or "").strip()
    if not text:
        return None
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    candidates = [text]
    first, last = text.find("{"), text.rfind("}")
    if first != -1 and last > first:
        candidates.append(text[first : last + 1])

    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except (json.JSONDecodeError, TypeError, ValueError):
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def contains_fallback(text: str) -> bool:
    return normalize_for_match(config.FALLBACK_ANSWER) in normalize_for_match(text)


def _coerce_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return " ".join(_coerce_text(item) for item in value if item)
    if isinstance(value, dict):
        return " ".join(_coerce_text(item) for item in value.values() if item)
    return " ".join(str(value).split())


def _to_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "yes", "1"}
    return bool(value)


def localize_missing_label(text: str, language: str) -> str:
    """Keep the "not mentioned" label in the answer language (no mixing).

    Gemini occasionally copies the English label into a Tanglish answer (or the
    other way round), so the server normalises it deterministically.
    """
    if not text:
        return text
    if language == TANGLISH:
        return re.sub(
            r"\bnot mentioned in (?:the )?document\b",
            MISSING_FIELD_LABELS[TANGLISH],
            text,
            flags=re.IGNORECASE,
        )
    if language == ENGLISH:
        return re.sub(
            r"\bdocument\s+la\s+illa\b",
            MISSING_FIELD_LABELS[ENGLISH],
            text,
            flags=re.IGNORECASE,
        )
    return text


# ---------------------------------------------------------------------------
# Scheme-name cleanup + output language verification (pure helpers)
# ---------------------------------------------------------------------------
_PROSE_FIELDS: tuple[str, ...] = ("benefits", "eligibility", "documents_needed", "how_to_apply")

_LIST_MARKER_RE = re.compile(r"^(?:[#•·\-–—]+\s*|\d{1,3}\s*[.)\]:\-]\s*)")

_TAMIL_SCRIPT_RE = re.compile(r"[\u0B80-\u0BFF]")
_PAGE_REF_RE = re.compile(
    r"\(\s*(?:pages?|pg\.?|p\.)\s*\d+(?:\s*(?:,|/|&|and)\s*(?:pages?|pg\.?|p\.)?\s*\d+)*\s*\)",
    re.IGNORECASE,
)
_ENGLISH_WORD_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]+(?:'[A-Za-z]+)?")
_DIGIT_RE = re.compile(r"\d")
_SCHEME_HEADING_RE = re.compile(r"\*([^*\n]+)\*")
_TAMIL_SCRIPT_RUN_RE = re.compile(r"[\u0B80-\u0BFF]+")
# URLs/emails must be removed before counting English words: a domain such as
# "wcd.nic.in" would otherwise contribute the English function word "in".
_URL_OR_EMAIL_RE = re.compile(
    r"(?:https?://|www\.)\S+|\b[\w.+-]+@[\w-]+\.[\w.-]+\b", re.IGNORECASE
)

# Words that almost only appear in full English sentences (articles, pronouns,
# auxiliaries, prepositions, conjunctions). Tanglish keeps English loanwords
# such as "scheme", "college", "student" or "Rs. 1,000", so those are NOT here.
_ENGLISH_FUNCTION_WORDS: frozenset[str] = frozenset(
    """
    a an the and or but if then than so because as of to in on at by for from
    with without about into over under between among through during before
    after above below up down out off again further once here there when where
    why how all any both each few more most other some such no nor not only own
    same too very can will just should now is am are was were be been being have
    has had having do does did doing would could ought i me my myself we our ours
    ourselves you your yours yourself yourselves he him his himself she her hers
    herself it its itself they them their theirs themselves what which who whom
    this that these those whose
    """.split()
)


def clean_scheme_name(name: str) -> str:
    """Normalise a model-supplied scheme name for display, dedupe and grounding.

    Removes markdown/asterisks, leading numbering or bullets ("15. ", "15) ",
    "*3. ", "- ", "• "), surrounding quotes/punctuation and repeated spaces.
    A trailing parenthetical such as "(TN)" is kept because it is part of the
    scheme name in the PDF.
    """
    text = (name or "").replace("*", " ").replace("`", " ")
    text = " ".join(text.split())
    if not text:
        return ""
    while True:
        updated = _LIST_MARKER_RE.sub("", text, count=1).strip()
        if updated == text:
            break
        text = updated
    text = text.strip(" \"'“”‘’.,;:!")
    return " ".join(text.split())


def _add_usage(first: TokenUsage, second: TokenUsage) -> TokenUsage:
    return TokenUsage(
        prompt_tokens=first.prompt_tokens + second.prompt_tokens,
        output_tokens=first.output_tokens + second.output_tokens,
        thoughts_tokens=first.thoughts_tokens + second.thoughts_tokens,
    )


def _strip_urls(text: str) -> str:
    return _URL_OR_EMAIL_RE.sub(" ", text or "")


def _english_words(text: str) -> list[str]:
    return [word.lower() for word in _ENGLISH_WORD_RE.findall(_strip_urls(text))]


def _strip_page_refs(text: str) -> str:
    return _PAGE_REF_RE.sub(" ", text or "")


def _normalize_prose(text: str) -> str:
    cleaned = _strip_page_refs(_strip_urls(text))
    cleaned = re.sub(r"[^a-z0-9\s]", " ", cleaned.lower())
    return " ".join(cleaned.split())


def _tamil_script_words(parsed: dict[str, Any]) -> list[str]:
    """Every Tamil-script word in the draft's prose fields (order preserved)."""
    if not _to_bool(parsed.get("found")):
        return []
    answer_text = _coerce_text(parsed.get("answer"))
    if contains_fallback(answer_text):
        return []
    texts: list[str] = [answer_text]
    raw_schemes = parsed.get("schemes")
    if isinstance(raw_schemes, list):
        for item in raw_schemes:
            if isinstance(item, dict):
                texts.extend(_coerce_text(item.get(key)) for key in _PROSE_FIELDS)
    words: list[str] = []
    for text in texts:
        for run in _TAMIL_SCRIPT_RUN_RE.findall(text):
            if run not in words:
                words.append(run)
    return words


def _scheme_term_tokens(context: str) -> set[str]:
    """Words used in the context's *N. SCHEME NAME* headings.

    Scheme names stay verbatim in any language, so marker words that are part
    of a scheme name (NAAN in "NAAN MUDHALVAN", MAGALIR, AMMA, VEEDU...) must
    not count as Tanglish leaking into an English answer.
    """
    tokens: set[str] = set()
    for heading in _SCHEME_HEADING_RE.findall(context or ""):
        tokens.update(_english_words(heading))
    return tokens


def _is_verbatim_from_context(text: str, normalized_context: str, *, min_words: int = 4) -> bool:
    """True when ``text`` reuses a run of at least ``min_words`` words from context."""
    normalized = _normalize_prose(text)
    if not normalized or not normalized_context:
        return False
    words = normalized.split()
    if len(words) < min_words:
        return False
    if normalized in normalized_context:
        return True
    for start in range(0, len(words) - min_words + 1):
        window = " ".join(words[start : start + min_words])
        if window in normalized_context:
            return True
    return False


def find_wrong_language_fields(
    fields: dict[str, str],
    language: str,
    context: str,
) -> list[str]:
    """Return the names of prose fields that are not in the answer language.

    The detector is deliberately conservative so it never rewrites a valid
    answer. Callers exclude scheme names and localised missing labels.

    Tanglish mode flags a field when it contains Tamil script, or when it has
    zero Tanglish marker words AND either looks like an English sentence
    (>= 4 words with >= 2 English function words) or copies >= 4 words from the
    CONTEXT verbatim with a function word and no digits (English document
    lists and amount-only phrases are tolerated).

    English mode flags Tamil script, or Tanglish marker words that are not part
    of a scheme name when the field copies CONTEXT verbatim or uses >= 2 marker
    words.
    """
    lang = normalize_language(language)
    normalized_context = _normalize_prose(context)
    scheme_terms = _scheme_term_tokens(context)
    issues: list[str] = []

    for name, raw in fields.items():
        text = _strip_page_refs(raw)
        if not text.strip():
            continue
        if _TAMIL_SCRIPT_RE.search(text):
            issues.append(name)
            continue

        words = _english_words(text)
        marker_hits = [word for word in words if word in TANGLISH_MARKERS]
        function_words = [word for word in words if word in _ENGLISH_FUNCTION_WORDS]

        if lang == TANGLISH:
            if marker_hits:
                continue
            english_sentence = len(words) >= 4 and len(function_words) >= 2
            copied_english = (
                len(words) >= 4
                and len(function_words) >= 1
                and not _DIGIT_RE.search(_strip_urls(text))
                and _is_verbatim_from_context(text, normalized_context, min_words=4)
            )
            if english_sentence or copied_english:
                issues.append(name)
            continue

        prose_hits = [word for word in marker_hits if word not in scheme_terms]
        if not prose_hits:
            continue
        copied_tanglish = _is_verbatim_from_context(text, normalized_context, min_words=4)
        if copied_tanglish or len(prose_hits) >= 2:
            issues.append(name)

    return issues


def _extract_usage(response: Any) -> TokenUsage:
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return TokenUsage()
    prompt = int(getattr(usage, "prompt_token_count", 0) or 0)
    output = int(getattr(usage, "candidates_token_count", 0) or 0)
    thoughts = int(getattr(usage, "thoughts_token_count", 0) or 0)
    return TokenUsage(prompt_tokens=prompt, output_tokens=output, thoughts_tokens=thoughts)


def _extract_finish_reason(response: Any) -> str:
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return ""
    reason = getattr(candidates[0], "finish_reason", "")
    return str(reason or "")


def _response_text(response: Any) -> str:
    try:
        text = response.text
    except Exception:  # noqa: BLE001 - SDK raises when a response was blocked
        text = None
    if text:
        return str(text)
    # Fallback: walk the candidate parts manually.
    candidates = getattr(response, "candidates", None) or []
    pieces: list[str] = []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        for part in getattr(content, "parts", None) or []:
            part_text = getattr(part, "text", None)
            if part_text:
                pieces.append(str(part_text))
    return "".join(pieces)


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
class RAGEngine:
    def __init__(
        self,
        *,
        model: str,
        embedder: BaseEmbedder,
        store: VectorStore,
        api_key: str | None = None,
        client: Any | None = None,
        document_chunks: Sequence[Chunk] | None = None,
    ) -> None:
        self.model = model
        self.embedder = embedder
        self.store = store
        # Full chunk list of the indexed PDF, used by profile retrieval to add
        # the previous/next chunk of a picked chunk (split scheme entries).
        self.document_chunks = list(document_chunks or [])
        self._client = client
        if self._client is None:
            if _GENAI_IMPORT_ERROR is not None or genai is None:
                raise RAGError(
                    "google-genai package install aagala. 'pip install -r requirements.txt' run pannunga."
                )
            if not api_key:
                raise RAGError(
                    "GEMINI_API_KEY kedaikkala. Streamlit secrets la GEMINI_API_KEY add pannunga."
                )
            self._client = genai.Client(api_key=api_key)

    # -- public API ---------------------------------------------------------
    def answer(
        self,
        question: str,
        *,
        top_k: int = config.DEFAULT_TOP_K,
        temperature: float = config.DEFAULT_TEMPERATURE,
        max_output_tokens: int = config.DEFAULT_MAX_OUTPUT_TOKENS,
        similarity_threshold: float = config.DEFAULT_SIMILARITY_THRESHOLD,
        language: str = config.DEFAULT_RESPONSE_LANGUAGE,
        profile: Profile | dict | None = None,
        retrieval_query: str | None = None,
    ) -> RAGAnswer:
        question = (question or "").strip()
        if not question:
            raise RAGError("Kelvi empty ah irukku. Oru question type pannunga.")

        top_k = max(config.MIN_TOP_K, min(config.MAX_TOP_K, int(top_k)))
        max_output_tokens = max(
            config.MIN_OUTPUT_TOKENS, min(config.MAX_OUTPUT_TOKENS, int(max_output_tokens))
        )
        temperature = max(0.0, min(1.0, float(temperature)))
        threshold = max(0.0, min(1.0, float(similarity_threshold)))
        lang = normalize_language(language)
        profile_obj = profile if isinstance(profile, Profile) else Profile.from_dict(profile)
        profile_arg = profile_obj if profile is not None else None
        search_text = (retrieval_query or "").strip() or question

        # 1) Semantic search -------------------------------------------------
        try:
            query_vector = self.embedder.embed_query(search_text)
        except EmbeddingError as exc:
            raise RAGError(str(exc)) from exc

        if profile_arg is not None and profile_arg.is_complete():
            relevant, best_score = self._profile_retrieval(
                query_vector, top_k=top_k, language=lang, threshold=threshold
            )
        else:
            # Normal questions keep the strict top-K semantic search exactly as
            # configured: no language re-ranking and no neighbour expansion.
            retrieved = self.store.search(query_vector, top_k)
            best_score = retrieved[0].score if retrieved else 0.0
            relevant = [chunk for chunk in retrieved if chunk.score >= threshold]

        # Guardrail: nothing relevant -> answer without even calling the LLM.
        if not relevant:
            note = (
                "No chunk crossed the similarity threshold "
                f"({threshold:.2f}). Best similarity: {best_score:.3f}. "
                "Threshold ah thuraikura advanced settings la adjust pannalam."
            )
            return RAGAnswer(
                found=False,
                answer=config.FALLBACK_ANSWER,
                sources=[],
                usage=TokenUsage(),
                model=self.model,
                best_score=best_score,
                warning=note,
                raw=None,
                called_llm=False,
                language=lang,
            )

        # 2) Build context from ONLY the retrieved chunks --------------------
        context = truncate(format_context(relevant), config.MAX_CONTEXT_CHARACTERS)
        user_prompt = build_user_prompt(
            context,
            question,
            language=lang,
            profile=profile_arg,
        )

        # 3) Call Gemini with the strict system prompt ------------------------
        response = self._call_model(user_prompt, temperature, max_output_tokens)
        usage = _extract_usage(response)
        finish_reason = _extract_finish_reason(response)
        raw_text = _response_text(response).strip()

        if not raw_text:
            raise RAGError(
                "Gemini empty response kuduthuchu (safety filter ah irukalam). "
                "Vera madhiri question try pannunga."
            )

        warnings: list[str] = []
        max_tokens_warning = (
            "Response hit the Max Tokens limit and may be incomplete. "
            "Increase the Max Tokens slider if needed."
        )
        if "MAX_TOKENS" in finish_reason.upper():
            warnings.append(max_tokens_warning)

        # 4) Parse the structured JSON ---------------------------------------
        parsed = parse_json_response(raw_text)
        if parsed is None:
            if contains_fallback(raw_text):
                return RAGAnswer(
                    found=False,
                    answer=config.FALLBACK_ANSWER,
                    sources=relevant,
                    usage=usage,
                    model=self.model,
                    best_score=best_score,
                    warning=" ".join(warnings) or None,
                    raw={"raw_text": raw_text},
                    language=lang,
                )
            return RAGAnswer(
                found=True,
                answer=raw_text,
                sources=relevant,
                usage=usage,
                model=self.model,
                best_score=best_score,
                warning=" ".join(
                    warnings
                    + ["Model returned non-JSON text; showing it as-is after grounding it to the retrieved chunks."]
                ),
                raw={"raw_text": raw_text},
                grounded=False,
                language=lang,
            )

        # 5) Output-language check + ONE corrective rewrite -------------------
        issues = self._language_issues(parsed, lang, context)
        if issues:
            correction = build_language_correction(
                lang, issues, tamil_words=_tamil_script_words(parsed)
            )
            retry_prompt = build_user_prompt(
                context,
                question,
                language=lang,
                profile=profile_arg,
                correction=correction,
            )
            retry_response = None
            try:
                retry_response = self._call_model(retry_prompt, temperature, max_output_tokens)
            except Exception:  # noqa: BLE001 - keep the first draft if the rewrite call fails
                warnings.append(
                    "Language check could not rerun (the rewrite call failed); showing the first draft. "
                    "Fields to check: " + ", ".join(issues)
                )
            if retry_response is not None:
                usage = _add_usage(usage, _extract_usage(retry_response))
                retry_finish = _extract_finish_reason(retry_response)
                retry_raw = _response_text(retry_response).strip()
                retry_parsed = parse_json_response(retry_raw) if retry_raw else None
                if retry_parsed is not None:
                    parsed = retry_parsed
                    if "MAX_TOKENS" in retry_finish.upper() and max_tokens_warning not in warnings:
                        warnings.append(max_tokens_warning)
                    still_wrong = self._language_issues(parsed, lang, context)
                    if still_wrong:
                        warnings.append(
                            "Language check: these fields still look like the other language after one rewrite: "
                            + ", ".join(still_wrong)
                        )
                else:
                    warnings.append(
                        "Language check rewrite returned no usable JSON; showing the first draft. "
                        "Fields to check: " + ", ".join(issues)
                    )

        # 6) Fallback enforcement, name cleanup, grounding, profile cap ------
        return self._build_answer(
            parsed,
            context=context,
            relevant=relevant,
            usage=usage,
            warnings=warnings,
            lang=lang,
            profile_requested=profile_arg is not None,
            best_score=best_score,
        )

    # -- internals ----------------------------------------------------------
    def _call_model(self, user_prompt: str, temperature: float, max_output_tokens: int) -> Any:
        try:
            return self._generate(user_prompt, temperature, max_output_tokens)
        except RAGError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise RAGError(f"Gemini API call fail aachu: {exc}") from exc

    def _profile_retrieval(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int,
        language: str,
        threshold: float,
    ) -> tuple[list[RetrievedChunk], float]:
        """Profile matching: wider pool, same-language preference, neighbour expansion.

        A profile answer names the best 3 schemes, so 3 chunks are not enough:
        the PDF keeps both an English and a Tanglish copy of every scheme, and a
        500-character chunk often ends in the middle of a scheme entry. We search
        a wider candidate pool, prefer chunks written in the answer language
        (falling back to the other language when needed), then add the previous
        and next chunk of the same page so each picked entry arrives whole
        (heading + all five fields).
        """
        search_k = max(top_k, config.PROFILE_MIN_TOP_K)
        total = int(self.store.count())
        pool_size = min(total, max(search_k * 4, search_k + 10)) if total > 0 else 0
        pool = self.store.search(query_vector, pool_size)
        best_score = pool[0].score if pool else 0.0
        candidates = [chunk for chunk in pool if chunk.score >= threshold]
        if not candidates:
            return [], best_score

        same = [chunk for chunk in candidates if chunk_language(chunk.text) == language]
        other = [chunk for chunk in candidates if chunk_language(chunk.text) != language]
        chosen = (same + other)[:search_k]
        return self._expand_profile_neighbors(chosen), best_score

    def _expand_profile_neighbors(
        self, chosen: Sequence[RetrievedChunk]
    ) -> list[RetrievedChunk]:
        """Add the previous/next same-page chunk of every picked chunk (deduped)."""
        if not self.document_chunks:
            return list(chosen)
        by_key = {(chunk.page, chunk.chunk_index): chunk for chunk in self.document_chunks}
        expanded: list[RetrievedChunk] = []
        seen: set[tuple[int, int]] = set()
        for anchor in chosen:
            for index in (anchor.chunk_index - 1, anchor.chunk_index, anchor.chunk_index + 1):
                key = (anchor.page, index)
                neighbour = by_key.get(key)
                if neighbour is None or key in seen:
                    continue
                seen.add(key)
                expanded.append(
                    RetrievedChunk(
                        chunk_id=neighbour.chunk_id,
                        text=neighbour.text,
                        page=neighbour.page,
                        chunk_index=neighbour.chunk_index,
                        score=anchor.score,
                    )
                )
        return expanded

    @staticmethod
    def _language_issues(parsed: dict[str, Any], lang: str, context: str) -> list[str]:
        """Prose fields of a parsed draft that are not in the answer language."""
        if not _to_bool(parsed.get("found")):
            return []
        answer_text = _coerce_text(parsed.get("answer"))
        if contains_fallback(answer_text):
            return []

        to_check: dict[str, str] = {}
        if answer_text:
            to_check["answer"] = answer_text
        raw_schemes = parsed.get("schemes")
        if isinstance(raw_schemes, list):
            for item in raw_schemes:
                if not isinstance(item, dict):
                    continue
                for key in _PROSE_FIELDS:
                    value = localize_missing_label(_coerce_text(item.get(key)), lang)
                    if not value or value == MISSING_FIELD_LABELS[lang]:
                        continue
                    to_check[f"{key}:{len(to_check)}"] = value

        flagged = find_wrong_language_fields(to_check, lang, context)
        issues: list[str] = []
        for name in flagged:
            base = name.split(":", 1)[0]
            if base not in issues:
                issues.append(base)
        return issues

    def _build_answer(
        self,
        parsed: dict[str, Any],
        *,
        context: str,
        relevant: list[RetrievedChunk],
        usage: TokenUsage,
        warnings: list[str],
        lang: str,
        profile_requested: bool,
        best_score: float,
    ) -> RAGAnswer:
        missing_label = MISSING_FIELD_LABELS[lang]
        found = _to_bool(parsed.get("found"))
        answer_text = localize_missing_label(_coerce_text(parsed.get("answer")), lang)
        raw_schemes = parsed.get("schemes")
        if not isinstance(raw_schemes, list):
            raw_schemes = []

        # Fallback enforcement ------------------------------------------------
        if not found or contains_fallback(answer_text):
            return RAGAnswer(
                found=False,
                answer=config.FALLBACK_ANSWER,
                sources=relevant,
                usage=usage,
                model=self.model,
                best_score=best_score,
                warning=" ".join(warnings) or None,
                raw=parsed,
                language=lang,
            )

        # Grounding check on scheme names -------------------------------------
        schemes: list[SchemeInfo] = []
        seen: set[str] = set()
        dropped: list[str] = []
        for item in raw_schemes:
            if not isinstance(item, dict):
                continue
            name = clean_scheme_name(_coerce_text(item.get("scheme_name")))
            if not name:
                continue
            key = normalize_for_match(name)
            if key in seen:
                continue
            if not is_grounded(name, context):
                dropped.append(name)
                continue
            seen.add(key)
            schemes.append(
                SchemeInfo(
                    scheme_name=name,
                    benefits=localize_missing_label(_coerce_text(item.get("benefits")), lang) or missing_label,
                    eligibility=localize_missing_label(_coerce_text(item.get("eligibility")), lang) or missing_label,
                    documents_needed=localize_missing_label(_coerce_text(item.get("documents_needed")), lang) or missing_label,
                    how_to_apply=localize_missing_label(_coerce_text(item.get("how_to_apply")), lang) or missing_label,
                )
            )

        if dropped:
            warnings.append(
                "Grounding check removed scheme(s) not found in the retrieved text: "
                + ", ".join(dropped)
            )

        # Rule 6: a profile recommendation suggests the best 3 schemes at most.
        if profile_requested and len(schemes) > config.PROFILE_SUGGESTION_COUNT:
            extra = [scheme.scheme_name for scheme in schemes[config.PROFILE_SUGGESTION_COUNT :]]
            schemes = schemes[: config.PROFILE_SUGGESTION_COUNT]
            warnings.append(
                f"Showing only the best {config.PROFILE_SUGGESTION_COUNT} schemes for the profile; "
                "extra scheme(s) hidden: " + ", ".join(extra)
            )

        if not answer_text and not schemes:
            return RAGAnswer(
                found=False,
                answer=config.FALLBACK_ANSWER,
                sources=relevant,
                usage=usage,
                model=self.model,
                best_score=best_score,
                warning=" ".join(warnings) or None,
                raw=parsed,
                language=lang,
            )

        return RAGAnswer(
            found=True,
            answer=answer_text,
            schemes=schemes,
            sources=relevant,
            usage=usage,
            model=self.model,
            best_score=best_score,
            warning=" ".join(warnings) or None,
            raw=parsed,
            called_llm=True,
            grounded=not dropped,
            language=lang,
        )

    def _generate(self, user_prompt: str, temperature: float, max_output_tokens: int) -> Any:
        if types is None:
            raise RAGError("google-genai types unavailable.")

        config_kwargs: dict[str, Any] = {
            "system_instruction": SYSTEM_PROMPT,
            "temperature": temperature,
            "max_output_tokens": max_output_tokens,
            "response_mime_type": "application/json",
            "response_schema": RESPONSE_SCHEMA,
        }

        # Note: no thinking_config is sent. The recommended Flash-Lite models
        # do not emit thought tokens, and newer models reject thinking_budget=0
        # with 400 INVALID_ARGUMENT. Any thought tokens a model does report are
        # still read from usage_metadata and billed as output by the CostTracker.

        def call():
            return self._client.models.generate_content(
                model=self.model,
                contents=user_prompt,
                config=types.GenerateContentConfig(**config_kwargs),
            )

        return call_with_retry(call, label="Gemini generation")


def fallback_answer(
    *,
    model: str = "",
    warning: str | None = None,
    sources: Sequence[RetrievedChunk] | None = None,
) -> RAGAnswer:
    """Convenience constructor used by the UI for local guardrail messages."""
    return RAGAnswer(
        found=False,
        answer=config.FALLBACK_ANSWER,
        sources=list(sources or []),
        model=model,
        warning=warning,
        called_llm=False,
    )
