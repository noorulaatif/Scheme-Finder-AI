"""Language rules for Scheme Finder AI.

Supported answer languages:
    * "tanglish" — Tamil written in Roman/English letters (also used when the
      user writes in Tamil script or says "Tamil la sollu").
    * "english"  — English only, used when the user writes in English or says
      "English la sollu".

The app never mixes the two inside one answer. This module decides the answer
language for each turn and recognises standalone language-switch commands such
as "English la sollu" so the previous question can be answered again.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src import config

TANGLISH = config.TANGLISH_LANGUAGE
ENGLISH = config.ENGLISH_LANGUAGE

LANGUAGE_LABELS: dict[str, str] = {
    TANGLISH: "Tanglish",
    ENGLISH: "English",
}

_TAMIL_UNICODE_RE = re.compile(r"[\u0B80-\u0BFF]")

# High-signal Romanised-Tamil words. English loanwords that are common in both
# languages (scheme, scholarship, student, loan, business, farmer...) are
# deliberately NOT in this list.
TANGLISH_MARKERS: frozenset[str] = frozenset(
    """
    aan aanu aambalai aambala aambalayan paiyan payyan
    enakku enaku ennakku yenakku unakku ungalukku ungaluku avarukku
    enna yenna ennal entha endha ethu edhu yethu epdi eppadi eppo eppodhu
    evlo evvalavu ethana etthana yaar yaro enga enge
    iruku irukka irukku irukira irukanga irundha iruntha irundhu irunthu
    illa illai illama illatha illaiya
    kedaikum kidaikum kedaikuma kidaikuma kedaikkum kidaikkum
    kedaikala kidaikala kedaikadhu kidaikadhu kedaikathu kidaikathu
    kittum kittuma kitta kittadhu kittathu
    veedu veetuku veetla kattanum kattikolla kattika kattanuma
    magalir magal pengal ponnu ponnuku pombala pombalai
    vayasu vayathu vivasayi vivasayam vivasayigal uzhavan uzhavar
    velai vela velaikku velaiyil velaiya vyabaram vyapar kadai
    padipu padippu padikuran padikiren padikkiren padikkura padikkuren
    padichu padichi padithu mudichiten mudichutta mudichu mudinjiduchu
    mudinchu mudiyala thogai thokai kasu panam
    sollu sollunga solli sollava solluven sollanum
    teriyuma theriyuma theriyala puriyala puriyuma puriyuthu
    pannunga pannu panna pannanum panniruka pannirukanga pannalam
    kudu kudunga kudutha kudukanum kudukura kudukkura
    venum vendum vendam vendama
    naan nannungal unga engal engalukku aval avan avar ivaru ivar
    ivanga avanga adhu idhu adhoda idhoda adhuku idhuku adhula idhula
    ippo ipo appo apram appuram aprom modhalla mudhalla
    onnu rendu moonu naalu anju romba konjam nalla nalladhu
    sari seri aama aamaam aamaa illaya
    machan machaan nanba nanbi thala thalaiva ayya akka anna thambi
    thangachi amma appa kudumbam kulandhai pasanga pasangaluku
    kalyanam maruthuvam panniten mudichutom irukom iruken
    pogum poganum pogala poga vanthu vandhu poyi poitu pothum podhum
    kooda kuda koodathu kudathu maaten mattanga mudiyathu
    la lo le ku
    """.split()
)

# Words that do not tell us which language the user is speaking in (mostly
# short profile replies such as "35, student" or "Male, 25, Farmer").
_AMBIGUOUS_TOKENS: frozenset[str] = frozenset(
    """
    male female man woman boy girl aan pen ponnu
    student farmer business employed job velai vela vivasayi
    age years year old yrs vayasu
    yes no ok okay
    """.split()
)

# Ambiguous profile words that lean English ("Male, 35, Farmer") vs Tanglish.
_ENGLISH_PROFILE_TOKENS: frozenset[str] = frozenset(
    "male female man woman boy girl farmer employed job age years year old yrs".split()
)

# Explicit requests to switch the answer language. Each entry is
# (language, pattern). The LAST matching request wins if several appear.
_SWITCH_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        ENGLISH,
        re.compile(
            r"(?:"
            r"\b(?:in|to)\s+english\b"
            r"|\benglish\s+(?:la|lo|le)\b"
            r"|\b(?:answer|reply|explain|speak|talk|write|say|tell|type|give|switch|change|translate|continue)\b"
            r"[^.?!\n]{0,35}\benglish\b"
            r"|\benglish\b[^.?!\n]{0,35}\b(?:please|venum|vendum|sollu|sollunga|kudu|kudunga|pannu|pannunga|answer|reply)\b"
            r"|\benglish\s+please\b"
            r")",
            re.IGNORECASE,
        ),
    ),
    (
        TANGLISH,
        re.compile(
            r"(?:"
            r"\b(?:in|to)\s+(?:tamil|tanglish|thanglish)\b"
            r"|\b(?:tamil|tanglish|thanglish)\s+(?:la|lo|le)\b"
            r"|\b(?:answer|reply|explain|speak|talk|write|say|tell|type|give|switch|change|translate|continue)\b"
            r"[^.?!\n]{0,35}\b(?:tamil|tanglish|thanglish)\b"
            r"|\b(?:tamil|tanglish|thanglish)\b[^.?!\n]{0,35}\b(?:please|venum|vendum|sollu|sollunga|kudu|kudunga|pannu|pannunga|answer|reply)\b"
            r"|\b(?:tamil|tanglish|thanglish)\s+please\b"
            r"|தமிழ்(?:ில்|்ல)?\s*(?:சொல்லு|சொல்லுங்க|சொல்லவும்|பதில்|கூறு|கூறுங்க)"
            r")",
            re.IGNORECASE,
        ),
    ),
)

# Filler words left over after removing a switch command. If nothing else is
# left, the message is a standalone command like "English la sollu".
_SWITCH_FILLER_RE = re.compile(
    r"\b(?:"
    r"english|tamil|tanglish|thanglish|please|pls|plz|kindly|now|again|only|full|fully|"
    r"entire|completely|answer|reply|explain|speak|talk|write|say|tell|type|give|switch|"
    r"change|translate|continue|in|to|la|lo|le|sollu|sollunga|solu|kudu|kudunga|pannu|"
    r"pannunga|venum|vendum|vendam|konjam|oru|this|that|it|adhu|idhu|adhe|idhe|same|"
    r"question|answer|ah|a|the|me|for|my|previous|last|above|kelvi|po|podhu|podunga|"
    r"na|da|di|bro|machan|nanba|nanbi|can|could|would|you|u"
    r")\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class LanguageDecision:
    language: str
    explicit_command: bool
    command_only: bool


def normalize_language(value: str | None, default: str = TANGLISH) -> str:
    """Clamp any language value to one of the supported modes."""
    if value in config.RESPONSE_LANGUAGES:
        return str(value)
    return default if default in config.RESPONSE_LANGUAGES else TANGLISH


def language_label(language: str) -> str:
    return LANGUAGE_LABELS[normalize_language(language)]


def detect_language_command(text: str) -> str | None:
    """Return the explicitly requested answer language, if any.

    Understands "English la sollu", "Tamil la sollu", "in English", "Tanglish
    la answer kudu", a bare "English"/"Tamil", etc. A question like "Tamil Nadu
    scheme for women?" or "English medium students ku scheme iruka?" is NOT a
    language command.
    """
    raw = (text or "").strip()
    if not raw:
        return None

    bare = re.sub(r"[^a-z\u0B80-\u0BFF]+", "", raw.lower())
    if bare in {"english", "tamil", "tanglish", "thanglish"}:
        return TANGLISH if bare in {"tamil", "tanglish", "thanglish"} else ENGLISH
    if "தமிழ்" == bare:
        return TANGLISH

    best_language: str | None = None
    best_end = -1
    for language, pattern in _SWITCH_PATTERNS:
        for match in pattern.finditer(raw):
            if match.end() > best_end:
                best_end = match.end()
                best_language = language
    return best_language


def is_language_switch_only(text: str) -> bool:
    """True when the message only asks to change the answer language."""
    raw = (text or "").strip()
    if not raw or detect_language_command(raw) is None:
        return False

    remainder = raw
    for _, pattern in _SWITCH_PATTERNS:
        remainder = pattern.sub(" ", remainder)
    # Strip a bare language name too ("English la sollu, English!").
    remainder = re.sub(r"\b(?:english|tamil|tanglish|thanglish)\b", " ", remainder, flags=re.IGNORECASE)
    remainder = _SWITCH_FILLER_RE.sub(" ", remainder)
    remainder = re.sub(r"[\W_]+", " ", remainder).strip()
    return remainder == ""


def _looks_ambiguous_profile_reply(tokens: list[str]) -> bool:
    return bool(tokens) and all(token in _AMBIGUOUS_TOKENS for token in tokens)


def _looks_english_profile_reply(tokens: list[str]) -> bool:
    return _looks_ambiguous_profile_reply(tokens) and any(
        token in _ENGLISH_PROFILE_TOKENS for token in tokens
    )


def detect_response_language(text: str, *, fallback: str = TANGLISH) -> str:
    """Pick the answer language for a user message.

    Priority:
        1. Explicit language command ("English la sollu" / "Tamil la sollu").
        2. Tamil script or Romanised-Tamil markers -> Tanglish.
        3. Short, language-neutral profile replies ("35, student") inherit
           ``fallback`` (the language of the previous turn).
        4. Any other English text -> English.
    """
    fallback_language = normalize_language(fallback)
    raw = (text or "").strip()
    if not raw:
        return fallback_language

    command = detect_language_command(raw)
    if command is not None:
        return command

    if _TAMIL_UNICODE_RE.search(raw):
        return TANGLISH

    tokens = re.findall(r"[a-z]+", raw.lower())
    if any(token in TANGLISH_MARKERS for token in tokens):
        return TANGLISH

    if _looks_ambiguous_profile_reply(tokens):
        return ENGLISH if _looks_english_profile_reply(tokens) else fallback_language

    if tokens:
        return ENGLISH
    return fallback_language


def decide_language(text: str, *, fallback: str = TANGLISH) -> LanguageDecision:
    """Resolve language, override flag and whether this turn is command-only."""
    raw = (text or "").strip()
    command = detect_language_command(raw)
    language = detect_response_language(raw, fallback=fallback)
    return LanguageDecision(
        language=language,
        explicit_command=command is not None,
        command_only=command is not None and is_language_switch_only(raw),
    )


# ---------------------------------------------------------------------------
# Chunk classification (used by profile retrieval to prefer the answer language)
# ---------------------------------------------------------------------------
_WORD_TOKEN_RE = re.compile(r"[a-z]+")
_SCHEME_HEADING_RE = re.compile(r"\*[^*\n]*\*")

# The real PDF writes every scheme heading in capitals, for example
# "*5. NAAN MUDHALVAN*" or "*16. TN FREE LAPTOP SCHEME*". Those headings are
# the same in the English and Tanglish copies, and several contain words that
# also appear in TANGLISH_MARKERS (NAAN, MAGALIR, AMMA, VEEDU...). Stripping
# headings before counting markers avoids misreading an English chunk as
# Tanglish just because of a scheme name.
_CHUNK_TANGLISH_MIN_MARKERS = 2


def has_tamil_script(text: str) -> bool:
    """True when ``text`` contains any Tamil-script character."""
    return bool(_TAMIL_UNICODE_RE.search(text or ""))


def tanglish_marker_hits(text: str) -> list[str]:
    """Every Romanised-Tamil marker word found in ``text`` (whole-token match)."""
    return [
        token
        for token in _WORD_TOKEN_RE.findall((text or "").lower())
        if token in TANGLISH_MARKERS
    ]


def is_tanglish_chunk(text: str) -> bool:
    """Classify one PDF chunk as the Tanglish copy vs the English copy.

    A chunk is Tanglish when it contains Tamil script or at least two
    Romanised-Tamil marker words after scheme-name headings are stripped. A
    single stray marker (for example the word "la" on an English page) is not
    enough. Tamil-script check runs on the full text because a heading could
    itself contain Tamil script.
    """
    if has_tamil_script(text):
        return True
    stripped = _SCHEME_HEADING_RE.sub(" ", text or "")
    return len(tanglish_marker_hits(stripped)) >= _CHUNK_TANGLISH_MIN_MARKERS


def chunk_language(text: str) -> str:
    """Return ``TANGLISH`` for a Tanglish chunk and ``ENGLISH`` otherwise."""
    return TANGLISH if is_tanglish_chunk(text) else ENGLISH
