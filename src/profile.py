"""Profile intake for rule 6: "Enakku enna scheme kedaikum?"

When the user asks what scheme they can get, Scheme Finder AI collects three
details before suggesting the best 3 schemes from the single PDF:

    1. Aan / Pen?                              (gender)
    2. Vayasu enna?                            (age)
    3. Student / Vivasayi / Business / Velai?  (occupation)

Everything here is pure and deterministic so it can be unit-tested without
calling the NVIDIA API.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from src import config
from src.language import ENGLISH, TANGLISH

PROFILE_FIELDS: tuple[str, ...] = ("gender", "age", "occupation")
GENDERS: tuple[str, ...] = ("male", "female")
OCCUPATIONS: tuple[str, ...] = ("student", "farmer", "business", "employed")

GENDER_LABELS: dict[str, dict[str, str]] = {
    "male": {TANGLISH: "Aan", ENGLISH: "Male"},
    "female": {TANGLISH: "Pen", ENGLISH: "Female"},
}
OCCUPATION_LABELS: dict[str, dict[str, str]] = {
    "student": {TANGLISH: "Student", ENGLISH: "Student"},
    "farmer": {TANGLISH: "Vivasayi", ENGLISH: "Farmer"},
    "business": {TANGLISH: "Business", ENGLISH: "Business"},
    "employed": {TANGLISH: "Velai", ENGLISH: "Employed"},
}


@dataclass
class Profile:
    gender: str | None = None
    age: int | None = None
    occupation: str | None = None

    def __post_init__(self) -> None:
        if self.gender not in (None, *GENDERS):
            self.gender = None
        if self.occupation not in (None, *OCCUPATIONS):
            self.occupation = None
        if self.age is not None:
            try:
                age = int(self.age)
            except (TypeError, ValueError):
                age = None
            self.age = age if age is not None and 1 <= age <= 120 else None

    def is_complete(self) -> bool:
        return all(value is not None for value in (self.gender, self.age, self.occupation))

    def missing_fields(self) -> tuple[str, ...]:
        values = {"gender": self.gender, "age": self.age, "occupation": self.occupation}
        return tuple(field for field in PROFILE_FIELDS if values[field] is None)

    def merge(self, other: "Profile") -> "Profile":
        return Profile(
            gender=other.gender if other.gender is not None else self.gender,
            age=other.age if other.age is not None else self.age,
            occupation=other.occupation if other.occupation is not None else self.occupation,
        )

    def to_dict(self) -> dict[str, object]:
        return {"gender": self.gender, "age": self.age, "occupation": self.occupation}

    @classmethod
    def from_dict(cls, data: dict | None) -> "Profile":
        if not isinstance(data, dict):
            return cls()
        return cls(gender=data.get("gender"), age=data.get("age"), occupation=data.get("occupation"))


# ---------------------------------------------------------------------------
# Intent detection
# ---------------------------------------------------------------------------
_TANGLISH_INTENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # "Enakku enna scheme kedaikum?", "Enakku entha scheme kidaikkum?"
    re.compile(
        r"\b(?:enakku|enaku|ennakku|yenakku)\b[^.?!\n]{0,35}"
        r"\b(?:enna|entha|endha|ethu|edhu|yethu)\b[^.?!\n]{0,15}\bschemes?\b[^.?!\n]{0,25}"
        r"\b(?:kedaikum|kidaikum|kedaikkum|kidaikkum|kedaikuma|kidaikuma|kittum|kittuma)\b",
        re.IGNORECASE,
    ),
    # "Enna scheme enakku kedaikum?"
    re.compile(
        r"\b(?:enna|entha|endha|ethu|edhu)\s+schemes?\s+(?:enakku|enaku|ennakku)\b"
        r"[^.?!\n]{0,15}\b(?:kedaikum|kidaikum|kedaikkum|kidaikkum|kittum)\b",
        re.IGNORECASE,
    ),
    # "Enakku enna scheme iruku?" (the question directly follows "enakku")
    re.compile(
        r"\b(?:enakku|enaku|ennakku|yenakku)\s+(?:enna|entha|endha|ethu|edhu)\s+"
        r"schemes?\s+(?:iruku|irukka|irukku)\b",
        re.IGNORECASE,
    ),
)

_ENGLISH_INTENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:what|which|best)\s+schemes?\b[^.?!\n]{0,40}"
        r"\b(?:can|will|would|could)\s+i\s+(?:get|avail|apply|receive|be eligible)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:what|which)\s+schemes?\b[^.?!\n]{0,30}"
        r"\b(?:am i|i am|are)\s+(?:eligible|suitable|best)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:what|which)\s+schemes?\b[^.?!\n]{0,30}\bfor me\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\bschemes?\b[^.?!\n]{0,20}"
        r"\b(?:for me|suitable for me|matching my profile|that i (?:can|will) get|i am eligible for)\b",
        re.IGNORECASE,
    ),
    re.compile(r"\bam i eligible for\b[^.?!\n]{0,20}\bschemes?\b", re.IGNORECASE),
    re.compile(
        r"\b(?:suggest|recommend|find|show|list)\b[^.?!\n]{0,25}\bschemes?\b[^.?!\n]{0,25}"
        r"\b(?:for me|to me|matching my profile|that suit me)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:suggest|recommend)\s+(?:me\s+)?(?:the\s+)?(?:best\s+)?(?:3\s+)?schemes?\s*[?.!]*$",
        re.IGNORECASE,
    ),
)


def is_profile_intent(text: str) -> bool:
    """True when the user is asking "which schemes can I get?" (rule 6)."""
    raw = " ".join((text or "").split())
    if not raw:
        return False
    return any(pattern.search(raw) for pattern in _TANGLISH_INTENT_PATTERNS) or any(
        pattern.search(raw) for pattern in _ENGLISH_INTENT_PATTERNS
    )


# ---------------------------------------------------------------------------
# Detail extraction
# ---------------------------------------------------------------------------
_MALE_RE = re.compile(
    r"\b(?:aan|aanu|aambalai|aambala|aambalayan|paiyan|payyan|male|man|boy)\b",
    re.IGNORECASE,
)
_FEMALE_RE = re.compile(
    r"\b(?:pen|ponnu|ponnuku|pombala|pombalai|magal|magalir|ammai|female|woman|girl)\b",
    re.IGNORECASE,
)

_AGE_AFTER_LABEL_RE = re.compile(
    r"\b(?:age|aged|vayasu|vayathu)\b\D{0,8}(\d{1,3})\b",
    re.IGNORECASE,
)
_AGE_BEFORE_UNIT_RE = re.compile(
    r"\b(\d{1,3})\s*(?:years?(?:\s+old)?|yrs?(?:\s+old)?|vayasu|vayathu)\b",
    re.IGNORECASE,
)
_STANDALONE_NUMBER_RE = re.compile(
    r"(?<![\d.])(\d{1,3})(?!\s*(?:st|nd|rd|th)\b)(?![\d.%])",
    re.IGNORECASE,
)

_OCCUPATION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "business",
        re.compile(
            r"\b(?:business|vyabaram|vyabar|vyapar|entrepreneur|shop|kadai|trader|trade|"
            r"self[\s-]?employed|self[\s-]?employment)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "student",
        re.compile(
            r"\b(?:student|studying|study|padik\w*|padich\w*|padipu|padippu|college|school|"
            r"12th|10th|degree|graduate|graduation|engineering|polytechnic|scholarship)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "farmer",
        re.compile(
            r"\b(?:vivasay\w*|farmer|farming|agriculture|uzhav\w*|kisan|cultivat\w*)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "employed",
        re.compile(
            r"\b(?:velai\w*|vela|job|employed|employee|worker|coolie|salaried|labou?r|"
            r"teacher|driver|office|private\s+job|government\s+job|govt\.?\s+job)\b",
            re.IGNORECASE,
        ),
    ),
)


def _valid_age(value: str | int) -> int | None:
    try:
        age = int(value)
    except (TypeError, ValueError):
        return None
    return age if 1 <= age <= 120 else None


def _extract_gender(text: str) -> str | None:
    male = bool(_MALE_RE.search(text))
    female = bool(_FEMALE_RE.search(text))
    if male and not female:
        return "male"
    if female and not male:
        return "female"
    return None


def _extract_age(text: str) -> int | None:
    for pattern in (_AGE_AFTER_LABEL_RE, _AGE_BEFORE_UNIT_RE):
        for match in pattern.finditer(text):
            age = _valid_age(match.group(1))
            if age is not None:
                return age
    for match in _STANDALONE_NUMBER_RE.finditer(text):
        age = _valid_age(match.group(1))
        if age is not None:
            return age
    return None


def _extract_occupation(text: str) -> str | None:
    candidates: list[tuple[int, int, str]] = []
    for occupation, pattern in _OCCUPATION_PATTERNS:
        for match in pattern.finditer(text):
            # Earliest mention wins; for ties the longer phrase wins
            # ("self employed" -> business, not employed).
            candidates.append((match.start(), -len(match.group(0)), occupation))
    if not candidates:
        return None
    candidates.sort()
    return candidates[0][2]


def extract_profile(text: str) -> Profile:
    """Extract any of gender / age / occupation mentioned in a message."""
    raw = (text or "").strip()
    if not raw:
        return Profile()
    return Profile(
        gender=_extract_gender(raw),
        age=_extract_age(raw),
        occupation=_extract_occupation(raw),
    )


# ---------------------------------------------------------------------------
# Prompt / UI text helpers
# ---------------------------------------------------------------------------
_PROFILE_QUESTIONS: dict[str, dict[str, str]] = {
    TANGLISH: {
        "gender": "Aan / Pen?",
        "age": "Vayasu enna?",
        "occupation": "Student / Vivasayi / Business / Velai?",
    },
    ENGLISH: {
        "gender": "Male / Female?",
        "age": "What is your age?",
        "occupation": "Student / Farmer / Business / Employed?",
    },
}


def profile_questions_text(profile: Profile, language: str = TANGLISH) -> str:
    """Friendly message asking for the missing profile details."""
    lang = language if language in (TANGLISH, ENGLISH) else TANGLISH
    missing = profile.missing_fields()
    if not missing:
        missing = PROFILE_FIELDS

    questions = _PROFILE_QUESTIONS[lang]
    lines = [f"{index}. {questions[field]}" for index, field in enumerate(missing, start=1)]

    if lang == ENGLISH:
        if len(missing) == len(PROFILE_FIELDS):
            intro = "Sure! To find the best schemes for you, tell me these 3 details:"
            outro = "Once you share these, I'll suggest the best 3 schemes from the PDF."
        else:
            intro = "Almost there! Please share these remaining details:"
            outro = "Then I'll suggest the best 3 schemes from the PDF for you."
    else:
        if len(missing) == len(PROFILE_FIELDS):
            intro = "Sari! Ungalukku best scheme kandupidikka, indha 3 details sollunga:"
            outro = "Ella details um kudutha, PDF la irundhu best 3 schemes suggest panren."
        else:
            intro = "Super! Innum indha details sollunga:"
            outro = "Appuram PDF la irundhu best 3 schemes suggest panren."

    return "\n".join([intro, *lines, "", outro])


def profile_summary(profile: Profile, language: str = TANGLISH) -> str:
    """Short profile string for captions/records, e.g. 'Aan · 35 · Vivasayi'."""
    lang = language if language in (TANGLISH, ENGLISH) else TANGLISH
    parts: list[str] = []
    if profile.gender:
        parts.append(GENDER_LABELS[profile.gender][lang])
    if profile.age is not None:
        parts.append(f"{profile.age} vayasu" if lang == TANGLISH else f"{profile.age} years")
    if profile.occupation:
        parts.append(OCCUPATION_LABELS[profile.occupation][lang])
    return " · ".join(parts)


def format_profile_for_prompt(profile: Profile) -> str:
    """Profile block sent to NVIDIA, with English + Tanglish labels."""
    lines: list[str] = []
    if profile.gender:
        lines.append(
            f"- Gender: {GENDER_LABELS[profile.gender][ENGLISH]} "
            f"({GENDER_LABELS[profile.gender][TANGLISH]})"
        )
    if profile.age is not None:
        lines.append(f"- Age: {profile.age}")
    if profile.occupation:
        lines.append(
            f"- Occupation: {OCCUPATION_LABELS[profile.occupation][ENGLISH]} "
            f"({OCCUPATION_LABELS[profile.occupation][TANGLISH]})"
        )
    return "\n".join(lines)


def build_profile_query(profile: Profile) -> str:
    """English semantic-search query used to retrieve candidate schemes.

    The single PDF contains both Central and Tamil Nadu schemes, and the TN
    entries are short, so the query always names "Tamil Nadu" and spells out
    the concrete words used in the Benefit/Eligibility lines. That keeps
    profile-relevant schemes such as PUDHUMAI PENN THITTAM, NAAN MUDHALVAN and
    TN FREE LAPTOP SCHEME inside the candidate pool for the profile matcher.
    """
    gender_terms = {
        "male": "male boy men",
        "female": "female girl women women welfare",
    }
    occupation_terms = {
        "student": "student scholarship college education monthly money free laptop skill training loan",
        "farmer": "farmer agriculture farming land crops subsidy loan insurance pension",
        "business": "business shop small business loan mudra startup vendor",
        "employed": "employed job salary labour pension insurance loan worker",
    }
    working_woman = profile.gender == "female" and profile.occupation == "employed"

    pieces = ["Government scheme for"]
    if working_woman:
        # "working women" instead of the generic female terms keeps women's
        # employment schemes (hostel, savings) in the pool.
        pieces.append("working women")
    elif profile.gender:
        pieces.append(gender_terms[profile.gender])
    if profile.age is not None:
        pieces.append(f"age {profile.age} years")
    pieces.append("Tamil Nadu")
    if profile.occupation:
        pieces.append(occupation_terms[profile.occupation])
    if working_woman:
        pieces.append("working women hostel mahila savings")
    return " ".join(pieces)


def recommend_intro(profile: Profile, language: str = TANGLISH) -> str:
    """Caption shown above profile-based recommendations."""
    summary = profile_summary(profile, language)
    if language == ENGLISH:
        return f"🎯 Best {config.PROFILE_SUGGESTION_COUNT} schemes from the PDF for your profile: {summary}"
    return f"🎯 Unga profile ku PDF la irundhu best {config.PROFILE_SUGGESTION_COUNT} schemes: {summary}"
