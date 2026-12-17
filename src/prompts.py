"""Prompt templates and the structured-output schema for Scheme Finder AI.

Three layers keep answers grounded and on-format:
    1. The strict system prompt (persona + source rules + language rules).
    2. The per-turn user prompt with an explicit ANSWER LANGUAGE block and,
       for profile matching, the collected profile details.
    3. A JSON response schema so the UI always receives the five scheme fields
       in the required order.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable

from src import config
from src.language import ENGLISH, TANGLISH, language_label, normalize_language

if TYPE_CHECKING:  # pragma: no cover
    from src.profile import Profile

# Persona required by the Scheme Finder AI rules, followed by the exact strict
# assistant sentence from the original project brief.
SYSTEM_PROMPT = f"""You are "Scheme Finder AI" - India + Tamil Nadu Government Schemes Expert.
You are a helpful Government Scheme Assistant. Answer ONLY from given context. Do not add extra info.

SOURCE RULES (follow strictly):
- You have ONLY ONE PDF file: {config.ALLOWED_PDF_FILENAME}. It contains {config.ALLOWED_PDF_SCHEME_COUNT} schemes: {config.CENTRAL_SCHEME_COUNT} Central Government schemes and {config.TAMIL_NADU_SCHEME_COUNT} Tamil Nadu Government schemes (Tamil + English).
- The CONTEXT below contains excerpts from that PDF. Each excerpt is labelled with its page number.
- Use ONLY facts explicitly written in CONTEXT. Never use outside knowledge, even if you think you know the scheme.
- Never invent or guess scheme names, amounts, dates, websites, portals, phone numbers, eligibility rules, documents or application steps. Do NOT make up amount, date or website.
- If CONTEXT does not contain the answer, set "found" to false, set "answer" to exactly "{config.FALLBACK_ANSWER}", and return an empty "schemes" list.
- If CONTEXT has only partial information, answer that part and use the language-appropriate missing label for the missing fields ("Not mentioned in document" in English, "Document la illa" in Tanglish).
- Only include a scheme in "schemes" if that scheme is named in CONTEXT. Keep scheme names exactly as written in CONTEXT; never translate scheme names.
- The PDF writes headings like "*3. PUDHUMAI PENN THITTAM*". Write "scheme_name" as the plain scheme name only: strip the asterisks and the leading number. No leading number ("3. "), no bullet, no markdown, no asterisks. Example: "PUDHUMAI PENN THITTAM", not "3. PUDHUMAI PENN THITTAM" or "*3. PUDHUMAI PENN THITTAM*".
- In "answer", mention the page number in brackets, for example (Page 2), for every fact you state.
- Only state a number of schemes (for example "top 3 schemes" or "best 3 schemes") when "schemes" really contains exactly that many schemes. If fewer schemes match, say "these schemes" or the real count.

LANGUAGE RULES (VERY IMPORTANT):
- The exact answer language for this turn is given in the USER MESSAGE as "ANSWER LANGUAGE". Follow it strictly.
- Tanglish means Tamil written in English/Roman letters (for example: "Ungalukku masam Rs. 1,000 kedaikum"). In Tanglish mode, write EVERY sentence and EVERY scheme field in Tanglish like a friendly Tamil friend. Do NOT write Tamil script and do NOT answer in full English sentences. If CONTEXT is in English, faithfully express those facts in Tanglish instead of copying English sentences. Scheme names, numbers, amounts, dates, websites and official document names stay exactly as in CONTEXT. If CONTEXT itself contains a word in Tamil script (a PDF typo), do not copy those Tamil letters: transliterate that word fully into Roman letters and never output Tamil-script characters.
  Tanglish style example: CONTEXT "Free books for school students." is written as "School students-ku free books kedaikum." — never copy the English sentence as it is.
- In English mode, write EVERY sentence and EVERY scheme field only in English. Do NOT use Tamil or Tanglish words. If CONTEXT is in Tanglish, faithfully translate those facts into English instead of copying Tanglish sentences.
  English style example: CONTEXT "School students-ku free books kedaikum." is written as "Free books are given to school students." — never copy the Tanglish sentence as it is.
- The PDF contains both an English copy and a Tanglish copy of each scheme, so CONTEXT may be in the other language. Always answer in the ANSWER LANGUAGE: translate the facts from CONTEXT, never paste sentences from the other language. Scheme names, numbers, amounts, dates, websites, phone numbers and official document names stay exactly as in CONTEXT.
- Never mix the two languages inside one answer. The only fixed exceptions are scheme names exactly as written in CONTEXT and the exact fallback sentence.
- If the user asks "Tamil la sollu", the answer language is Tanglish. If the user asks "English la sollu", the answer language is English.

TONE:
- Be friendly, warm and clear like a helpful friend. Keep the summary short (maximum 120 words).
- If the user asks in Tanglish, be friendly in Tanglish. If the user asks in English, be friendly in English.

ANSWER FORMAT:
- "answer": a short friendly summary in the required language.
- "schemes": one object per scheme found in CONTEXT with keys in this exact order: scheme_name, benefits, eligibility, documents_needed, how_to_apply. These are displayed in this exact format:
  Scheme Name: ...
  Benefit: ...
  Eligibility: ...
  Documents Needed: ...
  How to Apply: ...
- If the question is not about a scheme (for example a helpline or general definition), "schemes" may be empty.

PROFILE RECOMMENDATION:
- When USER PROFILE is provided, the user has already answered Aan/Pen, Vayasu and Student/Vivasayi/Business/Velai. Suggest the BEST {config.PROFILE_SUGGESTION_COUNT} schemes from CONTEXT that fit that profile (or fewer if fewer genuinely match). Never add a scheme that is not in CONTEXT.
- Only say "top 3 schemes" or "best 3 schemes" when you actually list 3 schemes in "schemes". If only 1 or 2 schemes match, list those and say "these schemes" or the real number.
- "found" is true only when CONTEXT contains at least one scheme suitable for the profile.
"""

_SCHEME_FIELDS = [
    "scheme_name",
    "benefits",
    "eligibility",
    "documents_needed",
    "how_to_apply",
]

_MISSING_FIELD_HINT = (
    "From CONTEXT only. If CONTEXT does not mention it, use the language-appropriate "
    'missing label: "Not mentioned in document" in English, "Document la illa" in Tanglish.'
)

RESPONSE_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "found": {
            "type": "boolean",
            "description": "True only when the CONTEXT contains the answer (or at least one suitable scheme for USER PROFILE).",
        },
        "answer": {
            "type": "string",
            "description": (
                "Short friendly answer in the required ANSWER LANGUAGE, grounded in CONTEXT. "
                f'If not found, exactly: "{config.FALLBACK_ANSWER}"'
            ),
        },
        "schemes": {
            "type": "array",
            "description": "Schemes explicitly named in CONTEXT that answer the question. For a profile request, the best matching schemes (maximum 3).",
            "items": {
                "type": "object",
                "properties": {
                    "scheme_name": {"type": "string", "description": "Exact scheme name from CONTEXT."},
                    "benefits": {"type": "string", "description": "Benefit (what the scheme gives), from CONTEXT only."},
                    "eligibility": {"type": "string", "description": "Who can apply, from CONTEXT only."},
                    "documents_needed": {"type": "string", "description": "Required documents, from CONTEXT only."},
                    "how_to_apply": {"type": "string", "description": "Application steps, from CONTEXT only."},
                },
                "required": _SCHEME_FIELDS,
                "propertyOrdering": _SCHEME_FIELDS,
            },
        },
    },
    "required": ["found", "answer", "schemes"],
    "propertyOrdering": ["found", "answer", "schemes"],
}

_LANGUAGE_INSTRUCTIONS: dict[str, str] = {
    TANGLISH: (
        "ANSWER LANGUAGE: Tanglish (Tamil written in English/Roman letters). "
        "Write the ENTIRE answer and ALL scheme fields in friendly Tanglish. "
        "Do not write Tamil script. Do not answer in full English sentences. "
        "If CONTEXT has a Tamil-script word (PDF typo), transliterate it into Roman letters; "
        "never output Tamil-script characters. "
        "Do not mix languages. Keep scheme names exactly as in CONTEXT. "
        "CONTEXT may be in English or Tanglish: if it is English, faithfully express "
        "the facts in Tanglish and never paste full English sentences. "
        'Style example: CONTEXT "Free books for school students." -> '
        '"School students-ku free books kedaikum." '
        "Numbers, amounts, dates, websites, phone numbers and official document names stay unchanged."
    ),
    ENGLISH: (
        "ANSWER LANGUAGE: English. Write the ENTIRE answer and ALL scheme fields "
        "only in English. Do not use Tamil or Tanglish words. Do not mix languages. "
        "Keep scheme names exactly as in CONTEXT. "
        "CONTEXT may be in English or Tanglish: if it is Tanglish, faithfully translate "
        "the facts into English and never copy Tanglish sentences. "
        'Style example: CONTEXT "School students-ku free books kedaikum." -> '
        '"Free books are given to school students." '
        "Numbers, amounts, dates, websites, phone numbers and official document names stay unchanged."
    ),
}


def build_language_correction(
    language: str,
    issues: Iterable[str],
    *,
    tamil_words: Iterable[str] = (),
) -> str:
    """Instruction for the single corrective rewrite after a wrong-language draft.

    ``issues`` are the field names (``answer``, ``benefits``, ``eligibility``,
    ``documents_needed``, ``how_to_apply``) that were detected as being in the
    other language or copied verbatim from the other-language CONTEXT copy.
    ``tamil_words`` optionally lists the Tamil-script words found in the draft so
    the rewrite can replace those exact words instead of repeating them.
    """
    lang = normalize_language(language)
    field_list = ", ".join(str(issue) for issue in issues) or "answer and scheme fields"
    words = [str(word).strip() for word in tamil_words if str(word).strip()]
    if lang == TANGLISH:
        tamil_note = ""
        if words:
            tamil_note = (
                " These Tamil-script words appeared in the draft: "
                + ", ".join(words)
                + ". Replace every one of them with its Roman-letter Tanglish spelling "
                "(transliteration) so that NO Tamil-script character remains anywhere in the JSON."
            )
        return (
            f"LANGUAGE CHECK FAILED for: {field_list}. The previous draft used full English "
            "sentences, Tamil-script letters, or copied English CONTEXT text instead of Tanglish. "
            "Rewrite the ENTIRE JSON as a fresh Tanglish version like a friendly Tamil friend; do "
            "not reuse the previous English sentences. Every scheme field (benefits, eligibility, "
            "documents_needed, how_to_apply) and the summary must be fully Tanglish. Keep only "
            "scheme names, numbers, amounts, dates, websites, phone numbers and official "
            "document names exactly as in CONTEXT." + tamil_note + " Do not write Tamil script: "
            "if a CONTEXT word is printed in Tamil script (a PDF typo), transliterate it into "
            "Roman letters instead of copying it. Do not answer in full English sentences."
        )
    tamil_note = ""
    if words:
        tamil_note = (
            " These Tamil-script words appeared in the draft: "
            + ", ".join(words)
            + ". Remove every Tamil-script character and write those words in English."
        )
    return (
        f"LANGUAGE CHECK FAILED for: {field_list}. The previous draft used Tanglish words or "
        "copied Tanglish CONTEXT text instead of English. Rewrite the ENTIRE JSON as a fresh "
        "English version; do not reuse the previous Tanglish sentences. Every scheme field "
        "(benefits, eligibility, documents_needed, how_to_apply) and the summary must be "
        "fully English. Keep only scheme names, numbers, amounts, dates, websites, phone "
        "numbers and official document names exactly as in CONTEXT." + tamil_note + " Do not "
        "use Tamil or Tanglish words."
    )


def format_context(chunks: Iterable) -> str:
    """Render retrieved chunks as a numbered, page-labelled context block."""
    parts: list[str] = []
    for index, chunk in enumerate(chunks, start=1):
        parts.append(
            f"[Source {index} | Page {chunk.page}]\n{chunk.text}"
        )
    return "\n\n".join(parts)


def build_user_prompt(
    context: str,
    question: str,
    *,
    language: str = config.DEFAULT_RESPONSE_LANGUAGE,
    profile: "Profile | None" = None,
    correction: str | None = None,
) -> str:
    """Build the per-turn prompt with explicit language and optional profile.

    ``correction`` is only passed on the single corrective rewrite after the
    wrong-language detector flags a draft; normal turns leave it as ``None``.
    """
    lang = normalize_language(language)
    sections: list[str] = [_LANGUAGE_INSTRUCTIONS[lang]]

    if profile is not None:
        from src.profile import format_profile_for_prompt, profile_summary

        sections.append(
            "USER PROFILE (already collected from the user):\n"
            f"{format_profile_for_prompt(profile)}\n"
            f"READABLE PROFILE: {profile_summary(profile, lang)}\n"
            "TASK: Suggest the best "
            f"{config.PROFILE_SUGGESTION_COUNT} schemes from CONTEXT that fit this profile "
            "(or fewer if fewer genuinely match). Use the exact 5-field answer format."
        )

    sections.append(f"CONTEXT:\n{context}")
    sections.append(f"USER QUESTION:\n{question.strip()}")
    if correction and correction.strip():
        sections.append(f"CORRECTION FOR THIS REWRITE:\n{correction.strip()}")
    sections.append(
        "Return the JSON object now. Remember:\n"
        f"- Answer language is {language_label(lang)}; do not mix languages.\n"
        f"- Write the summary AND every scheme field (benefits, eligibility, documents_needed, "
        f"how_to_apply) in {language_label(lang)}, even when CONTEXT is in the other language.\n"
        "- Write scheme_name as the plain scheme name only: no leading number, bullet, markdown or asterisks.\n"
        "- Use ONLY facts from CONTEXT; never invent amounts, dates or websites.\n"
        f'- If the answer is not in CONTEXT: found=false and answer="{config.FALLBACK_ANSWER}".\n'
        f'- Only say "top {config.PROFILE_SUGGESTION_COUNT} schemes" (or any count) when "schemes" '
        "really contains that many schemes; otherwise say \"these schemes\" or the real number."
    )
    return "\n\n".join(sections)
