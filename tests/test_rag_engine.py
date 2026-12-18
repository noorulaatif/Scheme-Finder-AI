"""Tests for retrieval, structured parsing, the fallback rule and grounding."""

from __future__ import annotations

import json
from types import SimpleNamespace

from src import config
from src.document_processor import Chunk
from src.profile import Profile
from src.prompts import build_language_correction
from src.rag_engine import (
    RAGEngine,
    clean_scheme_name,
    contains_fallback,
    find_wrong_language_fields,
    is_grounded,
    parse_json_response,
)
from src.vector_store import NumpyVectorStore

RELEVANT_TEXT = (
    "Moovalur Ramamirtham Ammaiyar Higher Education Assurance Scheme (Pudhumai Penn). "
    "Eligibility: Girls who studied Classes 6 to 12 in Tamil Nadu government schools and "
    "are enrolled in higher education. Benefits: Rs. 1,000 per month. Documents Needed: "
    "Aadhaar card, bank passbook, mark sheets and admission proof. How to Apply: Apply "
    "through the college office."
)
UNRELATED_TEXT = "The Chief Minister's Health Helpline number is 104 for medical assistance."


class FakeEmbedder:
    model_name = "fake-embedder"
    dimension = 3

    def __init__(self, vector: list[float]) -> None:
        self.vector = vector

    def embed_query(self, text: str) -> list[float]:
        return list(self.vector)


def make_store() -> NumpyVectorStore:
    store = NumpyVectorStore()
    chunks = [
        Chunk(chunk_id="c1", text=RELEVANT_TEXT, page=2, chunk_index=1, char_start=0, char_end=len(RELEVANT_TEXT)),
        Chunk(chunk_id="c2", text=UNRELATED_TEXT, page=4, chunk_index=5, char_start=0, char_end=len(UNRELATED_TEXT)),
    ]
    store.add(chunks, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    return store


class RecordingStore(NumpyVectorStore):
    """NumPy store that records the top_k requested for every search."""

    def __init__(self) -> None:
        super().__init__()
        self.search_calls: list[int] = []

    def search(self, query_embedding, top_k):
        self.search_calls.append(top_k)
        return super().search(query_embedding, top_k)


class FakeClient:
    def __init__(self, response) -> None:
        # A single response object or a sequence of responses (retry tests).
        self.responses = list(response) if isinstance(response, (list, tuple)) else [response]
        self.calls: list[dict] = []
        # Mock the OpenAI client structure: client.chat.completions.create
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        index = min(len(self.calls) - 1, len(self.responses) - 1)
        return self.responses[index]


def make_response(payload, *, prompt_tokens=100, output_tokens=50, thoughts=0, finish_reason="STOP"):
    text = payload if isinstance(payload, str) else json.dumps(payload)
    usage = SimpleNamespace(
        prompt_tokens=prompt_tokens,
        completion_tokens=output_tokens,
        total_tokens=prompt_tokens + output_tokens + thoughts,
    )
    # OpenAI response format: ChatCompletion with choices containing message.content
    return SimpleNamespace(
        choices=[SimpleNamespace(
            message=SimpleNamespace(content=text),
            finish_reason=finish_reason,
        )],
        usage=usage,
    )


def grounded_payload() -> dict:
    return {
        "found": True,
        "answer": "Pudhumai Penn gives Rs. 1,000 per month to eligible girls (Page 2).",
        "schemes": [
            {
                "scheme_name": "Pudhumai Penn",
                "eligibility": "Girls who studied Classes 6 to 12 in government schools.",
                "benefits": "Rs. 1,000 per month.",
                "documents_needed": "Aadhaar card, bank passbook, mark sheets.",
                "how_to_apply": "Apply through the college office.",
            }
        ],
    }


def tanglish_payload() -> dict:
    return {
        "found": True,
        "answer": "Pudhumai Penn scheme la college padikura ponnugalukku masam Rs. 1,000 kedaikum (Page 2).",
        "schemes": [
            {
                "scheme_name": "Pudhumai Penn",
                "benefits": "College padikura ponnugalukku masam Rs. 1,000 kedaikum (Page 2).",
                "eligibility": "Tamil Nadu Govt school la 6th to 12th padicha ponnugal (Page 2).",
                "documents_needed": "Aadhaar card, bank passbook, mark sheets (Page 2).",
                "how_to_apply": "College office la apply pannunga (Page 2).",
            }
        ],
    }


def english_fields_payload() -> dict:
    """Tanglish summary but English scheme fields copied from the English PDF copy."""
    return {
        "found": True,
        "answer": "Indha scheme unga ku useful (Page 2).",
        "schemes": [
            {
                "scheme_name": "3. Pudhumai Penn",
                "benefits": "Rs. 1,000 per month for girls studying in college (Page 2).",
                "eligibility": "Girls who studied Classes 6 to 12 in government schools (Page 2).",
                "documents_needed": "Aadhaar card, bank passbook, mark sheets (Page 2).",
                "how_to_apply": "College office la apply pannunga (Page 2).",
            }
        ],
    }


def make_engine(response, *, vector=None, store=None, document_chunks=None):
    client = FakeClient(response)
    engine = RAGEngine(
        model="nvidia/nemotron-3-ultra",
        embedder=FakeEmbedder(vector or [1.0, 0.0, 0.0]),
        store=store if store is not None else make_store(),
        client=client,
        document_chunks=document_chunks,
    )
    return engine, client


def _chunk(chunk_id: str, text: str, page: int, chunk_index: int) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        text=text,
        page=page,
        chunk_index=chunk_index,
        char_start=0,
        char_end=len(text),
    )


def test_grounded_answer_uses_only_retrieved_context() -> None:
    # The standard payload is English, so this turn must be an English turn
    # (a Tanglish turn would trigger the corrective language rewrite).
    engine, client = make_engine(make_response(grounded_payload()))
    answer = engine.answer(
        "What scholarship can I get after 12th?",
        language="english",
        top_k=1,
        temperature=0.2,
        max_output_tokens=700,
    )

    assert len(client.calls) == 1
    assert answer.found is True
    assert answer.answer.startswith("Pudhumai Penn")
    assert len(answer.schemes) == 1
    assert answer.schemes[0].scheme_name == "Pudhumai Penn"
    assert [source.page for source in answer.sources] == [2]
    assert answer.usage.prompt_tokens == 100
    assert answer.usage.total_tokens == 150

    # Only the top-1 retrieved chunk may be sent to the model.
    # OpenAI API: messages[0] is system, messages[1] is user prompt
    sent_messages = client.calls[0]["messages"]
    sent_prompt = sent_messages[1]["content"]
    assert "Pudhumai Penn" in sent_prompt
    assert "[Source 1 | Page 2]" in sent_prompt
    assert "Health Helpline" not in sent_prompt

    sent_system = sent_messages[0]["content"]
    assert sent_system.startswith(
        'You are "Scheme Finder AI" - India + Tamil Nadu Government Schemes Expert.'
    )
    assert (
        "You are a helpful Government Scheme Assistant. Answer ONLY from given context. Do not add extra info."
        in sent_system
    )
    assert "ALL_SCHEMES_FINAL.pdf" in sent_system
    assert client.calls[0]["temperature"] == 0.2
    assert client.calls[0]["max_tokens"] == 700
    assert client.calls[0]["response_format"] == {"type": "json_object"}


def test_english_question_sends_english_answer_language_block() -> None:
    engine, client = make_engine(make_response(grounded_payload()))
    answer = engine.answer("What scholarship can I get after 12th?", language="english", top_k=1)

    assert answer.language == "english"
    assert len(client.calls) == 1
    prompt = client.calls[0]["messages"][1]["content"]
    assert "ANSWER LANGUAGE: English." in prompt
    assert "ANSWER LANGUAGE: Tanglish" not in prompt
    assert "Do not use Tamil or Tanglish words." in prompt
    # The PDF has English + Tanglish copies, so context may be in the other language.
    assert "CONTEXT may be in English or Tanglish" in prompt
    assert "faithfully translate the facts into English" in prompt
    assert "never copy Tanglish sentences" in prompt
    assert "USER PROFILE" not in prompt


def test_tanglish_question_sends_tanglish_answer_language_block() -> None:
    engine, client = make_engine(make_response(tanglish_payload()))
    answer = engine.answer("12th mudichiten, enna scholarship kedaikum?", language="tanglish", top_k=1)

    assert answer.language == "tanglish"
    # A fully Tanglish payload passes the language check: no corrective retry.
    assert len(client.calls) == 1
    assert answer.warning is None
    prompt = client.calls[0]["messages"][1]["content"]
    assert "ANSWER LANGUAGE: Tanglish" in prompt
    assert "Do not write Tamil script." in prompt
    assert "Do not answer in full English sentences." in prompt
    assert "CONTEXT may be in English or Tanglish" in prompt
    assert "faithfully express the facts in Tanglish" in prompt
    assert "never paste full English sentences" in prompt
    assert "transliterate it into Roman letters" in prompt
    assert "never output Tamil-script characters" in prompt
    assert "CORRECTION FOR THIS REWRITE:" not in prompt
    assert "School students-ku free books kedaikum." in prompt


def test_profile_mode_includes_profile_block_and_caps_to_three_schemes() -> None:
    # Distinct but grounded names so none are deduplicated before the cap.
    payload = {
        "found": True,
        "answer": "Indha 4 schemes unga profile ku match aagum (Page 2).",
        "schemes": [
            {
                "scheme_name": f"Pudhumai Penn {index}",
                "benefits": f"Benefit {index}",
                "eligibility": "Eligibility",
                "documents_needed": "Aadhaar",
                "how_to_apply": "College office",
            }
            for index in range(4)
        ],
    }

    engine, client = make_engine(make_response(payload))
    answer = engine.answer(
        "Enakku enna scheme kedaikum?",
        language="tanglish",
        profile=Profile(gender="female", age=18, occupation="student"),
        retrieval_query="Government scheme for female girl women age 18 years Tamil Nadu student",
        top_k=3,
    )

    assert answer.found is True
    assert len(answer.schemes) == 3
    assert len(client.calls) == 1
    prompt = client.calls[0]["messages"][1]["content"]
    assert "USER PROFILE (already collected from the user):" in prompt
    assert "- Gender: Female (Pen)" in prompt
    assert "- Age: 18" in prompt
    assert "- Occupation: Student (Student)" in prompt
    assert "Suggest the best 3 schemes from CONTEXT" in prompt
    assert "Showing only the best 3 schemes" in (answer.warning or "")


def test_missing_fields_use_language_appropriate_label() -> None:
    payload = {
        "found": True,
        "answer": "Pudhumai Penn pathi indha thagaval kedaikkum (Page 2).",
        "schemes": [
            {
                "scheme_name": "Pudhumai Penn",
                "benefits": "Rs. 1,000 per month",
                "eligibility": "",
                "documents_needed": "",
                "how_to_apply": "",
            }
        ],
    }
    engine, _ = make_engine(make_response(payload))
    answer = engine.answer("Pudhumai Penn scheme?", language="tanglish", top_k=1)
    scheme = answer.schemes[0]
    assert scheme.benefits == "Rs. 1,000 per month"
    assert scheme.eligibility == "Document la illa"
    assert scheme.documents_needed == "Document la illa"
    assert scheme.how_to_apply == "Document la illa"
    assert list(scheme.to_dict().keys()) == [
        "scheme_name",
        "benefits",
        "eligibility",
        "documents_needed",
        "how_to_apply",
    ]

    payload["schemes"][0]["eligibility"] = ""
    payload["schemes"][0]["documents_needed"] = ""
    engine_en, _ = make_engine(make_response(payload))
    answer_en = engine_en.answer("Pudhumai Penn scheme?", language="english", top_k=1)
    assert answer_en.schemes[0].eligibility == "Not mentioned in document"
    assert answer_en.schemes[0].documents_needed == "Not mentioned in document"


def test_found_false_returns_exact_fallback_sentence() -> None:
    payload = {"found": False, "answer": "Sorry, I could not find it.", "schemes": []}
    engine, _ = make_engine(make_response(payload))
    answer = engine.answer("Who won the 1998 world cup?")

    assert answer.found is False
    assert answer.answer == config.FALLBACK_ANSWER == "Indha thagaval document la illa"
    assert answer.schemes == []
    # Retrieved chunks are still exposed so the user can inspect them.
    assert len(answer.sources) == 1


def test_fallback_phrase_forces_found_false_even_if_model_says_true() -> None:
    payload = {"found": True, "answer": config.FALLBACK_ANSWER, "schemes": []}
    engine, _ = make_engine(make_response(payload))
    answer = engine.answer("Some unrelated question")
    assert answer.found is False
    assert answer.answer == config.FALLBACK_ANSWER


def test_hallucinated_scheme_name_is_removed_by_grounding_check() -> None:
    payload = {
        "found": True,
        "answer": "There is a special housing scheme for you (Page 2).",
        "schemes": [
            {
                "scheme_name": "Magic Free Housing Scheme",
                "eligibility": "Everyone",
                "benefits": "Free house",
                "documents_needed": "None",
                "how_to_apply": "Online",
            }
        ],
    }
    engine, client = make_engine(make_response(payload))
    answer = engine.answer("Enakku veedu kattanum", language="english")

    assert len(client.calls) == 1
    assert answer.found is True
    assert answer.schemes == []
    assert answer.grounded is False
    assert "Grounding check removed" in (answer.warning or "")
    assert "Magic Free Housing Scheme" in (answer.warning or "")


def test_truly_unrelated_query_is_gated_before_llm() -> None:
    # [0, 0, 1] is orthogonal to every stored vector, so cosine similarity is 0
    # and the threshold gate must answer without spending an LLM call.
    engine, client = make_engine(make_response(grounded_payload()), vector=[0.0, 0.0, 1.0])
    answer = engine.answer("Enakku veedu kattanum", similarity_threshold=0.5)

    assert answer.found is False
    assert answer.answer == config.FALLBACK_ANSWER
    assert answer.called_llm is False
    assert answer.sources == []
    assert client.calls == []
    assert answer.best_score == 0.0


def test_non_json_response_is_returned_as_raw_text_with_warning() -> None:
    engine, _ = make_engine(make_response("Pudhumai Penn gives Rs. 1,000 per month."))
    answer = engine.answer("Pudhumai Penn benefits?")
    assert answer.found is True
    assert "Pudhumai Penn" in answer.answer
    assert answer.schemes == []
    assert "non-JSON" in (answer.warning or "")
    assert answer.grounded is False


def test_max_tokens_finish_reason_adds_warning() -> None:
    engine, client = make_engine(make_response(grounded_payload(), finish_reason="MAX_TOKENS"))
    answer = engine.answer("Pudhumai Penn?", language="english")
    assert len(client.calls) == 1
    assert "Max Tokens" in (answer.warning or "")


def test_missing_label_from_model_is_localized_to_answer_language() -> None:
    payload = {
        "found": True,
        "answer": "Idho scheme details (Page 2).",
        "schemes": [
            {
                "scheme_name": "Pudhumai Penn",
                "benefits": "Rs. 1,000 per month",
                "eligibility": "Not mentioned in document",
                "documents_needed": "Not mentioned in the document",
                "how_to_apply": "Not mentioned in document",
            }
        ],
    }
    engine, _ = make_engine(make_response(payload))
    answer = engine.answer("Pudhumai Penn scheme?", language="tanglish", top_k=1)
    scheme = answer.schemes[0]
    assert scheme.eligibility == "Document la illa"
    assert scheme.documents_needed == "Document la illa"
    assert scheme.how_to_apply == "Document la illa"

    payload["schemes"][0]["eligibility"] = "Document la illa"
    payload["schemes"][0]["documents_needed"] = "Document la illa"
    engine_en, _ = make_engine(make_response(payload))
    answer_en = engine_en.answer("Pudhumai Penn scheme?", language="english", top_k=1)
    assert answer_en.schemes[0].eligibility == "Not mentioned in document"
    assert answer_en.schemes[0].documents_needed == "Not mentioned in document"
    assert answer_en.schemes[0].how_to_apply == "Not mentioned in document"


def test_parse_json_response_handles_fences() -> None:
    assert parse_json_response('```json\n{"found": true, "answer": "ok"}\n```') == {
        "found": True,
        "answer": "ok",
    }
    assert parse_json_response("not json at all") is None
    assert parse_json_response("") is None
    assert parse_json_response("[1, 2, 3]") is None


def test_contains_fallback_is_punctuation_insensitive() -> None:
    assert contains_fallback("Indha thagaval document la illa.")
    assert not contains_fallback("Indha thagaval document la irukku")


def test_is_grounded_heuristics() -> None:
    context = "The Chief Minister's Solar Powered Green House Scheme gives a free 300 sq ft house."
    assert is_grounded("CM's Solar Powered Green House Scheme", context)
    assert is_grounded("Solar Powered Green House", context)
    assert not is_grounded("Magic Free Housing Scheme", context)
    assert not is_grounded("", context)


# ---------------------------------------------------------------------------
# Scheme-name cleanup
# ---------------------------------------------------------------------------
def test_clean_scheme_name_strips_numbering_markdown_and_bullets() -> None:
    assert clean_scheme_name("15. MAHILA SAMMAN SAVINGS CERTIFICATE") == "MAHILA SAMMAN SAVINGS CERTIFICATE"
    assert clean_scheme_name("18) MISSION SHAKTI") == "MISSION SHAKTI"
    assert clean_scheme_name("*3. PUDHUMAI PENN THITTAM*") == "PUDHUMAI PENN THITTAM"
    assert clean_scheme_name("- 5. NAAN MUDHALVAN") == "NAAN MUDHALVAN"
    assert clean_scheme_name("• 16. TN FREE LAPTOP SCHEME") == "TN FREE LAPTOP SCHEME"
    assert clean_scheme_name('  "Pudhumai Penn".  ') == "Pudhumai Penn"
    # A trailing parenthetical is part of the real scheme name and is kept.
    assert clean_scheme_name("1. KALAIGNAR MAGALIR URIMAI THITTAM (TN)") == "KALAIGNAR MAGALIR URIMAI THITTAM (TN)"
    assert clean_scheme_name("   ") == ""


def test_numbered_scheme_name_is_cleaned_and_deduped_before_grounding() -> None:
    payload = grounded_payload()
    payload["schemes"][0]["scheme_name"] = "2. Pudhumai Penn"
    payload["schemes"].append(dict(payload["schemes"][0], scheme_name="*3. Pudhumai Penn*"))
    engine, client = make_engine(make_response(payload))
    answer = engine.answer("Pudhumai Penn scheme?", language="english", top_k=1)

    assert len(client.calls) == 1
    assert [scheme.scheme_name for scheme in answer.schemes] == ["Pudhumai Penn"]
    assert answer.warning is None


# ---------------------------------------------------------------------------
# Output-language detector
# ---------------------------------------------------------------------------
def test_find_wrong_language_fields_flags_english_prose_in_tanglish_mode() -> None:
    fields = {
        "answer": "Indha scheme unga ku useful (Page 2).",
        "benefits": "Rs. 1,000 per month for girls studying in college (Page 2).",
        "eligibility": "Girls who studied Classes 6 to 12 in government schools (Page 2).",
        # Document lists and amount-only phrases are language-neutral.
        "documents_needed": "Aadhaar card, bank passbook, mark sheets (Page 2).",
        "how_to_apply": "College office la apply pannunga (Page 2).",
    }
    issues = find_wrong_language_fields(fields, "tanglish", RELEVANT_TEXT)
    assert issues == ["benefits", "eligibility"]


def test_find_wrong_language_fields_flags_tanglish_prose_in_english_mode() -> None:
    fields = {
        "answer": "Pudhumai Penn gives Rs. 1,000 per month to eligible girls (Page 2).",
        "benefits": "Girls ku masam Rs. 1,000 kedaikum (Page 2).",
        "eligibility": "Girls who studied Classes 6 to 12 in government schools.",
        "documents_needed": "Aadhaar card, bank passbook, mark sheets.",
        "how_to_apply": "Apply through the college office.",
    }
    issues = find_wrong_language_fields(fields, "english", RELEVANT_TEXT)
    assert issues == ["benefits"]


def test_find_wrong_language_fields_ignores_marker_words_inside_scheme_names() -> None:
    context = (
        "*5. NAAN MUDHALVAN*\nBenefit: Free skill training for college students.\n"
        "*19. AMMA TWO WHEELER SCHEME*\nBenefit: Free scooter for women."
    )
    fields = {
        "answer": (
            "Students can get free skill training under NAAN MUDHALVAN, and women "
            "can get a free scooter under AMMA TWO WHEELER SCHEME."
        )
    }
    # NAAN and AMMA are Tanglish markers, but here they are part of scheme names.
    assert find_wrong_language_fields(fields, "english", context) == []


def test_english_mode_flags_copied_tanglish_sentence_with_single_marker() -> None:
    context = (
        "*3. PUDHUMAI PENN THITTAM*\n"
        "Benefit: College padikura ponnugalukku masam Rs.1000 kedaikum."
    )
    fields = {"benefits": "College padikura ponnugalukku masam Rs. 1,000 kedaikum."}
    # Only one marker word ("kedaikum"), but the sentence is copied from CONTEXT.
    assert find_wrong_language_fields(fields, "english", context) == ["benefits"]


def test_tanglish_mode_flags_verbatim_english_sentence_with_one_function_word() -> None:
    context = "*3. PUDHUMAI PENN THITTAM*\nBenefit: Free books for school students."
    fields = {"benefits": "Free books for school students."}
    assert find_wrong_language_fields(fields, "tanglish", context) == ["benefits"]


def test_tanglish_mode_flags_tamil_script_and_english_mode_flags_tamil_script() -> None:
    fields = {"answer": "இந்த திட்டம் மாணவர்களுக்கு உதவும்."}
    assert find_wrong_language_fields(fields, "tanglish", "") == ["answer"]
    assert find_wrong_language_fields(fields, "english", "") == ["answer"]


def test_tamil_script_copied_from_mixed_script_context_is_still_flagged() -> None:
    # The real PDF writes one Tanglish occupation in mixed script ("Thையல்").
    # Tanglish answers must transliterate it, not copy Tamil-script letters.
    context = "Eligibility: Thatpan, Kolusu, Thையல், Potter, Goldsmith pola 18 thozhil seibavargal."
    copied = {"eligibility": "Thatpan, Kolusu, Thையல், Potter pola thozhil seibavargal."}
    assert find_wrong_language_fields(copied, "tanglish", context) == ["eligibility"]
    fixed = {"eligibility": "Thatpan, Kolusu, Thaiyal, Potter pola thozhil seibavargal."}
    assert find_wrong_language_fields(fixed, "tanglish", context) == []


def test_tanglish_url_in_how_to_apply_is_not_flagged_as_english() -> None:
    # Real PDF style: the Tanglish copy has a URL and the answer adds Tanglish
    # words that are not in TANGLISH_MARKERS. "in" inside "wcd.nic.in" must not
    # count as an English function word.
    context = (
        "*17. WORKING WOMEN HOSTEL*\n"
        "Benefit: Velai paakra pengaluku cheap-a safe-a hostel.\n"
        "How to Apply: http://wcd.nic.in\n"
    )
    fields = {
        "how_to_apply": "http://wcd.nic.in mukbariyin vazhiye apply seyyalam (Page 10).",
        "benefits": "Velai paakra pengaluku cheap-a, safe-a hostel vasathi kedaikum (Page 10).",
    }
    assert find_wrong_language_fields(fields, "tanglish", context) == []


def test_build_language_correction_mentions_fields_and_language() -> None:
    tanglish = build_language_correction("tanglish", ["benefits", "eligibility"])
    assert "benefits, eligibility" in tanglish
    assert "Do not write Tamil script" in tanglish
    assert "Tamil-script letters" in tanglish
    assert "transliterate it into Roman letters" in tanglish
    assert "Tamil-script words appeared" not in tanglish
    quoted = build_language_correction("tanglish", ["answer"], tamil_words=["விவரங்கள்"])
    assert "These Tamil-script words appeared in the draft: விவரங்கள்." in quoted
    assert "NO Tamil-script character remains" in quoted
    english = build_language_correction("english", ["answer"], tamil_words=["விவரங்கள்"])
    assert "answer" in english
    assert "These Tamil-script words appeared in the draft: விவரங்கள்." in english
    assert "Remove every Tamil-script character" in english
    assert "Do not use Tamil or Tanglish words." in english


# ---------------------------------------------------------------------------
# Corrective retry (max 1)
# ---------------------------------------------------------------------------
def test_english_fields_in_tanglish_answer_trigger_one_corrective_retry() -> None:
    engine, client = make_engine(
        [make_response(english_fields_payload()), make_response(tanglish_payload())]
    )
    answer = engine.answer("Pudhumai Penn scheme?", language="tanglish", top_k=1)

    assert len(client.calls) == 2
    first_prompt = client.calls[0]["messages"][1]["content"]
    retry_prompt = client.calls[1]["messages"][1]["content"]
    assert "CORRECTION FOR THIS REWRITE:" not in first_prompt
    assert "CORRECTION FOR THIS REWRITE:" in retry_prompt
    assert "LANGUAGE CHECK FAILED for: benefits, eligibility." in retry_prompt
    assert "ANSWER LANGUAGE: Tanglish" in retry_prompt

    assert answer.found is True
    assert answer.warning is None
    assert answer.schemes[0].scheme_name == "Pudhumai Penn"
    assert answer.schemes[0].benefits == (
        "College padikura ponnugalukku masam Rs. 1,000 kedaikum (Page 2)."
    )
    assert answer.schemes[0].eligibility == (
        "Tamil Nadu Govt school la 6th to 12th padicha ponnugal (Page 2)."
    )
    assert answer.answer == (
        "Pudhumai Penn scheme la college padikura ponnugalukku masam Rs. 1,000 kedaikum (Page 2)."
    )
    # Usage is summed across the draft and the corrective rewrite.
    assert answer.usage.prompt_tokens == 200
    assert answer.usage.output_tokens == 100
    assert answer.usage.total_tokens == 300


def test_tamil_script_draft_quotes_offending_words_in_rewrite_prompt() -> None:
    draft = tanglish_payload()
    draft["answer"] = (
        "Ungalukku scholarship schemes-oda விவரங்கள் intha page-la iruku (Page 2)."
    )
    engine, client = make_engine([make_response(draft), make_response(tanglish_payload())])
    answer = engine.answer("12th mudichiten, enna scholarship kedaikum?", language="tanglish", top_k=1)

    assert len(client.calls) == 2
    retry_prompt = client.calls[1]["messages"][1]["content"]
    assert "These Tamil-script words appeared in the draft: விவரங்கள்." in retry_prompt
    assert "LANGUAGE CHECK FAILED for: answer." in retry_prompt
    assert answer.warning is None
    assert "விவரங்கள்" not in answer.answer
    assert answer.answer.startswith("Pudhumai Penn scheme la")


def test_tanglish_fields_in_english_answer_trigger_one_corrective_retry() -> None:
    mixed = grounded_payload()
    mixed["schemes"][0]["benefits"] = "Girls ku masam Rs. 1,000 kedaikum (Page 2)."
    engine, client = make_engine([make_response(mixed), make_response(grounded_payload())])
    answer = engine.answer("Pudhumai Penn scholarship?", language="english", top_k=1)

    assert len(client.calls) == 2
    retry_prompt = client.calls[1]["messages"][1]["content"]
    assert "CORRECTION FOR THIS REWRITE:" in retry_prompt
    assert "LANGUAGE CHECK FAILED for: benefits." in retry_prompt
    assert "ANSWER LANGUAGE: English." in retry_prompt
    assert "Do not use Tamil or Tanglish words." in retry_prompt

    assert answer.found is True
    assert answer.warning is None
    assert answer.schemes[0].benefits == "Rs. 1,000 per month."
    assert answer.usage.total_tokens == 300


def test_retry_still_wrong_keeps_rewrite_and_adds_warning() -> None:
    bad_draft = english_fields_payload()
    bad_rewrite = english_fields_payload()
    bad_rewrite["schemes"][0]["benefits"] = (
        "Rs. 2,000 per year for students studying in college (Page 2)."
    )
    engine, client = make_engine([make_response(bad_draft), make_response(bad_rewrite)])
    answer = engine.answer("Pudhumai Penn scheme?", language="tanglish", top_k=1)

    # Only one retry is made, even though the rewrite is still wrong.
    assert len(client.calls) == 2
    assert answer.found is True
    assert answer.schemes[0].benefits.startswith("Rs. 2,000 per year")
    assert "Language check" in (answer.warning or "")
    assert "benefits" in (answer.warning or "")
    assert "eligibility" in (answer.warning or "")
    assert answer.usage.total_tokens == 300


def test_retry_with_non_json_response_keeps_first_draft_and_warns() -> None:
    engine, client = make_engine(
        [make_response(english_fields_payload()), make_response("not json at all")]
    )
    answer = engine.answer("Pudhumai Penn scheme?", language="tanglish", top_k=1)

    assert len(client.calls) == 2
    assert answer.found is True
    assert answer.schemes[0].scheme_name == "Pudhumai Penn"
    assert answer.schemes[0].benefits.startswith("Rs. 1,000 per month")
    assert "no usable JSON" in (answer.warning or "")
    assert answer.usage.total_tokens == 300


# ---------------------------------------------------------------------------
# Profile retrieval: wider pool, language preference, neighbour expansion
# ---------------------------------------------------------------------------
def test_profile_retrieval_prefers_answer_language_and_expands_neighbours() -> None:
    e0 = _chunk(
        "e0",
        "*2. KALAIGNAR KANAVU ILLAM*\nBenefit: New house built for people without house.",
        16,
        66,
    )
    e1 = _chunk("e1", RELEVANT_TEXT, 16, 67)
    e2 = _chunk(
        "e2",
        "*4. TAMIL PUDHALVAN THITTAM*\nBenefit: Rs.1000 per month for boys studying in college.",
        16,
        68,
    )
    # Same chunk_index as e1 but on another page: must never be treated as a neighbour.
    decoy = _chunk(
        "d0",
        "*1. KALAIGNAR MAGALIR URIMAI THITTAM*\nBenefit: Rs.1000 per month to women head of family.",
        15,
        67,
    )
    t1 = _chunk(
        "t1",
        "*3. PUDHUMAI PENN THITTAM*\n"
        "Benefit: College padikura ponnugalukku masam Rs.1000 kedaikum.\n"
        "Eligibility: Govt school la 6th to 12th padichu college pona ponnu kuzhandhaigal.",
        19,
        79,
    )
    document_chunks = [e0, e1, e2, decoy, t1]
    profile = Profile(gender="female", age=20, occupation="student")
    query = "Government scheme for female girl women age 20 years Tamil Nadu student"

    def run(payload):
        store = NumpyVectorStore()
        store.add([e1, t1], [[1.0, 0.0, 0.0], [0.85, 0.5268, 0.0]])
        return make_engine(
            make_response(payload), store=store, document_chunks=document_chunks
        )

    # English answer: English chunk first, then the lower-scoring Tanglish chunk.
    # Neighbours of the English anchor (previous e0, next e2) arrive with it.
    engine_en, client_en = run(grounded_payload())
    answer_en = engine_en.answer(
        "What schemes can I get?",
        language="english",
        profile=profile,
        retrieval_query=query,
        top_k=3,
    )
    assert len(client_en.calls) == 1
    assert [(s.page, s.chunk_index) for s in answer_en.sources] == [
        (16, 66), (16, 67), (16, 68), (19, 79)
    ]
    assert [round(s.score, 3) for s in answer_en.sources] == [1.0, 1.0, 1.0, 0.85]
    prompt_en = client_en.calls[0]["messages"][1]["content"]
    assert "[Source 1 | Page 16]" in prompt_en
    assert "New house built for people without house." in prompt_en
    assert "TAMIL PUDHALVAN THITTAM" in prompt_en

    # Tanglish answer: the Tanglish chunk is preferred over the higher-scoring
    # English chunk; the English anchor's neighbours are still expanded.
    engine_tl, client_tl = run(tanglish_payload())
    answer_tl = engine_tl.answer(
        "Enakku enna scheme kedaikum?",
        language="tanglish",
        profile=profile,
        retrieval_query=query,
        top_k=3,
    )
    assert len(client_tl.calls) == 1
    assert answer_tl.found is True
    assert [(s.page, s.chunk_index) for s in answer_tl.sources] == [
        (19, 79), (16, 66), (16, 67), (16, 68)
    ]


def test_profile_retrieval_uses_wider_pool_and_minimum_five_anchors() -> None:
    store = RecordingStore()
    chunks = [
        _chunk(f"c{i}", f"Scheme entry {i} details for students.", 1 + i // 10, i)
        for i in range(25)
    ]
    store.add(chunks, [[1.0, 0.0, 0.0]] * 25)
    client = FakeClient(
        make_response(
            {
                "found": True,
                "answer": "Indha schemes unga profile ku best match (Page 1).",
                "schemes": [],
            }
        )
    )
    engine = RAGEngine(
        model="nvidia/nemotron-3-ultra",
        embedder=FakeEmbedder([1.0, 0.0, 0.0]),
        store=store,
        client=client,
    )
    answer = engine.answer(
        "Enakku enna scheme kedaikum?",
        language="tanglish",
        profile=Profile(gender="female", age=20, occupation="student"),
        retrieval_query="Government scheme for female girl women age 20 years Tamil Nadu student",
        top_k=3,
    )

    # Profile mode widens Top-K to PROFILE_MIN_TOP_K (5) and searches a pool of
    # min(count, max(5*4, 5+10)) = 20 candidates, keeping 5 anchors.
    assert store.search_calls == [20]
    assert answer.found is True
    assert len(answer.sources) == 5
    assert len(client.calls) == 1


def test_normal_question_keeps_strict_top_k_without_language_rerank_or_expansion() -> None:
    store = RecordingStore()
    chunks = [
        _chunk("c1", RELEVANT_TEXT, 2, 1),
        _chunk("c2", UNRELATED_TEXT, 4, 5),
    ]
    store.add(chunks, [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    document_chunks = [
        _chunk("c0", "*1. KALAIGNAR KANAVU ILLAM*\nBenefit: New house.", 2, 0),
        *chunks,
        _chunk("c3", "*2. TAMIL PUDHALVAN THITTAM*\nBenefit: Rs.1000 per month for boys.", 2, 2),
    ]
    client = FakeClient(make_response(grounded_payload()))
    engine = RAGEngine(
        model="nvidia/nemotron-3-ultra",
        embedder=FakeEmbedder([1.0, 0.0, 0.0]),
        store=store,
        client=client,
        document_chunks=document_chunks,
    )
    answer = engine.answer("Pudhumai Penn scholarship?", language="english", top_k=1)

    assert store.search_calls == [1]
    assert [source.chunk_id for source in answer.sources] == ["c1"]
    assert len(client.calls) == 1
