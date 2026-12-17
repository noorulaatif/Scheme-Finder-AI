"""Tests for the Scheme Finder AI language rules (full Tanglish / full English)."""

from __future__ import annotations

from src import config
from src.language import (
    ENGLISH,
    TANGLISH,
    chunk_language,
    decide_language,
    detect_language_command,
    detect_response_language,
    has_tamil_script,
    is_language_switch_only,
    is_tanglish_chunk,
    normalize_language,
    tanglish_marker_hits,
)


def test_example_questions_are_detected_as_tanglish() -> None:
    for question in (
        "Enakku veedu kattanum, enna scheme iruku?",
        "12th mudichiten, enna scholarship kedaikum?",
        "Magalir ku enna scheme iruku?",
        "Enakku enna scheme kedaikum?",
    ):
        assert detect_response_language(question) == TANGLISH


def test_english_questions_are_detected_as_english() -> None:
    for question in (
        "What schemes are available for women?",
        "What scholarship can I get after 12th?",
        "Which scheme is best for a farmer?",
        "Tamil Nadu scheme for women?",
    ):
        assert detect_response_language(question) == ENGLISH


def test_english_medium_question_is_not_a_language_switch() -> None:
    text = "English medium students ku scheme iruka?"
    assert detect_language_command(text) is None
    assert detect_response_language(text) == TANGLISH


def test_tamil_nadu_question_is_not_a_language_switch() -> None:
    text = "Tamil Nadu government scheme for women?"
    assert detect_language_command(text) is None
    assert is_language_switch_only(text) is False


def test_explicit_language_switch_commands() -> None:
    english_commands = [
        "English la sollu",
        "english la sollu please",
        "Answer in English",
        "Explain in English",
        "Switch to English",
        "English",
        "English la answer pannunga",
        "Can you tell me in English?",
    ]
    for text in english_commands:
        assert detect_language_command(text) == ENGLISH, text
        assert is_language_switch_only(text) is True, text

    tanglish_commands = [
        "Tamil la sollu",
        "Tamil la sollunga",
        "Tanglish la sollu",
        "Answer in Tamil",
        "In Tanglish please",
        "Tamil",
        "Tanglish",
        "Tamil la answer kudu",
    ]
    for text in tanglish_commands:
        assert detect_language_command(text) == TANGLISH, text
        assert is_language_switch_only(text) is True, text


def test_question_with_language_command_is_not_switch_only() -> None:
    text = "English la sollu, enakku veedu scheme iruka?"
    assert detect_language_command(text) == ENGLISH
    assert is_language_switch_only(text) is False
    decision = decide_language(text)
    assert decision.language == ENGLISH
    assert decision.explicit_command is True
    assert decision.command_only is False


def test_profile_replies_inherit_previous_language_except_clear_words() -> None:
    assert detect_response_language("35", fallback=TANGLISH) == TANGLISH
    assert detect_response_language("35, student", fallback=TANGLISH) == TANGLISH
    assert detect_response_language("35, student", fallback=ENGLISH) == ENGLISH
    # Clearly English profile words switch the reply language to English.
    assert detect_response_language("Male, 35, Farmer", fallback=TANGLISH) == ENGLISH
    # Clearly Tanglish words stay Tanglish.
    assert detect_response_language("Aan, 35, Vivasayi", fallback=ENGLISH) == TANGLISH


def test_normalize_language_clamps_unknown_values() -> None:
    assert normalize_language("english") == ENGLISH
    assert normalize_language("tanglish") == TANGLISH
    assert normalize_language("tamil") == TANGLISH
    assert normalize_language(None) == config.DEFAULT_RESPONSE_LANGUAGE


def test_has_tamil_script_and_marker_hits() -> None:
    assert has_tamil_script("₹1000 மாதம் கிடைக்கும்") is True
    assert has_tamil_script("Rs.1000 per month for girls") is False
    assert tanglish_marker_hits("Govt school la 6th to 12th padichu college pona") == ["la", "padichu"]
    # Whole-token matching: "la" inside "laptop" or "college" is not a hit.
    assert tanglish_marker_hits("Free laptop for college students") == []


def test_english_chunk_with_scheme_name_headings_is_not_tanglish() -> None:
    english = (
        "*5. NAAN MUDHALVAN*\n"
        "Benefit: Free skill training for college students.\n"
        "Eligibility: Students in Tamil Nadu.\n"
    )
    # NAAN is a Tanglish marker, but inside a heading it must not flip the chunk.
    assert tanglish_marker_hits(english) == ["naan"]
    assert is_tanglish_chunk(english) is False
    assert chunk_language(english) == ENGLISH

    # Several heading words are markers (MAGALIR, NAAN, VEEDU, AMMA...) and the
    # body is still English.
    mixed_headings = (
        "*15. MAHILA SAMMAN* ... *18. MISSION SHAKTI* tail\n"
        "*17. WORKING WOMEN HOSTEL* ... *19. AMMA TWO WHEELER*"
    )
    assert is_tanglish_chunk(mixed_headings) is False


def test_tanglish_chunks_are_detected_by_markers_or_script() -> None:
    tanglish = (
        "*3. PUDHUMAI PENN THITTAM*\n"
        "Benefit: College padikura ponnugalukku masam Rs.1000 kedaikum.\n"
        "Eligibility: Govt school la 6th to 12th padichu college pona ponnu kuzhandhaigal.\n"
    )
    assert is_tanglish_chunk(tanglish) is True
    assert chunk_language(tanglish) == TANGLISH
    assert is_tanglish_chunk("இந்த திட்டம் மாணவர்களுக்கு உதவும்") is True
    # A single stray marker word (e.g. "la") on an English page is not enough.
    assert is_tanglish_chunk("Documents: Aadhaar. Eligibility: Sports players below 17 la.") is False
