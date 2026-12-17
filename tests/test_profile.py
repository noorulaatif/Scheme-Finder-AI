"""Tests for profile intake (rule 6) and profile detail extraction."""

from __future__ import annotations

from src import config
from src.language import ENGLISH, TANGLISH
from src.profile import (
    Profile,
    build_profile_query,
    extract_profile,
    format_profile_for_prompt,
    is_profile_intent,
    profile_questions_text,
    profile_summary,
)


def test_profile_intent_triggers() -> None:
    for text in (
        "Enakku enna scheme kedaikum?",
        "enakku enna scheme kedaikum",
        "Enaku entha scheme kidaikum?",
        "Enakku enna scheme iruku?",
        "What schemes can I get?",
        "Which schemes am I eligible for?",
        "What scheme is best for me?",
        "Suggest schemes for me",
    ):
        assert is_profile_intent(text) is True, text


def test_profile_intent_does_not_steal_normal_questions() -> None:
    for text in (
        "Enakku veedu kattanum, enna scheme iruku?",
        "12th mudichiten, enna scholarship kedaikum?",
        "Magalir ku enna scheme iruku?",
        "What schemes are available for women?",
        "Which scheme is best for a farmer?",
        "Enakku car loan scheme iruka?",
    ):
        assert is_profile_intent(text) is False, text


def test_extract_profile_all_in_one_message() -> None:
    assert extract_profile("Aan, 35, Vivasayi").to_dict() == {
        "gender": "male",
        "age": 35,
        "occupation": "farmer",
    }
    assert extract_profile("Pen, 22, Student").to_dict() == {
        "gender": "female",
        "age": 22,
        "occupation": "student",
    }
    assert extract_profile("Male, 40 years, Business").to_dict() == {
        "gender": "male",
        "age": 40,
        "occupation": "business",
    }
    assert extract_profile("Female, age 31, employed").to_dict() == {
        "gender": "female",
        "age": 31,
        "occupation": "employed",
    }
    assert extract_profile("Enakku enna scheme kedaikum? Aan, 28, Velai").to_dict() == {
        "gender": "male",
        "age": 28,
        "occupation": "employed",
    }


def test_extract_profile_handles_partial_and_single_field_replies() -> None:
    assert extract_profile("Aan").gender == "male"
    assert extract_profile("Pen").gender == "female"
    assert extract_profile("35").age == 35
    assert extract_profile("vayasu 45").age == 45
    assert extract_profile("Student").occupation == "student"
    assert extract_profile("Vivasayi").occupation == "farmer"
    assert extract_profile("Business").occupation == "business"
    assert extract_profile("Velai").occupation == "employed"
    # Class numbers like "12th" must not be mistaken for age.
    profile = extract_profile("12th mudichiten, 19")
    assert profile.age == 19
    assert profile.occupation == "student"


def test_profile_merge_and_completeness() -> None:
    profile = Profile()
    assert profile.is_complete() is False
    assert profile.missing_fields() == ("gender", "age", "occupation")

    profile = profile.merge(extract_profile("Aan"))
    assert profile.missing_fields() == ("age", "occupation")

    profile = profile.merge(extract_profile("35"))
    assert profile.missing_fields() == ("occupation",)

    profile = profile.merge(extract_profile("Vivasayi"))
    assert profile.is_complete() is True
    assert profile.missing_fields() == ()
    assert Profile.from_dict(profile.to_dict()).to_dict() == profile.to_dict()


def test_profile_validation_rejects_bad_values() -> None:
    profile = Profile(gender="other", age=500, occupation="astronaut")
    assert profile.to_dict() == {"gender": None, "age": None, "occupation": None}


def test_profile_questions_cover_all_three_rule_fields() -> None:
    text_tanglish = profile_questions_text(Profile(), TANGLISH)
    assert "Aan / Pen?" in text_tanglish
    assert "Vayasu enna?" in text_tanglish
    assert "Student / Vivasayi / Business / Velai?" in text_tanglish

    text_english = profile_questions_text(Profile(), ENGLISH)
    assert "Male / Female?" in text_english
    assert "What is your age?" in text_english
    assert "Student / Farmer / Business / Employed?" in text_english


def test_partial_profile_questions_only_ask_missing_fields() -> None:
    text = profile_questions_text(Profile(gender="male", age=35), TANGLISH)
    assert "Student / Vivasayi / Business / Velai?" in text
    assert "Vayasu enna?" not in text
    assert "Aan / Pen?" not in text

    text_en = profile_questions_text(Profile(gender="male", age=35), ENGLISH)
    assert "Student / Farmer / Business / Employed?" in text_en
    assert "What is your age?" not in text_en


def test_profile_prompt_and_summary_helpers() -> None:
    profile = Profile(gender="female", age=18, occupation="student")
    assert profile_summary(profile, TANGLISH) == "Pen · 18 vayasu · Student"
    assert profile_summary(profile, ENGLISH) == "Female · 18 years · Student"

    prompt_block = format_profile_for_prompt(profile)
    assert "- Gender: Female (Pen)" in prompt_block
    assert "- Age: 18" in prompt_block
    assert "- Occupation: Student (Student)" in prompt_block

    query = build_profile_query(profile)
    assert "female" in query and "age 18 years" in query and "student" in query
    assert "Tamil Nadu" in query
    for term in ("scholarship", "college", "laptop", "loan"):
        assert term in query


def test_profile_query_adds_tamil_nadu_and_occupation_terms() -> None:
    farmer = build_profile_query(Profile(gender="male", age=35, occupation="farmer"))
    assert farmer.startswith("Government scheme for")
    assert "male boy men" in farmer and "age 35 years" in farmer
    assert "Tamil Nadu" in farmer
    for term in ("farmer", "agriculture", "subsidy", "insurance", "pension"):
        assert term in farmer

    business = build_profile_query(Profile(gender="male", age=30, occupation="business"))
    assert "Tamil Nadu" in business
    for term in ("business", "mudra", "startup", "vendor"):
        assert term in business


def test_profile_query_uses_working_women_role_for_female_employee() -> None:
    query = build_profile_query(Profile(gender="female", age=32, occupation="employed"))
    assert "working women" in query
    assert "working women hostel mahila savings" in query
    assert "female girl women" not in query
    assert "Tamil Nadu" in query
    for term in ("employed", "salary", "pension", "insurance"):
        assert term in query


def test_profile_suggestion_count_is_three() -> None:
    assert config.PROFILE_SUGGESTION_COUNT == 3
    assert config.PROFILE_MIN_TOP_K == 5
    assert config.ALLOWED_PDF_FILENAME == "ALL_SCHEMES_FINAL.pdf"
    assert config.ALLOWED_PDF_SCHEME_COUNT == 80
    assert config.CENTRAL_SCHEME_COUNT == 60
    assert config.TAMIL_NADU_SCHEME_COUNT == 20
