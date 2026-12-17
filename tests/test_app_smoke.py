"""Headless smoke tests for app.py using Streamlit's AppTest runner.

No API key is needed: these tests cover the first-load state, the single-PDF
guard ("First PDF upload pannunga") and the required sidebar controls. The
three onboarding tests assume ``data/ALL_SCHEMES_FINAL.pdf`` is absent (they
are skipped if you have already placed your PDF there). The sidebar-controls
test hides any API key so it stays offline even when the real PDF is present
(the app fails fast at index time without calling Gemini).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
APP_FILE = str(ROOT / "app.py")
BUNDLED_PDF_EXISTS = (ROOT / "data" / "ALL_SCHEMES_FINAL.pdf").exists()
requires_no_pdf = pytest.mark.skipif(
    BUNDLED_PDF_EXISTS,
    reason="data/ALL_SCHEMES_FINAL.pdf is present; onboarding-only test skipped",
)


def _all_markdown(at: AppTest) -> str:
    parts = [str(element.value) for element in at.markdown]
    parts += [str(element.value) for element in at.caption]
    return " ".join(parts)


@requires_no_pdf
def test_app_loads_without_crashing_and_asks_for_pdf() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    at.run()

    assert not at.exception
    content = _all_markdown(at)
    assert "Scheme Finder AI" in content
    assert "ALL_SCHEMES_FINAL.pdf" in content
    assert "First PDF upload pannunga" in content
    assert "Indha thagaval document la illa" in content
    assert len(at.chat_input) == 1


@requires_no_pdf
def test_example_question_without_pdf_shows_friendly_error() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    at.run()
    at.button(key="example_0").click().run()

    assert not at.exception
    assert len(at.warning) >= 1
    warning_text = " ".join(str(item.value) for item in at.warning)
    assert "First PDF upload pannunga" in warning_text


def test_sidebar_controls_have_required_ranges(monkeypatch: pytest.MonkeyPatch) -> None:
    # Keep the test offline even if data/ALL_SCHEMES_FINAL.pdf is present:
    # an empty key makes indexing fail fast before any Gemini call, while the
    # sidebar and example buttons still render.
    monkeypatch.setenv("GEMINI_API_KEY", "")
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    at.run()

    assert not at.exception
    sliders = {slider.label: slider for slider in at.slider}
    assert sliders["Top-K Retrieval"].min == 1
    assert sliders["Top-K Retrieval"].max == 5
    assert sliders["Temperature"].min == 0.0
    assert sliders["Temperature"].max == 1.0
    assert sliders["Max Tokens"].min == 100
    assert sliders["Max Tokens"].max == 1000
    labels = " ".join(str(button.label) for button in at.button)
    assert "Clear Chat" in labels
    # The 3 original example buttons plus the profile-match button.
    assert len(at.button) >= 4
    button_keys = {button.key for button in at.button}
    assert {"example_0", "example_1", "example_2", "example_3"} <= button_keys
    button_labels = {str(button.label) for button in at.button}
    assert "Enakku veedu kattanum, enna scheme iruku?" in button_labels
    assert "12th mudichiten, enna scholarship kedaikum?" in button_labels
    assert "Magalir ku enna scheme iruku?" in button_labels
    assert "Enakku enna scheme kedaikum?" in button_labels


@requires_no_pdf
def test_branding_and_single_pdf_copy() -> None:
    at = AppTest.from_file(APP_FILE, default_timeout=30)
    at.run()

    assert not at.exception
    content = _all_markdown(at)
    assert "Scheme Finder AI" in content
    assert "India + Tamil Nadu Government Schemes Expert" in content
    assert "Only ALL_SCHEMES_FINAL.pdf" in content
    # The old demo sample buttons are gone from the single-PDF UI.
    button_keys = {button.key for button in at.button}
    assert "load_sample" not in button_keys
    assert "download_sample" not in button_keys
