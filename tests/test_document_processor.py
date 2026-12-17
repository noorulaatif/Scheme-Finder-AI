"""Tests for PDF extraction and the 500/50 character chunking strategy."""

from __future__ import annotations

from pathlib import Path

import pymupdf
import pytest

from src import config
from src.document_processor import DocumentProcessingError, chunk_page_text, process_pdf

SAMPLE_PDF = Path(__file__).resolve().parent.parent / "data" / "sample_tn_schemes.pdf"


def _make_pdf(pages: list[str]) -> bytes:
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_textbox(pymupdf.Rect(72, 72, 523, 770), text, fontsize=11)
    data = document.tobytes()
    document.close()
    return data


def test_chunks_respect_size_and_overlap() -> None:
    text = " ".join(f"word{index}" for index in range(600))
    chunks = chunk_page_text(text, page=3, chunk_size=500, overlap=50)

    assert len(chunks) > 3
    assert all(len(chunk.text) <= 500 for chunk in chunks)
    assert all(chunk.page == 3 for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))

    for previous, following in zip(chunks, chunks[1:]):
        # The next window starts exactly 50 characters before the previous end,
        # so the overlap is preserved even after word-boundary snapping.
        assert following.char_start == previous.char_end - 50
        assert previous.text.split()[-1] in following.text


def test_short_page_produces_single_chunk() -> None:
    chunks = chunk_page_text("  Short text.  ", page=1, chunk_size=500, overlap=50)
    assert len(chunks) == 1
    assert chunks[0].text == "Short text."
    assert chunks[0].char_start == 0


def test_empty_page_produces_no_chunks() -> None:
    assert chunk_page_text("   \n  ", page=1) == []


def test_invalid_overlap_is_rejected() -> None:
    with pytest.raises(ValueError):
        chunk_page_text("some text", page=1, chunk_size=100, overlap=100)


def test_process_pdf_keeps_page_numbers() -> None:
    pdf = _make_pdf(
        [
            "Page one talks about the Kalaignar Magalir Urimai Thogai scheme for women.",
            "Page two talks about the Pudhumai Penn higher education scheme for girls.",
        ]
    )
    document = process_pdf(pdf, "test.pdf")

    assert document.filename == "test.pdf"
    assert document.page_count == 2
    assert document.chunk_count >= 2
    assert {chunk.page for chunk in document.chunks} == {1, 2}
    assert any("Kalaignar" in chunk.text for chunk in document.chunks if chunk.page == 1)
    assert any("Pudhumai" in chunk.text for chunk in document.chunks if chunk.page == 2)
    assert len({chunk.chunk_id for chunk in document.chunks}) == document.chunk_count


def test_scanned_or_empty_pdf_raises_friendly_error() -> None:
    pdf = _make_pdf(["", ""])
    with pytest.raises(DocumentProcessingError) as error:
        process_pdf(pdf, "blank.pdf")
    assert "text kedaikkala" in str(error.value).lower()


def test_corrupt_pdf_raises_friendly_error() -> None:
    with pytest.raises(DocumentProcessingError):
        process_pdf(b"this is definitely not a pdf", "broken.pdf")


def test_single_pdf_filename_lock() -> None:
    assert config.is_allowed_pdf_filename("ALL_SCHEMES_FINAL.pdf")
    assert config.is_allowed_pdf_filename("all_schemes_final.PDF")
    assert config.is_allowed_pdf_filename(r"C:\fakepath\ALL_SCHEMES_FINAL.pdf")
    assert not config.is_allowed_pdf_filename("sample_tn_schemes.pdf")
    assert not config.is_allowed_pdf_filename("ALL_SCHEMES_FINAL (1).pdf")
    assert not config.is_allowed_pdf_filename("ALL_SCHEMES_FINAL.pdf.exe")
    assert not config.is_allowed_pdf_filename("")
    assert not config.is_allowed_pdf_filename(None)


def test_sample_pdf_is_indexable() -> None:
    if not SAMPLE_PDF.exists():
        pytest.skip("Sample PDF has not been generated")
    document = process_pdf(SAMPLE_PDF.read_bytes(), SAMPLE_PDF.name)

    assert document.page_count >= 3
    assert document.chunk_count >= 10
    assert all(len(chunk.text) <= config.CHUNK_SIZE for chunk in document.chunks)
    joined = " ".join(chunk.text for chunk in document.chunks)
    for keyword in ("Kalaignar Magalir Urimai", "Pudhumai Penn", "Solar Powered Green House", "Helplines"):
        assert keyword in joined
