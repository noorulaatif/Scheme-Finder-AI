"""PDF extraction and page-aware text chunking (Objective 2, steps 1 & 2).

PyMuPDF is used because it is fast, pure-Python-installable and preserves page
boundaries. Keeping page numbers on every chunk is what makes citations such
as "Source: Page 3" possible later.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

from src import config
from src.utils import clean_text

try:  # PyMuPDF >= 1.24 exposes the modern module name.
    import pymupdf
except ImportError:  # pragma: no cover - compatibility with older installs
    import fitz as pymupdf  # type: ignore[no-redef]


class DocumentProcessingError(RuntimeError):
    """Raised when a PDF cannot be turned into usable text."""


@dataclass(frozen=True)
class PageText:
    page_number: int
    text: str


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    page: int
    chunk_index: int
    char_start: int
    char_end: int


@dataclass
class ProcessedDocument:
    filename: str
    sha256: str
    pages: list[PageText]
    chunks: list[Chunk]
    total_characters: int

    @property
    def page_count(self) -> int:
        return len(self.pages)

    @property
    def chunk_count(self) -> int:
        return len(self.chunks)


def _extract_pages(pdf_bytes: bytes) -> list[PageText]:
    if not pdf_bytes:
        raise DocumentProcessingError("PDF file empty ah irukku. Vera PDF upload pannunga.")

    try:
        document = pymupdf.open(stream=pdf_bytes, filetype="pdf")
    except Exception as exc:  # noqa: BLE001
        raise DocumentProcessingError(
            "PDF open panna mudiyala. File corrupt ah illa PDF illa nu check pannunga."
        ) from exc

    try:
        if getattr(document, "needs_pass", False):
            raise DocumentProcessingError(
                "Password protected PDF. Password remove pannitu marubadiyum upload pannunga."
            )
        if document.page_count == 0:
            raise DocumentProcessingError("PDF la pages eh illa. Vera file try pannunga.")

        pages: list[PageText] = []
        for index, page in enumerate(document, start=1):
            raw = page.get_text("text", sort=True) or ""
            text = clean_text(raw)
            pages.append(PageText(page_number=index, text=text))
    finally:
        document.close()

    total_chars = sum(len(page.text) for page in pages)
    if total_chars < config.MIN_EXTRACTED_CHARACTERS:
        raise DocumentProcessingError(
            "PDF la text kedaikkala. Scanned/image PDF ah irundha OCR pannitu upload pannunga."
        )
    return pages


def chunk_page_text(
    text: str,
    *,
    page: int,
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
    starting_index: int = 0,
    doc_prefix: str = "doc",
) -> list[Chunk]:
    """Split one page into overlapping character windows.

    A best-effort word-boundary adjustment avoids cutting words in half. The
    next window starts ``overlap`` characters before the previous window ended,
    so ideas that straddle a boundary survive in both chunks.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    cleaned = clean_text(text)
    if not cleaned:
        return []

    chunks: list[Chunk] = []
    start = 0
    length = len(cleaned)
    local_index = 0

    while start < length:
        end = min(start + chunk_size, length)

        if end < length:
            window = cleaned[start:end]
            boundary = max(window.rfind(" "), window.rfind("\n"))
            # Only snap to a boundary if we don't lose too much content.
            if boundary >= chunk_size - 100:
                end = start + boundary

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_prefix}-p{page}-c{starting_index + local_index}",
                    text=piece,
                    page=page,
                    chunk_index=starting_index + local_index,
                    char_start=start,
                    char_end=end,
                )
            )
            local_index += 1

        if end >= length:
            break
        next_start = max(end - overlap, start + 1)
        if next_start <= start:  # defensive: guarantees progress
            break
        start = next_start

    return chunks


def process_pdf(
    pdf_bytes: bytes,
    filename: str = "document.pdf",
    *,
    chunk_size: int = config.CHUNK_SIZE,
    overlap: int = config.CHUNK_OVERLAP,
) -> ProcessedDocument:
    """Full document-processing step: PDF bytes -> pages -> chunks."""
    pages = _extract_pages(pdf_bytes)
    sha256 = hashlib.sha256(pdf_bytes).hexdigest()
    prefix = sha256[:12]

    chunks: list[Chunk] = []
    next_index = 0
    for page in pages:
        page_chunks = chunk_page_text(
            page.text,
            page=page.page_number,
            chunk_size=chunk_size,
            overlap=overlap,
            starting_index=next_index,
            doc_prefix=prefix,
        )
        chunks.extend(page_chunks)
        next_index += len(page_chunks)

    if not chunks:
        raise DocumentProcessingError(
            "PDF la usable text kedaikkala. Vera document upload pannunga."
        )

    return ProcessedDocument(
        filename=filename,
        sha256=sha256,
        pages=pages,
        chunks=chunks,
        total_characters=sum(len(page.text) for page in pages),
    )
