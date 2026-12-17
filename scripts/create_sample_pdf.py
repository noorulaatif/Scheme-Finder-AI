"""Create the bundled demo PDF used to test the app.

Run:  python scripts/create_sample_pdf.py
Output: data/sample_tn_schemes.pdf

The document is intentionally a clearly-labelled DEMO. Details are simplified
and use ASCII text so PyMuPDF's built-in Helvetica fonts can render them.
"""

from __future__ import annotations

from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "data" / "sample_tn_schemes.pdf"

PAGE_W, PAGE_H = 595, 842
MARGIN_X = 48
CONTENT_W = PAGE_W - 2 * MARGIN_X
BOTTOM_LIMIT = 786

BRAND = (0.059, 0.361, 0.302)      # #0f5c4d
BRAND_DARK = (0.043, 0.239, 0.200)  # #0b3d33
TEAL = (0.055, 0.455, 0.565)       # #0e7490
INK = (0.06, 0.09, 0.16)
MUTED = (0.36, 0.42, 0.50)
LINE = (0.86, 0.90, 0.94)
CARD = (0.965, 0.98, 0.975)
AMBER_BG = (1.0, 0.972, 0.91)
AMBER_LINE = (0.97, 0.80, 0.52)
AMBER_TEXT = (0.55, 0.25, 0.05)

FIELDS = [
    ("Eligibility", "eligibility"),
    ("Benefits", "benefits"),
    ("Documents Needed", "documents_needed"),
    ("How to Apply", "how_to_apply"),
]

SCHEMES: list[dict[str, str]] = [
    {
        "name": "1. Kalaignar Magalir Urimai Thogai Thittam",
        "eligibility": (
            "Women who are heads of their families in Tamil Nadu. The family annual income "
            "must be below Rs. 2.5 lakh, the family must hold a valid ration card, and no "
            "member should be a government employee, pensioner or income-tax payer."
        ),
        "benefits": (
            "Rs. 1,000 per month is credited directly to the bank account of every eligible "
            "woman family head."
        ),
        "documents_needed": (
            "Aadhaar card, ration card, bank passbook, income certificate and residence proof."
        ),
        "how_to_apply": (
            "Apply at the special camps or through an e-Sevai centre. The Village "
            "Administrative Officer (VAO) verifies the details before approval."
        ),
    },
    {
        "name": "2. Moovalur Ramamirtham Ammaiyar Higher Education Assurance Scheme (Pudhumai Penn)",
        "eligibility": (
            "Girls who studied Classes 6 to 12 in Tamil Nadu government schools and are now "
            "enrolled in higher education such as a college, university, polytechnic or ITI."
        ),
        "benefits": "Rs. 1,000 per month for the entire duration of the higher education course.",
        "documents_needed": (
            "Aadhaar card, bank passbook, Class 10 and Class 12 mark sheets, government "
            "school study certificate, college admission proof and income certificate."
        ),
        "how_to_apply": (
            "Submit the application through the college office or the official higher "
            "education portal. The institution verifies the certificates."
        ),
    },
    {
        "name": "3. Tamil Pudhalvan Scheme",
        "eligibility": (
            "Boys who studied Classes 6 to 12 in Tamil Nadu government schools and are "
            "enrolled in higher education courses."
        ),
        "benefits": "Rs. 1,000 per month until the course is completed.",
        "documents_needed": (
            "Aadhaar card, bank passbook, Class 10 and Class 12 mark sheets, government "
            "school study certificate and admission proof."
        ),
        "how_to_apply": (
            "Apply through the college office or the official portal. The college verifies "
            "the documents."
        ),
    },
    {
        "name": "4. Post-Matric Scholarship for SC/ST Students",
        "eligibility": (
            "SC/ST students studying after Class 10 in a recognised institution, whose family "
            "annual income is within the limit notified by the government."
        ),
        "benefits": "Tuition fee support and a monthly maintenance allowance as per the scheme norms.",
        "documents_needed": (
            "Aadhaar card, community certificate, income certificate, mark sheets, bank "
            "passbook and institution certificate."
        ),
        "how_to_apply": (
            "Register on the National Scholarship Portal or apply through the state e-Sevai "
            "centre. Submit the printed application with certificates to the institution."
        ),
    },
    {
        "name": "5. Chief Minister's Solar Powered Green House Scheme",
        "eligibility": (
            "Rural families living below the poverty line who own a house site and do not "
            "have a pucca house."
        ),
        "benefits": "A free 300 sq ft solar-powered house with basic amenities.",
        "documents_needed": (
            "Ration card, Aadhaar card, income certificate, community certificate, land "
            "documents and job card."
        ),
        "how_to_apply": (
            "Apply through the village panchayat or the Village Administrative Officer. The "
            "Block Development Office verifies and approves the list."
        ),
    },
    {
        "name": "6. Pradhan Mantri Awas Yojana - Gramin (PMAY-G)",
        "eligibility": (
            "Houseless families and families living in kutcha houses in rural areas, "
            "identified as per the SECC data."
        ),
        "benefits": (
            "Financial assistance for building a pucca house, paid in installments, along "
            "with toilet and MGNREGA wage support as per norms."
        ),
        "documents_needed": (
            "Aadhaar card, ration card, job card, income certificate, bank passbook and land "
            "documents."
        ),
        "how_to_apply": (
            "Apply at the Gram Panchayat or Block Development Office. The house is verified "
            "and geo-tagged at each stage."
        ),
    },
    {
        "name": "7. Chief Minister's Comprehensive Health Insurance Scheme (CMCHIS)",
        "eligibility": (
            "Families holding a ration card with an annual family income below Rs. 1.2 lakh, "
            "as per the government eligibility list."
        ),
        "benefits": (
            "Cashless treatment up to Rs. 5 lakh per family per year for listed procedures at "
            "empanelled hospitals."
        ),
        "documents_needed": "Ration card, Aadhaar card, income certificate and CMCHIS card.",
        "how_to_apply": (
            "Visit the insurance desk at a government hospital or apply through the official "
            "CMCHIS portal."
        ),
    },
    {
        "name": "8. Naan Mudhalvan Scheme",
        "eligibility": "Students studying in Tamil Nadu colleges, universities and polytechnics.",
        "benefits": "Free skill courses, industry certification, career guidance and placement support.",
        "documents_needed": "College identity card, Aadhaar card and mark sheets.",
        "how_to_apply": "Register on the Naan Mudhalvan portal through the college placement cell.",
    },
    {
        "name": "9. Free Bus Travel Scheme for Women",
        "eligibility": "Women who are residents of Tamil Nadu.",
        "benefits": "Free travel in ordinary town and city buses run by the state transport corporations.",
        "documents_needed": "Aadhaar card or ration card for identity verification, if asked.",
        "how_to_apply": "No application is needed. Board any ordinary town or city bus and travel free of cost.",
    },
]

HELPLINES = [
    ("Chief Minister's Helpline", "1100"),
    ("Health Helpline", "104"),
    ("e-Sevai portal", "www.tnesevai.tn.gov.in"),
    ("Naan Mudhalvan portal", "naanmudhalvan.tn.gov.in"),
    ("CMCHIS portal", "www.cmchis.tn.gov.in"),
    ("Official Tamil Nadu Government portal", "www.tn.gov.in"),
]

DISCLAIMER = (
    "DEMO DOCUMENT: This handbook was created only to test the AI Government Scheme Finder "
    "project. Scheme details are simplified and may be outdated. Always verify eligibility, "
    "benefits and application steps on official Tamil Nadu Government portals before applying."
)


def wrap_text(text: str, fontname: str, fontsize: float, max_width: float) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        trial = word if not current else f"{current} {word}"
        if pymupdf.get_text_length(trial, fontname=fontname, fontsize=fontsize) <= max_width:
            current = trial
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines or [""]


class Handbook:
    def __init__(self) -> None:
        self.doc = pymupdf.open()
        self.page: pymupdf.Page | None = None
        self.y = 0.0
        self._new_page()

    # -- page management ----------------------------------------------------
    def _new_page(self) -> None:
        self.page = self.doc.new_page(width=PAGE_W, height=PAGE_H)
        self._draw_header()
        self.y = 86.0

    def _draw_header(self) -> None:
        page = self.page
        assert page is not None
        page.draw_rect(pymupdf.Rect(0, 0, PAGE_W, 52), color=None, fill=BRAND, width=0)
        page.draw_rect(pymupdf.Rect(0, 52, PAGE_W, 56), color=None, fill=TEAL, width=0)
        page.insert_text((MARGIN_X, 23), "TAMIL NADU GOVERNMENT SCHEMES", fontname="hebo", fontsize=11, color=(1, 1, 1))
        page.insert_text(
            (MARGIN_X, 40),
            "Demo Handbook  |  AI Government Scheme Finder (RAG project)",
            fontname="helv",
            fontsize=8.2,
            color=(0.86, 0.95, 0.92),
        )
        tag = "RAG DEMO"
        tag_width = pymupdf.get_text_length(tag, fontname="hebo", fontsize=8)
        page.insert_text(
            (PAGE_W - MARGIN_X - tag_width, 30),
            tag,
            fontname="hebo",
            fontsize=8,
            color=(0.86, 0.95, 0.92),
        )

    def ensure(self, needed: float) -> None:
        if self.y + needed > BOTTOM_LIMIT:
            self._new_page()

    # -- drawing blocks -----------------------------------------------------
    def paragraph(self, text: str, *, size: float = 9.5, color=INK, fontname: str = "helv", line_height: float = 13.2, x: float = MARGIN_X, width: float = CONTENT_W) -> None:
        lines = wrap_text(text, fontname, size, width)
        self.ensure(len(lines) * line_height + 6)
        for line in lines:
            self.page.insert_text((x, self.y), line, fontname=fontname, fontsize=size, color=color)  # type: ignore[union-attr]
            self.y += line_height

    def title_block(self) -> None:
        page = self.page
        assert page is not None
        page.insert_text((MARGIN_X, self.y + 6), "Tamil Nadu Government Schemes", fontname="hebo", fontsize=23, color=BRAND_DARK)
        self.y += 32
        page.insert_text((MARGIN_X, self.y + 4), "Demo Handbook for the AI Government Scheme Finder", fontname="helv", fontsize=11.5, color=TEAL)
        self.y += 22

        lines = wrap_text(DISCLAIMER, "helv", 8.8, CONTENT_W - 28)
        box_height = len(lines) * 12.0 + 16
        rect = pymupdf.Rect(MARGIN_X, self.y, MARGIN_X + CONTENT_W, self.y + box_height)
        page.draw_rect(rect, color=AMBER_LINE, fill=AMBER_BG, width=0.8, radius=0.04)
        text_y = self.y + 17
        for line in lines:
            page.insert_text((MARGIN_X + 14, text_y), line, fontname="helv", fontsize=8.8, color=AMBER_TEXT)
            text_y += 12.0
        self.y += box_height + 18

        page.insert_text((MARGIN_X, self.y), "Contents", fontname="hebo", fontsize=12, color=BRAND)
        self.y += 16
        col_width = CONTENT_W / 2
        half = (len(SCHEMES) + 1) // 2
        base_y = self.y
        end_y = base_y
        for column, items in enumerate((SCHEMES[:half], SCHEMES[half:])):
            col_x = MARGIN_X + column * col_width
            row_y = base_y
            for scheme in items:
                label = scheme["name"]
                max_w = col_width - 14
                while pymupdf.get_text_length(label, fontname="helv", fontsize=8.8) > max_w and len(label) > 8:
                    label = label[:-2]
                if label != scheme["name"]:
                    label = label.rstrip() + "..."
                page.insert_text((col_x, row_y), label, fontname="helv", fontsize=8.8, color=INK)
                row_y += 13.5
            end_y = max(end_y, row_y)
        self.y = end_y + 12

    def scheme(self, scheme: dict[str, str]) -> None:
        self.ensure(118)
        page = self.page
        assert page is not None

        # Heading with a coloured accent bar.
        page.draw_rect(pymupdf.Rect(MARGIN_X, self.y - 2, MARGIN_X + 4, self.y + 24), color=None, fill=TEAL, width=0)
        heading_lines = wrap_text(scheme["name"], "hebo", 12.2, CONTENT_W - 14)
        for index, line in enumerate(heading_lines):
            if index > 0:
                self.ensure(18)
                page = self.page
                assert page is not None
            page.insert_text((MARGIN_X + 12, self.y + 12), line, fontname="hebo", fontsize=12.2, color=BRAND_DARK)
            self.y += 16.5
        self.y += 15

        for label, key in FIELDS:
            value = scheme[key]
            label_text = f"{label}: "
            label_w = pymupdf.get_text_length(label_text, fontname="hebo", fontsize=9.3)
            first_width = CONTENT_W - label_w
            words = value.split()
            first_words: list[str] = []
            while words:
                trial = " ".join(first_words + [words[0]])
                if pymupdf.get_text_length(trial, fontname="helv", fontsize=9.3) <= first_width:
                    first_words.append(words.pop(0))
                else:
                    break
            rest_lines = wrap_text(" ".join(words), "helv", 9.3, CONTENT_W) if words else []
            lines_needed = 1 + len(rest_lines)
            self.ensure(lines_needed * 13.0 + 8)
            page = self.page
            assert page is not None
            page.insert_text((MARGIN_X, self.y), label_text, fontname="hebo", fontsize=9.3, color=BRAND)
            if first_words:
                page.insert_text((MARGIN_X + label_w, self.y), " ".join(first_words), fontname="helv", fontsize=9.3, color=INK)
            self.y += 13.0
            for line in rest_lines:
                page.insert_text((MARGIN_X, self.y), line, fontname="helv", fontsize=9.3, color=INK)
                self.y += 13.0
            self.y += 2.2

        self.y += 8
        page.draw_line(
            pymupdf.Point(MARGIN_X, self.y),
            pymupdf.Point(MARGIN_X + CONTENT_W, self.y),
            color=LINE,
            width=0.7,
        )
        self.y += 20

    def helplines(self) -> None:
        self.ensure(150)
        page = self.page
        assert page is not None
        page.draw_rect(pymupdf.Rect(MARGIN_X, self.y - 2, MARGIN_X + 4, self.y + 20), color=None, fill=TEAL, width=0)
        page.insert_text((MARGIN_X + 12, self.y + 12), "10. Helplines and Portals", fontname="hebo", fontsize=14, color=BRAND_DARK)
        self.y += 28
        for label, value in HELPLINES:
            self.ensure(18)
            page = self.page
            assert page is not None
            page.insert_text((MARGIN_X + 12, self.y), f"{label}: ", fontname="hebo", fontsize=9.6, color=INK)
            label_w = pymupdf.get_text_length(f"{label}: ", fontname="hebo", fontsize=9.6)
            page.insert_text((MARGIN_X + 12 + label_w, self.y), value, fontname="helv", fontsize=9.6, color=TEAL)
            self.y += 15.5
        self.y += 4
        self.paragraph(
            "Phone numbers and portals listed here are for demo purposes only. Verify them on official government websites.",
            size=8.6,
            color=MUTED,
        )

    def finish(self, path: Path) -> None:
        total = self.doc.page_count
        for index, page in enumerate(self.doc):
            page.draw_line(pymupdf.Point(MARGIN_X, 806), pymupdf.Point(PAGE_W - MARGIN_X, 806), color=LINE, width=0.7)
            page.insert_text((MARGIN_X, 822), f"Page {index + 1} of {total}", fontname="helv", fontsize=8, color=MUTED)
            right = "Demo document  |  verify details on official portals"
            right_w = pymupdf.get_text_length(right, fontname="helv", fontsize=8)
            page.insert_text((PAGE_W - MARGIN_X - right_w, 822), right, fontname="helv", fontsize=8, color=MUTED)
        self.doc.set_metadata(
            {
                "title": "Tamil Nadu Government Schemes - Demo Handbook",
                "author": "AI Government Scheme Finder (RAG demo)",
                "subject": "Demo document for testing a Retrieval-Augmented Generation app",
                "keywords": "Tamil Nadu, government schemes, RAG, demo",
            }
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(path), garbage=3, deflate=True)
        self.doc.close()


def main() -> None:
    book = Handbook()
    book.title_block()
    for scheme in SCHEMES:
        book.scheme(scheme)
    book.helplines()
    book.finish(OUTPUT)
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
