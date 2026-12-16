"""Shared test helpers.

Run all tests from the project root:   pytest
"""
import pymupdf
import pytest

from app.schemas import PageText


def make_pdf(pages: list[list[str]]) -> bytes:
    """Build a PDF in memory: one list of text lines per page."""
    doc = pymupdf.open()
    for lines in pages:
        page = doc.new_page()
        y = 72
        for line in lines:
            page.insert_text((72, y), line, fontsize=10)
            y += 14
    data = doc.tobytes()
    doc.close()
    return data


def pages_from(*texts: str) -> list[PageText]:
    """Turn plain strings into PageText objects (page numbers start at 1)."""
    return [PageText(page_number=i, text=t) for i, t in enumerate(texts, start=1)]


@pytest.fixture
def pdf_factory():
    return make_pdf
