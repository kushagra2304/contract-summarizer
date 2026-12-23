"""Shared test helpers.

Run all tests from the project root:   pytest
"""
import os

# Tests never touch your real data/ folder or need a real token: storage runs
# in memory. Set before any app module reads the settings.
os.environ.update(
    SQLITE_PATH=":memory:",
    QDRANT_PATH=":memory:",
    HUGGINGFACEHUB_API_TOKEN=os.environ.get("HUGGINGFACEHUB_API_TOKEN", "hf_test_dummy"),
    GROQ_API_KEY="gsk_test_dummy",   # tests never call a real model
    LANGSMITH_TRACING="false",
    RATE_LIMIT_BURST="1000",   # tests fire many requests quickly; one test lowers it on purpose
)

import pymupdf  # noqa: E402
import pytest  # noqa: E402

from app.schemas import PageText  # noqa: E402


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
