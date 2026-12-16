import pytest

from app.ingestion.parser import InvalidDocumentError, parse_pdf


def test_reads_text_per_page(pdf_factory):
    data = pdf_factory([["1. Term. This agreement starts today and lasts one year."],
                        ["2. Fees. The client pays INR 10,000 every month."]])
    pages, warnings = parse_pdf(data, max_pages=10, ocr=False)
    assert [p.page_number for p in pages] == [1, 2]
    assert "starts today" in pages[0].text
    assert "INR 10,000" in pages[1].text
    assert warnings == []


def test_rejects_non_pdf():
    with pytest.raises(InvalidDocumentError, match="not a PDF"):
        parse_pdf(b"hello, I am a text file", max_pages=10)


def test_rejects_too_many_pages(pdf_factory):
    data = pdf_factory([["page text that is long enough to count"]] * 5)
    with pytest.raises(InvalidDocumentError, match="limit is 3"):
        parse_pdf(data, max_pages=3)


def test_rejects_pdf_without_text(pdf_factory):
    data = pdf_factory([[], []])  # blank pages, like an unreadable scan
    with pytest.raises(InvalidDocumentError, match="No readable text"):
        parse_pdf(data, max_pages=10, ocr=False)
