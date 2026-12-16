from app.ingestion.cleaner import clean_pages
from tests.conftest import pages_from


def test_removes_repeated_headers_and_page_numbers():
    pages = pages_from(*[
        f"ACME MSA - CONFIDENTIAL\n{n}. Clause {n} heading\nBody line about topic {n * 7}.\n"
        f"Another body line for page {n}.\nMore body text.\nClosing line {n}.\nPage {n} of 4"
        for n in range(1, 5)
    ])
    cleaned = clean_pages(pages)
    for page in cleaned:
        assert "ACME MSA" not in page.text
        assert "Page" not in page.text
        assert "More body text." in page.text


def test_keeps_body_line_that_matches_a_header_pattern():
    # "3" in the middle of a page (e.g. a table cell) must not be removed.
    pages = pages_from("Header line\nIntro\nTable:\n3\nAfter table\nEnd one\nEnd two\nEnd three")
    assert "\n3\n" in clean_pages(pages)[0].text


def test_normalizes_ligatures_and_spaces():
    pages = pages_from("The ﬁnal   invoice is due.")
    assert clean_pages(pages)[0].text == "The final invoice is due."


def test_short_documents_keep_their_first_lines():
    # With fewer than 3 pages we can't tell headers from content: keep everything.
    pages = pages_from("SERVICE AGREEMENT\n1. Term. One year.", "SERVICE AGREEMENT\n2. Fees. INR 500.")
    assert all("SERVICE AGREEMENT" in p.text for p in clean_pages(pages))
