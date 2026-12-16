"""Read a PDF into per-page text with PyMuPDF.

WHY PyMuPDF instead of PyPDF2 (the v1 loader):
- Page numbers are kept. PyPDF2 code glued every page into one string, so no
  answer could ever say "page 4".
- Better text extraction (reading order, spacing) and it is much faster.
- Built-in de-hyphenation: "termi-\\nnation" at a line break becomes "termination".
- Built-in OCR hook for scanned pages (needs Tesseract installed, see below).

Licence note: PyMuPDF is AGPL-licensed (free for open-source and personal
projects; closed-source commercial use needs a paid licence). pypdf (BSD) is
the permissive alternative with weaker extraction. Knowing this trade-off is
useful in interviews.
"""
import logging

import pymupdf

from app.schemas import PageText

logger = logging.getLogger(__name__)

PDF_MAGIC = b"%PDF-"
# Text-extraction flags: PyMuPDF's defaults for plain text, plus joining words
# hyphenated across line breaks.
TEXT_FLAGS = pymupdf.TEXTFLAGS_TEXT | pymupdf.TEXT_DEHYPHENATE
# A page with fewer characters than this is treated as "probably scanned".
MIN_CHARS_PER_PAGE = 20


class InvalidDocumentError(ValueError):
    """The upload is not a usable PDF (wrong type, unreadable, encrypted, no text)."""


def parse_pdf(file_bytes: bytes, max_pages: int, ocr: bool = True) -> tuple[list[PageText], list[str]]:
    """Return (pages, warnings). Raises InvalidDocumentError on bad input.

    Blocking CPU work: the API calls it through run_in_threadpool.
    """
    # Check the first bytes, not the file name or content type (both set by the client).
    if not file_bytes.startswith(PDF_MAGIC):
        raise InvalidDocumentError("This file is not a PDF.")

    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:  # corrupted file
        raise InvalidDocumentError(f"Could not open this PDF: {exc}") from exc

    with doc:  # closes the document and frees memory even if we raise
        if doc.needs_pass:
            raise InvalidDocumentError("This PDF is password-protected. Please upload an unlocked copy.")
        if doc.page_count > max_pages:
            # Checked before extracting anything: a 2,000-page upload should not
            # cost us minutes of CPU and hundreds of LLM calls (OWASP LLM10).
            raise InvalidDocumentError(f"This PDF has {doc.page_count} pages; the limit is {max_pages}.")

        pages: list[PageText] = []
        warnings: list[str] = []
        ocr_failed = False
        for i, page in enumerate(doc, start=1):
            text = page.get_text("text", flags=TEXT_FLAGS)
            used_ocr = False

            if len(text.strip()) < MIN_CHARS_PER_PAGE and ocr and not ocr_failed:
                # Likely a scanned page (an image of text). Try OCR.
                try:
                    textpage = page.get_textpage_ocr(full=True, language="eng")
                    ocr_text = page.get_text("text", textpage=textpage, flags=TEXT_FLAGS)
                    if len(ocr_text.strip()) > len(text.strip()):
                        text, used_ocr = ocr_text, True
                except Exception as exc:
                    # Usually: Tesseract is not installed. Warn once, stop trying.
                    ocr_failed = True
                    logger.warning("OCR unavailable: %s", exc)
                    warnings.append(
                        "Some pages look scanned, but OCR is not available on this server "
                        "(install Tesseract to enable it). Those pages were skipped."
                    )

            pages.append(PageText(page_number=i, text=text, ocr_used=used_ocr))

    if sum(len(p.text.strip()) for p in pages) < 50:
        raise InvalidDocumentError(
            "No readable text found. This looks like a scanned PDF and OCR could not read it."
        )
    ocr_pages = [p.page_number for p in pages if p.ocr_used]
    if ocr_pages:
        warnings.append(f"Pages {ocr_pages} were read with OCR; check those parts for recognition errors.")
    return pages, warnings
