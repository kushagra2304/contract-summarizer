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


# Hidden-text detection (Phase 6). Text a human reader cannot see is a classic
# way to plant prompt injections: white text on a white page, or 1-pt text.
MIN_VISIBLE_FONT_SIZE = 2.0
NEAR_WHITE = 240   # each RGB channel >= this counts as white


def _is_hidden(span: dict) -> bool:
    color = span.get("color", 0)
    r, g, b = (color >> 16) & 255, (color >> 8) & 255, color & 255
    return (
        span.get("size", 12) < MIN_VISIBLE_FONT_SIZE
        or span.get("alpha", 255) == 0                       # fully transparent
        or (r >= NEAR_WHITE and g >= NEAR_WHITE and b >= NEAR_WHITE)
    )


def _visible_text(page: pymupdf.Page) -> tuple[str, str]:
    """Return (visible_text, hidden_text) for one page.

    WHY "dict" instead of plain "text" extraction: dict mode gives every span
    (a run of text with one font, size and colour), so we can drop the spans a
    human cannot see. Blocks and lines are joined the same way plain text
    extraction joins them.
    """
    data = page.get_text("dict", flags=TEXT_FLAGS)
    blocks, hidden = [], []
    for block in data["blocks"]:
        if block.get("type") != 0:       # 0 = text block (1 = image)
            continue
        lines = []
        for line in block["lines"]:
            parts = []
            for span in line["spans"]:
                (hidden if _is_hidden(span) else parts).append(span["text"])
            if parts:
                lines.append("".join(parts))
        if lines:
            blocks.append(_join_lines(lines))
    return "\n".join(blocks), " ".join(t.strip() for t in hidden if t.strip())


def _join_lines(lines: list[str]) -> str:
    """Join a block's lines, re-joining words hyphenated across a line break.

    PyMuPDF's TEXT_DEHYPHENATE flag works for plain "text" extraction but not
    in "dict" mode, so we do it here: "termi-" + "nation" -> "termination".
    Only when the next line starts with a lowercase letter, so real hyphens
    before capitalised words ("Non-" + "Disclosure") are kept.
    """
    out = lines[0]
    for line in lines[1:]:
        if len(out) > 1 and out.endswith("-") and out[-2].isalpha() and line[:1].islower():
            out = out[:-1] + line
        else:
            out += "\n" + line
    return out


class InvalidDocumentError(ValueError):
    """The upload is not a usable PDF (wrong type, unreadable, encrypted, no text)."""


def _open_checked(file_bytes: bytes, max_pages: int) -> pymupdf.Document:
    """Open a PDF and run the cheap checks. Raises InvalidDocumentError."""
    # Check the first bytes, not the file name or content type (both set by the client).
    if not file_bytes.startswith(PDF_MAGIC):
        raise InvalidDocumentError("This file is not a PDF.")
    try:
        doc = pymupdf.open(stream=file_bytes, filetype="pdf")
    except Exception as exc:  # corrupted file
        raise InvalidDocumentError(f"Could not open this PDF: {exc}") from exc
    if doc.needs_pass:
        doc.close()
        raise InvalidDocumentError("This PDF is password-protected. Please upload an unlocked copy.")
    if doc.page_count > max_pages:
        # Checked before extracting anything: a 2,000-page upload should not
        # cost us minutes of CPU and hundreds of LLM calls (OWASP LLM10).
        count = doc.page_count
        doc.close()
        raise InvalidDocumentError(f"This PDF has {count} pages; the limit is {max_pages}.")
    return doc


def check_pdf(file_bytes: bytes, max_pages: int) -> int:
    """Fast validation before background processing (Phase 8). Returns the page count.

    Takes milliseconds, so the upload request can still answer 422 straight
    away for a wrong file, before the slow work moves to the background.
    """
    with _open_checked(file_bytes, max_pages) as doc:
        return doc.page_count


def parse_pdf(file_bytes: bytes, max_pages: int, ocr: bool = True) -> tuple[list[PageText], list[str]]:
    """Return (pages, warnings). Raises InvalidDocumentError on bad input.

    Blocking CPU work: the API calls it through run_in_threadpool.
    """
    with _open_checked(file_bytes, max_pages) as doc:  # closes the document even if we raise
        pages: list[PageText] = []
        warnings: list[str] = []
        ocr_failed = False
        hidden_pages: list[int] = []
        for i, page in enumerate(doc, start=1):
            text, hidden = _visible_text(page)
            if len(hidden) >= 10:
                # Hidden text is REMOVED from what we analyse (a human signing the
                # contract never sees it) and reported as a warning.
                hidden_pages.append(i)
                logger.warning("Page %d has hidden text: %r", i, hidden[:200])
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
    if hidden_pages:
        warnings.append(
            f"Pages {hidden_pages} contain hidden text (white or tiny font). It was removed "
            "from the analysis; hidden text in a contract can be an attempt to manipulate AI tools."
        )
    ocr_pages = [p.page_number for p in pages if p.ocr_used]
    if ocr_pages:
        warnings.append(f"Pages {ocr_pages} were read with OCR; check those parts for recognition errors.")
    return pages, warnings
