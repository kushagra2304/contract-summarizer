"""The ingestion pipeline: bytes in, ParsedDocument out.

    file bytes -> hash (doc_id) -> parse pages -> clean -> split into clauses

WHY one function for the whole flow: the API, a background worker (Phase 8)
and the evaluation scripts (Phase 7) all ingest documents. They must all get
exactly the same result, so the steps live in one place.
Phase 2 adds two more steps here: embed -> upsert into Qdrant.
"""
import hashlib

from app.config import get_settings
from app.ingestion.cleaner import clean_pages
from app.ingestion.clause_splitter import split_into_clauses
from app.ingestion.parser import parse_pdf
from app.schemas import ParsedDocument


def document_id(file_bytes: bytes) -> str:
    """SHA-256 of the file content, shortened to 16 hex characters.

    WHY a content hash: the same file always gets the same id, so a re-upload
    is recognised and cached results are reused. (16 hex chars = 64 bits:
    collisions are practically impossible at this scale.)
    """
    return hashlib.sha256(file_bytes).hexdigest()[:16]


def ingest_pdf(file_bytes: bytes, filename: str) -> ParsedDocument:
    """Run the full pipeline. Raises parser.InvalidDocumentError for bad files.

    Blocking CPU work: call it through run_in_threadpool from async code.
    """
    settings = get_settings()
    doc_id = document_id(file_bytes)

    pages, warnings = parse_pdf(file_bytes, max_pages=settings.max_pages, ocr=settings.ocr_enabled)
    pages = clean_pages(pages)
    clauses, method = split_into_clauses(
        doc_id,
        pages,
        max_chars=settings.clause_max_chars,
        overlap_chars=settings.clause_overlap_chars,
    )

    if method == "fallback":
        warnings.append(
            "No numbered clause structure was found, so the text was split into "
            "equal-sized sections instead of clauses."
        )

    full_text = "\n\n".join(p.text for p in pages if p.text)
    return ParsedDocument(
        doc_id=doc_id,
        filename=filename,
        page_count=len(pages),
        pages=pages,
        full_text=full_text,
        clauses=clauses,
        split_method=method,
        warnings=warnings,
    )
