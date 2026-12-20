"""The ingestion pipeline: bytes in, ParsedDocument out.

    file bytes -> hash (doc_id) -> parse pages -> clean -> split into clauses

WHY one function for the whole flow: the API, a background worker (Phase 8)
and the evaluation scripts (Phase 7) all ingest documents. They must all get
exactly the same result, so the steps live in one place.
Phase 2 adds two more steps here: embed -> upsert into Qdrant.
"""
import hashlib
import re

from app.config import get_settings
from app.ingestion.cleaner import clean_pages
from app.ingestion.clause_splitter import split_into_clauses
from app.guardrails.injection import find_injection
from app.ingestion.parser import parse_pdf
from app.schemas import PageText, ParsedDocument


def document_id(file_bytes: bytes) -> str:
    """SHA-256 of the file content, shortened to 16 hex characters.

    WHY a content hash: the same file always gets the same id, so a re-upload
    is recognised and cached results are reused. (16 hex chars = 64 bits:
    collisions are practically impossible at this scale.)
    """
    return hashlib.sha256(file_bytes).hexdigest()[:16]


CONTRACT_WORDS = re.compile(
    r"\b(agreement|contract|party|parties|shall|hereby|term|terminate|termination|"
    r"obligations?|liability|indemnif\w*|governing law|confidential\w*|clause|whereas)\b",
    re.IGNORECASE,
)


def looks_like_contract(text: str) -> bool:
    """Cheap upload guard: does the text use contract vocabulary at all?

    WHY a heuristic and not an LLM call: it is free and instant, and it only
    produces a warning, never a rejection. 8 distinct contract words per
    document is a low bar that recipes and novels rarely reach.
    """
    found = {m.group(0).lower() for m in CONTRACT_WORDS.finditer(text[:50_000])}
    return len(found) >= 8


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

    # Phase 6: visible text that reads like instructions to an AI.
    suspicious = [c.label for c in clauses if find_injection(c.text)]
    if suspicious:
        warnings.append(
            "These parts contain text that looks like instructions to an AI system: "
            + ", ".join(suspicious[:5]) + ". They are treated as contract text only."
        )

    full_text = "\n\n".join(p.text for p in pages if p.text)
    if not looks_like_contract(full_text):
        warnings.append("This document does not look like a contract; results may not be meaningful.")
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


def ingest_text(text: str, doc_id: str, filename: str = "text") -> ParsedDocument:
    """Ingest plain text instead of a PDF (Phase 7: CUAD contracts come as text).

    Same cleaning and clause splitting as PDFs, so evaluation measures the real
    pipeline. Text is treated as one page; page numbers are not meaningful here.
    """
    settings = get_settings()
    pages = clean_pages([PageText(page_number=1, text=text)])
    clauses, method = split_into_clauses(
        doc_id, pages, max_chars=settings.clause_max_chars, overlap_chars=settings.clause_overlap_chars
    )
    return ParsedDocument(
        doc_id=doc_id, filename=filename, page_count=1, pages=pages,
        full_text=pages[0].text, clauses=clauses, split_method=method, warnings=[],
    )
