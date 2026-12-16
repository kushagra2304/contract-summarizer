"""HTTP endpoints. Each one is thin: validate input, call a chain, shape the output.

Endpoint map:
    POST /documents                    upload a PDF          -> DocumentInfo
    GET  /documents/{doc_id}           document info         -> DocumentInfo
    GET  /documents/{doc_id}/clauses   the parsed clauses    -> ClausesResponse
    POST /documents/{doc_id}/simplify  simplify every clause -> SimplifyResponse
    POST /documents/{doc_id}/risks     find red flags        -> RisksResponse
    POST /documents/{doc_id}/summary   summarize             -> SummaryResponse
    POST /documents/{doc_id}/ask       answer a question     -> AskResponse

WHY POST (not GET) for simplify/risks/summary: the first call starts expensive
LLM work. GET requests are expected to be cheap and safe to repeat, and browsers
or proxies may prefetch or retry them on their own.
"""
import logging

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool

from app.api.schemas import (
    AskRequest,
    AskResponse,
    ClauseInfo,
    ClauseResult,
    ClausesResponse,
    ClauseText,
    DocumentInfo,
    RiskItem,
    RisksResponse,
    SimplifyResponse,
    SummaryResponse,
)
from app.chains.risk_chain import has_risks
from app.config import Settings, get_settings
from app.documents import Document, DocumentStore
from app.ingestion.parser import InvalidDocumentError
from app.ingestion.pipeline import document_id, ingest_pdf
from app.schemas import Clause

logger = logging.getLogger(__name__)

# Status 422 = "the request was understood but its content is unusable".
# Written as a number because Starlette renamed the constant between versions.
router = APIRouter()


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
# FastAPI calls these for each request and passes the result into the endpoint.
# WHY: endpoints get what they need without global variables, and tests can
# swap in fakes with app.dependency_overrides.
def get_store(request: Request) -> DocumentStore:
    return request.app.state.store


def get_chains(request: Request) -> dict:
    return request.app.state.chains


def get_document(doc_id: str, store: DocumentStore = Depends(get_store)) -> Document:
    doc = store.get(doc_id)
    if doc is None:
        # 404 also happens after a server restart, because documents live in
        # memory until Phase 2. The frontend then asks for a re-upload.
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found. Please upload it again.")
    return doc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _info(doc: Document, already_uploaded: bool) -> DocumentInfo:
    p = doc.parsed
    return DocumentInfo(
        doc_id=p.doc_id,
        filename=p.filename,
        page_count=p.page_count,
        characters=len(p.full_text),
        clause_count=len(p.clauses),
        split_method=p.split_method,
        warnings=p.warnings,
        already_uploaded=already_uploaded,
    )


def _clause_info(c: Clause) -> dict:
    """The location fields every per-clause response carries."""
    return ClauseInfo(
        index=c.index,
        clause_number=c.clause_number,
        heading=c.heading,
        label=c.label,
        page_start=c.page_start,
        page_end=c.page_end,
        part=c.part,
        parts=c.parts,
    ).model_dump()


def _fit_to_context(text: str, settings: Settings) -> tuple[str, bool]:
    """Cut text to MAX_CONTEXT_CHARS. Temporary until Phases 3 and 5."""
    limit = settings.max_context_chars
    return (text[:limit], True) if len(text) > limit else (text, False)


def _error_message(exc: Exception) -> str:
    # Short, user-safe message. The full traceback goes to the server log.
    return f"{type(exc).__name__}: {str(exc)[:200]}"


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------
@router.post("/documents", response_model=DocumentInfo, status_code=status.HTTP_201_CREATED)
async def upload_document(
    file: UploadFile = File(...),
    store: DocumentStore = Depends(get_store),
    settings: Settings = Depends(get_settings),
) -> DocumentInfo:
    max_bytes = settings.max_upload_mb * 1024 * 1024
    # Read at most max_bytes + 1: enough to know the file is too big without
    # loading a huge upload fully into memory.
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            f"File is larger than {settings.max_upload_mb} MB.",
        )

    # Hash first: a re-upload of the same file skips parsing entirely.
    existing = store.get(document_id(data))
    if existing is not None:
        return _info(existing, already_uploaded=True)

    try:
        # Parsing is blocking CPU work. Running it directly inside an async
        # endpoint would freeze the whole server (every other request waits).
        # run_in_threadpool moves it to a worker thread.
        parsed = await run_in_threadpool(ingest_pdf, data, file.filename or "contract.pdf")
    except InvalidDocumentError as exc:
        raise HTTPException(422, str(exc)) from exc

    doc = store.add(parsed)
    logger.info(
        "Stored document %s: %d pages, %d clauses (%s)",
        doc.doc_id, parsed.page_count, len(parsed.clauses), parsed.split_method,
    )
    return _info(doc, already_uploaded=False)


@router.get("/documents/{doc_id}", response_model=DocumentInfo)
async def document_info(doc: Document = Depends(get_document)) -> DocumentInfo:
    return _info(doc, already_uploaded=True)


@router.get("/documents/{doc_id}/clauses", response_model=ClausesResponse)
async def list_clauses(doc: Document = Depends(get_document)) -> ClausesResponse:
    """The clause structure found by ingestion. No LLM involved, so GET is right:
    it is cheap and safe to repeat. Useful to check how well a contract was split."""
    return ClausesResponse(
        clauses=[ClauseText(**_clause_info(c), text=c.text) for c in doc.parsed.clauses]
    )


# ---------------------------------------------------------------------------
# Per-clause tasks
# ---------------------------------------------------------------------------
async def _run_per_clause(chain, doc: Document, settings: Settings) -> list:
    """Run a chain on every clause concurrently.

    Each clause is sent with its number and heading on top (text_for_model),
    so the model knows what "the said period" in clause 7.2 is about.
    abatch = async batch: up to MAX_CONCURRENCY calls in flight at once, without
    blocking the server. return_exceptions=True keeps one failure from
    cancelling the other clauses.
    """
    return await chain.abatch(
        [{"clause": c.text_for_model()} for c in doc.parsed.clauses],
        config={"max_concurrency": settings.max_concurrency},
        return_exceptions=True,
    )


@router.post("/documents/{doc_id}/simplify", response_model=SimplifyResponse)
async def simplify(
    doc: Document = Depends(get_document),
    store: DocumentStore = Depends(get_store),
    chains: dict = Depends(get_chains),
    settings: Settings = Depends(get_settings),
) -> SimplifyResponse:
    async with store.lock(f"{doc.doc_id}:simplify"):
        if "simplify" in doc.results:
            return SimplifyResponse(items=doc.results["simplify"], cached=True)

        outputs = await _run_per_clause(chains["simplify"], doc, settings)
        items = []
        for clause, out in zip(doc.parsed.clauses, outputs):
            base = {**_clause_info(clause), "original": clause.text}
            if isinstance(out, Exception):
                logger.exception("simplify failed on clause %d", clause.index, exc_info=out)
                items.append(ClauseResult(**base, error=_error_message(out)))
            else:
                items.append(ClauseResult(**base, output=out))

        # Cache only complete successes, so a temporary failure can be retried.
        if all(item.error is None for item in items):
            doc.results["simplify"] = items
        return SimplifyResponse(items=items, cached=False)


@router.post("/documents/{doc_id}/risks", response_model=RisksResponse)
async def risks(
    doc: Document = Depends(get_document),
    store: DocumentStore = Depends(get_store),
    chains: dict = Depends(get_chains),
    settings: Settings = Depends(get_settings),
) -> RisksResponse:
    async with store.lock(f"{doc.doc_id}:risks"):
        if "risks" in doc.results:
            items = doc.results["risks"]
            return RisksResponse(items=items, flagged_count=sum(i.has_risks for i in items), cached=True)

        outputs = await _run_per_clause(chains["risk"], doc, settings)
        items = []
        for clause, out in zip(doc.parsed.clauses, outputs):
            base = {**_clause_info(clause), "original": clause.text}
            if isinstance(out, Exception):
                logger.exception("risk check failed on clause %d", clause.index, exc_info=out)
                items.append(RiskItem(**base, error=_error_message(out)))
            else:
                items.append(RiskItem(**base, output=out, has_risks=has_risks(out)))

        if all(item.error is None for item in items):
            doc.results["risks"] = items
        return RisksResponse(items=items, flagged_count=sum(i.has_risks for i in items), cached=False)


# ---------------------------------------------------------------------------
# Whole-document tasks
# ---------------------------------------------------------------------------
@router.post("/documents/{doc_id}/summary", response_model=SummaryResponse)
async def summary(
    doc: Document = Depends(get_document),
    store: DocumentStore = Depends(get_store),
    chains: dict = Depends(get_chains),
    settings: Settings = Depends(get_settings),
) -> SummaryResponse:
    async with store.lock(f"{doc.doc_id}:summary"):
        contract_text, truncated = _fit_to_context(doc.parsed.full_text, settings)
        if "summary" in doc.results:
            return SummaryResponse(summary=doc.results["summary"], truncated=truncated, cached=True)
        try:
            result = await chains["summarize"].ainvoke({"contract": contract_text})
        except Exception as exc:
            logger.exception("summary failed for %s", doc.doc_id)
            # 502 Bad Gateway: our server is fine, the upstream model failed.
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"The model failed: {_error_message(exc)}") from exc
        doc.results["summary"] = result
        return SummaryResponse(summary=result, truncated=truncated, cached=False)


@router.post("/documents/{doc_id}/ask", response_model=AskResponse)
async def ask(
    body: AskRequest,
    doc: Document = Depends(get_document),
    chains: dict = Depends(get_chains),
    settings: Settings = Depends(get_settings),
) -> AskResponse:
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "Question is empty.")

    # Same question (ignoring case and extra spaces) -> same cached answer.
    cache_key = "qa:" + " ".join(question.lower().split())
    contract_text, truncated = _fit_to_context(doc.parsed.full_text, settings)
    if cache_key in doc.results:
        return AskResponse(question=question, answer=doc.results[cache_key], truncated=truncated, cached=True)

    try:
        answer = await chains["qa"].ainvoke({"contract": contract_text, "question": question})
    except Exception as exc:
        logger.exception("ask failed for %s", doc.doc_id)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"The model failed: {_error_message(exc)}") from exc
    doc.results[cache_key] = answer
    return AskResponse(question=question, answer=answer, truncated=truncated, cached=False)
