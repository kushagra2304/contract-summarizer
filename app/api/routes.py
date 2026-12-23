"""HTTP endpoints. Each one is thin: validate input, call a service or chain, shape the output.

Endpoint map (everything except /auth needs a session token):
    POST   /auth/register                create an account     -> SessionToken
    POST   /auth/login                   sign in               -> SessionToken
    POST   /auth/logout                  end this session      -> 204
    GET    /documents                    your documents        -> DocumentList
    POST   /documents                    upload a PDF          -> DocumentInfo
    GET    /documents/{doc_id}           document info         -> DocumentInfo
    DELETE /documents/{doc_id}           delete it             -> 204
    GET    /documents/{doc_id}/clauses   the parsed clauses    -> ClausesResponse
    POST   /documents/{doc_id}/simplify  simplify every clause -> SimplifyResponse
    POST   /documents/{doc_id}/risks     structured red flags  -> RisksResponse
    POST   /documents/{doc_id}/summary   map-reduce summary    -> SummaryResponse
    POST   /documents/{doc_id}/ask       cited answer (RAG)    -> AskResponse

WHY POST (not GET) for simplify/risks/summary: the first call starts expensive
LLM work. GET requests are expected to be cheap and safe to repeat, and browsers
or proxies may prefetch or retry them on their own.
"""
import hashlib
import json
import logging

from fastapi import (APIRouter, BackgroundTasks, Depends, File, HTTPException, Request, Response,
                     UploadFile, status)
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from fastapi.concurrency import run_in_threadpool

from app.api.schemas import (
    AskRequest,
    AskResponse,
    CitationOut,
    ClauseInfo,
    ClauseResult,
    ClausesResponse,
    ClauseText,
    Credentials,
    DocumentInfo,
    DocumentList,
    RiskFindingOut,
    RiskItem,
    RisksResponse,
    SessionToken,
    SimplifyResponse,
    SourceOut,
    SummaryResponse,
)
from app.chains.qa_chain import QA_PROMPT_VERSION
from app.chains.rewrite_chain import format_history
from app.chains.risk_chain import RISK_PROMPT_VERSION
from app.chains.summarize_chain import facts_to_text, group_clauses, merge_facts
from app.config import Settings, get_settings
from app.documents import DocumentService
from app.guardrails.input_guards import GuardrailViolation, check_question
from app.guardrails.output_guards import quote_is_supported
from app.observability import METRICS, TOKEN_CALLBACK
from app.qa import answer_from_sources, retrieve_sources
from app.reliability import CircuitOpenError
from app.guardrails.pii import mask, unmask, unmask_obj
from app.ingestion.parser import InvalidDocumentError
from app.retrieval.retriever import Retriever, Source
from app.schemas import Clause, ClauseRiskReport, ContractSummary
from app.storage.repository import DocumentRecord

logger = logging.getLogger(__name__)

# Status 422 = "the request was understood but its content is unusable".
# Written as a number because Starlette renamed the constant between versions.
router = APIRouter()

bearer = HTTPBearer(auto_error=False)   # reads "Authorization: Bearer ..."; adds Authorize to /docs


# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------
# FastAPI calls these for each request and passes the result into the endpoint.
# WHY: endpoints get what they need without global variables, and tests can
# swap in fakes.
def get_user_id(request: Request, cred: HTTPAuthorizationCredentials | None = Depends(bearer)) -> str:
    """Who is calling, from the session token. Every read and write is scoped to this id."""
    user_id = request.app.state.auth.user_id(cred.credentials) if cred else None
    if user_id is None:
        raise HTTPException(401, "Please sign in.", headers={"WWW-Authenticate": "Bearer"})
    return user_id


def rate_limit(
    request: Request, user_id: str = Depends(get_user_id)
) -> str:
    """Per-user rate limit on endpoints that cost model calls or CPU (Phase 8).

    The TokenBucket is created once at start-up (app.state.limiter, main.py).
    429 Too Many Requests + Retry-After tells a well-behaved client exactly
    how long to wait. Returns the user id so endpoints can depend on this
    instead of get_user_id.
    """
    wait = request.app.state.limiter.try_acquire(user_id)
    if wait > 0:
        METRICS.rate_limited += 1
        raise HTTPException(429, f"Too many requests. Try again in {wait:.0f} s.",
                            headers={"Retry-After": str(max(1, round(wait)))})
    return user_id


def auth_rate_limit(request: Request) -> None:
    """Per-address limit on sign-in and registration: slows password guessing."""
    ip = request.client.host if request.client else "unknown"
    wait = request.app.state.auth_limiter.try_acquire(ip)
    if wait > 0:
        METRICS.rate_limited += 1
        raise HTTPException(429, f"Too many attempts. Try again in {wait:.0f} s.",
                            headers={"Retry-After": str(max(1, round(wait)))})


def get_documents(request: Request) -> DocumentService:
    return request.app.state.documents


def get_chains(request: Request) -> dict:
    return request.app.state.chains


def get_record(
    doc_id: str,
    user_id: str = Depends(get_user_id),
    docs: DocumentService = Depends(get_documents),
) -> DocumentRecord:
    rec = docs.get(user_id, doc_id)
    if rec is None:
        # Also returned for another user's document: we never reveal that it exists.
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document not found.")
    return rec


def get_ready_record(rec: DocumentRecord = Depends(get_record)) -> DocumentRecord:
    if rec.status != "ready":
        raise HTTPException(409, f"Document is {rec.status}, not ready yet.")  # 409 Conflict
    return rec


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _info(rec: DocumentRecord, already_uploaded: bool = False) -> DocumentInfo:
    return DocumentInfo(
        doc_id=rec.doc_id,
        filename=rec.filename,
        status=rec.status,
        error=rec.error,
        created_at=rec.created_at,
        page_count=rec.page_count,
        characters=len(rec.full_text),
        clause_count=rec.clause_count,
        split_method=rec.split_method,
        warnings=rec.warnings,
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


def _trace_config(rec: DocumentRecord, task: str, prompt_version: str | None = None) -> dict:
    """LangChain run config: names, tags and metadata for tracing (Phase 7).

    With LangSmith (or Langfuse) switched on, every chain call shows up as a
    trace with these fields, so you can filter "all risk runs for doc X with
    prompt risk_v2". The user id is hashed: traces never need the raw id.
    """
    return {
        "callbacks": [TOKEN_CALLBACK],   # Phase 8: token / cost counting (GET /metrics)
        "run_name": task,
        "tags": [task] + ([prompt_version] if prompt_version else []),
        "metadata": {
            "doc_id": rec.doc_id,
            "user": hashlib.sha256(rec.user_id.encode()).hexdigest()[:12],
            "prompt_version": prompt_version,
        },
    }


def _error_message(exc: Exception) -> str:
    if isinstance(exc, CircuitOpenError):
        return "The AI model is temporarily unavailable. Please try again in a minute."
    return _raw_error_message(exc)


def _raw_error_message(exc: Exception) -> str:
    # Short, user-safe message. The full traceback goes to the server log.
    return f"{type(exc).__name__}: {str(exc)[:200]}"


# ---------------------------------------------------------------------------
# Accounts
# ---------------------------------------------------------------------------
# Plain "def": FastAPI runs these in the thread pool, because hashing a
# password takes tens of milliseconds of CPU and must not block the event loop.
@router.post("/auth/register", response_model=SessionToken, status_code=201, dependencies=[Depends(auth_rate_limit)])
def register(body: Credentials, request: Request) -> SessionToken:
    token = request.app.state.auth.register(body.username, body.password)
    if token is None:
        raise HTTPException(409, "That username is taken.")
    return SessionToken(token=token)


@router.post("/auth/login", response_model=SessionToken, dependencies=[Depends(auth_rate_limit)])
def login(body: Credentials, request: Request) -> SessionToken:
    token = request.app.state.auth.login(body.username, body.password)
    if token is None:
        raise HTTPException(401, "Wrong username or password.")   # never says which one
    return SessionToken(token=token)


@router.post("/auth/logout", status_code=204)
def logout(request: Request, cred: HTTPAuthorizationCredentials | None = Depends(bearer)) -> Response:
    if cred:
        request.app.state.auth.logout(cred.credentials)
    return Response(status_code=204)


# ---------------------------------------------------------------------------
# Documents
# ---------------------------------------------------------------------------
@router.get("/documents", response_model=DocumentList)
async def list_documents(
    user_id: str = Depends(get_user_id),
    docs: DocumentService = Depends(get_documents),
) -> DocumentList:
    return DocumentList(documents=[_info(r) for r in docs.list_documents(user_id)])


@router.post("/documents", response_model=DocumentInfo, status_code=status.HTTP_202_ACCEPTED)
async def upload_document(
    response: Response,
    background: BackgroundTasks,
    file: UploadFile = File(...),
    user_id: str = Depends(rate_limit),
    docs: DocumentService = Depends(get_documents),
    settings: Settings = Depends(get_settings),
) -> DocumentInfo:
    """Validate now, process in the background (Phase 8).

    202 Accepted + status "processing": poll GET /documents/{id} until
    "ready" (or "failed", with an error). 200 when this exact file was
    already uploaded (nothing to do). 422 at once for files that are not
    usable PDFs.
    """
    max_bytes = settings.max_upload_mb * 1024 * 1024
    # Read at most max_bytes + 1: enough to know the file is too big without
    # loading a huge upload fully into memory.
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(
            status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            f"File is larger than {settings.max_upload_mb} MB.",
        )
    filename = file.filename or "contract.pdf"
    try:
        rec, needs_processing = await run_in_threadpool(docs.start_ingest, user_id, data, filename)
    except InvalidDocumentError as exc:
        raise HTTPException(422, str(exc)) from exc
    if needs_processing:
        # A sync function in BackgroundTasks runs in the thread pool AFTER the
        # response is sent, so parsing + embedding never blocks the event loop.
        background.add_task(docs.process, user_id, data, filename)
        return _info(rec)
    response.status_code = status.HTTP_200_OK
    return _info(rec, already_uploaded=True)


@router.get("/documents/{doc_id}", response_model=DocumentInfo)
async def document_info(rec: DocumentRecord = Depends(get_record)) -> DocumentInfo:
    return _info(rec, already_uploaded=True)


@router.delete("/documents/{doc_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_document(
    rec: DocumentRecord = Depends(get_record),
    docs: DocumentService = Depends(get_documents),
) -> Response:
    await run_in_threadpool(docs.delete, rec.user_id, rec.doc_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/documents/{doc_id}/clauses", response_model=ClausesResponse)
async def list_clauses(
    rec: DocumentRecord = Depends(get_ready_record),
    docs: DocumentService = Depends(get_documents),
) -> ClausesResponse:
    """The clause structure found by ingestion. No LLM involved, so GET is right."""
    clauses = await run_in_threadpool(docs.clauses, rec.user_id, rec.doc_id)
    return ClausesResponse(clauses=[ClauseText(**_clause_info(c), text=c.text) for c in clauses])


# ---------------------------------------------------------------------------
# Per-clause tasks
# ---------------------------------------------------------------------------
async def _run_per_clause(chain, clauses: list[Clause], pii_map: dict, settings: Settings,
                          trace: dict | None = None) -> list:
    """Run a chain on every clause concurrently (abatch), keeping input order.

    Personal data is masked before it leaves for the LLM (Phase 6).
    return_exceptions=True keeps one failure from cancelling the other clauses.
    """
    return await chain.abatch(
        [{"clause": mask(c.text_for_model(), pii_map)} for c in clauses],
        config={"max_concurrency": settings.max_concurrency, **(trace or {})},
        return_exceptions=True,
    )


@router.post("/documents/{doc_id}/simplify", response_model=SimplifyResponse)
async def simplify(
    rec: DocumentRecord = Depends(get_ready_record),
    docs: DocumentService = Depends(get_documents),
    chains: dict = Depends(get_chains),
    settings: Settings = Depends(get_settings),
    _user: str = Depends(rate_limit),
) -> SimplifyResponse:
    async with docs.lock(f"{rec.user_id}:{rec.doc_id}:simplify"):
        cached = docs.get_result(rec.user_id, rec.doc_id, "simplify")
        if cached is not None:
            METRICS.cache_hit("simplify")
            return SimplifyResponse(items=[ClauseResult(**i) for i in cached], cached=True)

        clauses = await run_in_threadpool(docs.clauses, rec.user_id, rec.doc_id)
        outputs = await _run_per_clause(chains["simplify"], clauses, rec.pii_map, settings,
                                        _trace_config(rec, "simplify", "simplify_v1"))
        items = []
        for clause, out in zip(clauses, outputs):
            base = {**_clause_info(clause), "original": clause.text}
            if isinstance(out, Exception):
                logger.exception("simplify failed on clause %d", clause.index, exc_info=out)
                items.append(ClauseResult(**base, error=_error_message(out)))
            else:
                items.append(ClauseResult(**base, output=unmask(out, rec.pii_map)))

        # Store only complete successes, so a temporary failure can be retried.
        if all(item.error is None for item in items):
            docs.set_result(rec.user_id, rec.doc_id, "simplify", [i.model_dump() for i in items])
        return SimplifyResponse(items=items, cached=False)


def _risks_response(items: list[RiskItem], cached: bool) -> RisksResponse:
    counts = {"high": 0, "medium": 0, "low": 0}
    for item in items:
        for f in item.findings:
            counts[f.severity] += 1
    return RisksResponse(items=items, flagged_count=sum(i.has_risks for i in items),
                         counts_by_severity=counts, cached=cached)


@router.post("/documents/{doc_id}/risks", response_model=RisksResponse)
async def risks(
    rec: DocumentRecord = Depends(get_ready_record),
    docs: DocumentService = Depends(get_documents),
    chains: dict = Depends(get_chains),
    settings: Settings = Depends(get_settings),
    _user: str = Depends(rate_limit),
) -> RisksResponse:
    """Structured risk report for every clause (Phase 5)."""
    key = f"risks:{RISK_PROMPT_VERSION}"
    async with docs.lock(f"{rec.user_id}:{rec.doc_id}:risks"):
        cached = docs.get_result(rec.user_id, rec.doc_id, key)
        if cached is not None:
            METRICS.cache_hit("risks")
            return _risks_response([RiskItem(**i) for i in cached], cached=True)

        clauses = await run_in_threadpool(docs.clauses, rec.user_id, rec.doc_id)
        outputs = await _run_per_clause(chains["risk"], clauses, rec.pii_map, settings,
                                        _trace_config(rec, "risks", RISK_PROMPT_VERSION))
        items = []
        for clause, out in zip(clauses, outputs):
            base = {**_clause_info(clause), "original": clause.text}
            if isinstance(out, Exception):
                logger.exception("risk check failed on clause %d", clause.index, exc_info=out)
                items.append(RiskItem(**base, error=_error_message(out)))
                continue
            report: ClauseRiskReport = out
            # Phase 6: verify each quote against the (masked) text the model saw,
            # then unmask the finding for display.
            masked_text = mask(clause.text_for_model(), rec.pii_map)
            findings = [
                RiskFindingOut(**unmask_obj(f.model_dump(), rec.pii_map),
                               verified=quote_is_supported(f.quote, masked_text))
                for f in report.findings
            ]
            # has_risks follows the findings: a model saying has_risk=true with
            # no findings (or the reverse) is treated by what it actually listed.
            items.append(RiskItem(**base, has_risks=bool(findings), findings=findings))

        if all(item.error is None for item in items):
            docs.set_result(rec.user_id, rec.doc_id, key, [i.model_dump() for i in items])
        return _risks_response(items, cached=False)


# ---------------------------------------------------------------------------
# Whole-document tasks
# ---------------------------------------------------------------------------
@router.post("/documents/{doc_id}/summary", response_model=SummaryResponse)
async def summary(
    rec: DocumentRecord = Depends(get_ready_record),
    docs: DocumentService = Depends(get_documents),
    chains: dict = Depends(get_chains),
    settings: Settings = Depends(get_settings),
    _user: str = Depends(rate_limit),
) -> SummaryResponse:
    """Map-reduce summary over every clause (Phase 5)."""
    async with docs.lock(f"{rec.user_id}:{rec.doc_id}:summary"):
        cached = docs.get_result(rec.user_id, rec.doc_id, "summary:v2")
        if cached is not None:
            METRICS.cache_hit("summary")
            return SummaryResponse(**{**cached, "cached": True})

        clauses = await run_in_threadpool(docs.clauses, rec.user_id, rec.doc_id)
        groups = [mask(g, rec.pii_map) for g in group_clauses(clauses, settings.summary_group_chars)]
        try:
            # MAP: all groups in parallel. Here one failed group fails the whole
            # summary (return_exceptions=False): a summary silently missing a
            # part of the contract would be worse than an error with Retry.
            facts = await chains["summary_map"].abatch(
                [{"clauses": g} for g in groups],
                config={"max_concurrency": settings.max_concurrency, **_trace_config(rec, "summary_map")},
            )
            merged = merge_facts(facts)
            # REDUCE: one call over the merged facts.
            result: ContractSummary = await chains["summary_reduce"].ainvoke(
                {"facts": facts_to_text(merged)}, config=_trace_config(rec, "summary_reduce"))
        except Exception as exc:
            logger.exception("summary failed for %s", rec.doc_id)
            # 502 Bad Gateway: our server is fine, the upstream model failed.
            raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"The model failed: {_error_message(exc)}") from exc

        # Belt and braces: a fact category that stayed empty across the whole
        # contract is reliably "not mentioned", whatever the model wrote.
        empty_topics = {"termination": "termination", "money": "payment terms"}
        for field, topic in empty_topics.items():
            if not getattr(merged, field) and topic not in [t.lower() for t in result.not_mentioned]:
                result.not_mentioned.append(topic)

        result = ContractSummary(**unmask_obj(result.model_dump(), rec.pii_map))
        response = SummaryResponse(summary=result, clause_count=len(clauses), map_calls=len(groups), cached=False)
        docs.set_result(rec.user_id, rec.doc_id, "summary:v2", response.model_dump(exclude={"cached"}))
        return response


def get_retriever(request: Request) -> Retriever:
    return request.app.state.retriever


def _cache_key(search_query: str, settings: Settings) -> str:
    """Answer-cache key: same question + same prompt + same model + same retrieval
    settings -> same answer. Changing any of them must not return old answers."""
    raw = json.dumps([
        " ".join(search_query.lower().split()), QA_PROMPT_VERSION, settings.primary_provider,
        settings.primary_model, settings.retrieval_mode, settings.rerank_enabled, settings.retrieval_top_n,
    ])
    return "qa:" + hashlib.sha1(raw.encode()).hexdigest()[:16]


def _source_out(src: Source) -> SourceOut:
    c = src.clause
    return SourceOut(
        source_id=src.source_id, label=c.label, clause_number=c.clause_number, heading=c.heading,
        page_start=c.page_start, page_end=c.page_end, score=src.score,
        rerank_score=src.rerank_score, text=c.text,
    )


async def _ask_events(body: AskRequest, rec: DocumentRecord, docs: DocumentService, chains: dict,
                     retriever: Retriever, settings: Settings):
    """The /ask pipeline as a stream of events (Phase 8).

    Yields ("status", text) between steps and finally ("result", AskResponse).
    /ask consumes it silently; /ask/stream forwards every event to the
    browser, so the user sees "Searching the contract..." instead of a
    spinner for 10 seconds. HTTPExceptions are raised as before.
    """
    question = body.question.strip()
    if not question:
        raise HTTPException(422, "Question is empty.")

    # 0. Input guardrails (Phase 6): refuse injection attempts before spending
    #    anything; flag requests for advice.
    try:
        notice = check_question(question)
    except GuardrailViolation as exc:
        raise HTTPException(400, str(exc)) from exc
    pii = rec.pii_map

    # 1. Follow-up -> standalone question (only when there is history).
    search_query = question
    if body.history and settings.query_rewrite_enabled:
        yield "status", "Understanding your follow-up question..."
        try:
            rewritten = unmask((await chains["rewrite"].ainvoke({
                "history": mask(format_history([h.model_dump() for h in body.history]), pii),
                "question": mask(question, pii),
            }, config=_trace_config(rec, "rewrite"))).strip(), pii)
            # Guard against a model that rambles instead of rewriting.
            if 0 < len(rewritten) <= 500:
                search_query = rewritten
        except Exception:
            logger.exception("query rewrite failed; using the original question")

    # 2. Cached answer?
    key = _cache_key(search_query, settings)
    cached = docs.get_result(rec.user_id, rec.doc_id, key)
    if cached is not None:
        METRICS.cache_hit("ask")
        yield "result", AskResponse(**{**cached, "question": question, "notice": notice, "cached": True})
        return

    # 3-5. Retrieve, answer from masked sources, verify quotes (app/qa.py).
    yield "status", "Searching the contract..."
    try:
        sources = await retrieve_sources(search_query, rec.user_id, [rec.doc_id], retriever)
        if sources:
            yield "status", f"Reading {len(sources)} relevant clause{'s' if len(sources) != 1 else ''}..."
        result = await answer_from_sources(search_query, sources, pii, chains["qa"],
                                           run_config=_trace_config(rec, "ask", QA_PROMPT_VERSION))
    except Exception as exc:
        logger.exception("ask failed for %s", rec.doc_id)
        raise HTTPException(status.HTTP_502_BAD_GATEWAY, f"The model failed: {_error_message(exc)}") from exc

    response = AskResponse(
        question=question, search_query=search_query, found=result.found, answer=result.answer,
        citations=[
            CitationOut(source_id=c.source_id, label=c.clause.label, page_start=c.clause.page_start,
                        page_end=c.clause.page_end, quote=c.quote, verified=c.verified)
            for c in result.citations
        ],
        sources=[_source_out(s) for s in result.sources], notice=notice, cached=False,
    )
    docs.set_result(rec.user_id, rec.doc_id, key, response.model_dump(exclude={"question", "notice", "cached"}))
    yield "result", response


@router.post("/documents/{doc_id}/ask", response_model=AskResponse)
async def ask(
    body: AskRequest,
    rec: DocumentRecord = Depends(get_ready_record),
    docs: DocumentService = Depends(get_documents),
    chains: dict = Depends(get_chains),
    retriever: Retriever = Depends(get_retriever),
    settings: Settings = Depends(get_settings),
    _user: str = Depends(rate_limit),
) -> AskResponse:
    """Retrieval-augmented answer with citations (Phases 3-4), one JSON reply."""
    async for kind, payload in _ask_events(body, rec, docs, chains, retriever, settings):
        if kind == "result":
            return payload
    raise HTTPException(500, "No answer was produced.")


def _sse(event: str, data) -> str:
    """One Server-Sent Event: "event: <name>\ndata: <json>\n\n"."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


@router.post("/documents/{doc_id}/ask/stream")
async def ask_stream(
    body: AskRequest,
    rec: DocumentRecord = Depends(get_ready_record),
    docs: DocumentService = Depends(get_documents),
    chains: dict = Depends(get_chains),
    retriever: Retriever = Depends(get_retriever),
    settings: Settings = Depends(get_settings),
    _user: str = Depends(rate_limit),
) -> StreamingResponse:
    """Same as /ask, streamed as Server-Sent Events (Phase 8).

    Events: "status" {"message"}, then "result" (the AskResponse JSON) or
    "error" {"status", "detail"}.
    WHY progress events and not answer tokens: the answer is a JSON object
    whose quotes must be VERIFIED before anyone sees them (Phase 6). Streaming
    unverified tokens would show text we might have to take back.
    WHY POST + fetch, not EventSource: EventSource can only send GET requests
    without a body or custom headers (Authorization).
    Errors before the first byte (404, 409, 429) are normal HTTP errors;
    errors after it arrive as an "error" event, because the 200 status has
    already been sent.
    """
    events = _ask_events(body, rec, docs, chains, retriever, settings)
    # Run up to the first event now, so guardrail errors (400/422) are still
    # real HTTP status codes rather than events inside a 200 stream.
    try:
        first = await anext(events)
    except StopAsyncIteration:
        raise HTTPException(500, "No answer was produced.") from None

    async def stream():
        item = first
        while True:
            kind, payload = item
            if kind == "status":
                yield _sse("status", {"message": payload})
            else:
                yield _sse("result", payload.model_dump())
            try:
                item = await anext(events)
            except StopAsyncIteration:
                return
            except HTTPException as exc:
                yield _sse("error", {"status": exc.status_code, "detail": exc.detail})
                return

    # X-Accel-Buffering: tells nginx-style proxies not to buffer the stream.
    return StreamingResponse(stream(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
