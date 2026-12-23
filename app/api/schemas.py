"""Request and response shapes of the HTTP API.

WHY Pydantic models for the API:
- FastAPI validates every request against them and returns a clear 422 error
  for bad input, before our code runs.
- Responses are checked too, so the frontend can rely on the exact shape.
- They generate the OpenAPI docs at http://localhost:8000/docs automatically.
The TypeScript types in frontend/lib/types.ts mirror these classes one to one.
"""
from typing import Literal

from pydantic import BaseModel, Field

from app.schemas import ContractSummary, RiskFinding


class Credentials(BaseModel):
    username: str = Field(min_length=3, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    password: str = Field(min_length=8, max_length=128)


class SessionToken(BaseModel):
    token: str = Field(description='Send as "Authorization: Bearer <token>"')


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    status: Literal["processing", "ready", "failed"]
    error: str | None = None
    created_at: float = Field(description="Unix timestamp of the upload")
    page_count: int
    characters: int
    clause_count: int
    split_method: Literal["clauses", "fallback"] = Field(
        description='"clauses" if numbered clauses were found, "fallback" for equal-sized sections'
    )
    warnings: list[str]
    already_uploaded: bool = Field(description="True if this exact file was uploaded before")


class DocumentList(BaseModel):
    documents: list[DocumentInfo]


class ClauseInfo(BaseModel):
    """Where a piece of text comes from. Shared by every per-clause result."""

    index: int
    clause_number: str
    heading: str
    label: str = Field(description='Ready-to-show name, e.g. "Clause 7.2 — Termination"')
    page_start: int
    page_end: int
    part: int
    parts: int


class ClauseText(ClauseInfo):
    text: str


class ClausesResponse(BaseModel):
    clauses: list[ClauseText]


class ClauseResult(ClauseInfo):
    """One clause's outcome. Exactly one of output / error is set."""

    original: str
    output: str | None = None
    error: str | None = None


class SimplifyResponse(BaseModel):
    items: list[ClauseResult]
    cached: bool


class RiskFindingOut(RiskFinding):
    verified: bool = Field(default=True, description="Quote found in the clause (Phase 6)")


class RiskItem(ClauseInfo):
    """One clause's risk report. error is set instead when the analysis failed."""

    original: str
    has_risks: bool = False
    findings: list[RiskFindingOut] = Field(default_factory=list)
    error: str | None = None


class RisksResponse(BaseModel):
    items: list[RiskItem]
    flagged_count: int
    counts_by_severity: dict[str, int] = Field(description='e.g. {"high": 2, "medium": 3, "low": 1}')
    cached: bool


class SummaryResponse(BaseModel):
    summary: ContractSummary
    clause_count: int = Field(description="Every clause was read (map-reduce)")
    map_calls: int = Field(description="How many MAP calls were made")
    cached: bool


class HistoryTurn(BaseModel):
    question: str = Field(max_length=500)
    answer: str = Field(max_length=4000)


class AskRequest(BaseModel):
    # min/max length is the first input guardrail: empty questions are rejected
    # and very long ones can't inflate your token bill.
    question: str = Field(min_length=1, max_length=500)
    # Earlier turns, newest last, so follow-ups like "what about late payment?"
    # can be rewritten into standalone questions. Capped to keep prompts small.
    history: list[HistoryTurn] = Field(default_factory=list, max_length=6)


class SourceOut(BaseModel):
    """A clause the answer was based on (what the model was shown)."""

    source_id: str
    label: str
    clause_number: str
    heading: str
    page_start: int
    page_end: int
    score: float = Field(description="Search score (RRF, cosine or BM25 depending on mode)")
    rerank_score: float | None = Field(default=None, description="Cross-encoder score, if reranking ran")
    text: str


class CitationOut(BaseModel):
    source_id: str
    label: str
    page_start: int
    page_end: int
    quote: str
    verified: bool = Field(default=True, description="Quote found word-for-word (fuzzy) in the cited clause (Phase 6)")


class AskResponse(BaseModel):
    question: str
    search_query: str = Field(description="The standalone question used for retrieval (after rewriting)")
    found: bool
    answer: str
    citations: list[CitationOut]
    sources: list[SourceOut]
    notice: str | None = Field(default=None, description="Shown with the answer, e.g. a not-legal-advice note (Phase 6)")
    cached: bool
