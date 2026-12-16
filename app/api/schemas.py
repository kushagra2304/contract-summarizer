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


class DocumentInfo(BaseModel):
    doc_id: str
    filename: str
    page_count: int
    characters: int
    clause_count: int
    split_method: Literal["clauses", "fallback"] = Field(
        description='"clauses" if numbered clauses were found, "fallback" for equal-sized sections'
    )
    warnings: list[str]
    already_uploaded: bool = Field(description="True if this exact file was uploaded before")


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


class RiskItem(ClauseResult):
    has_risks: bool = False


class RisksResponse(BaseModel):
    items: list[RiskItem]
    flagged_count: int
    cached: bool


class SummaryResponse(BaseModel):
    summary: str
    truncated: bool = Field(description="True if only the start of a long contract was used")
    cached: bool


class AskRequest(BaseModel):
    # min/max length is the first input guardrail: empty questions are rejected
    # and very long ones can't inflate your token bill.
    question: str = Field(min_length=1, max_length=500)


class AskResponse(BaseModel):
    question: str
    answer: str
    truncated: bool
    cached: bool
