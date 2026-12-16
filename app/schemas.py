"""Domain models shared by ingestion, retrieval and chains.

These describe the *data* of the system (pages, clauses). The shapes of HTTP
requests and responses live separately in app/api/schemas.py, because the API
may show less (or differently named) data than the system stores internally.
"""
from typing import Literal

from pydantic import BaseModel, Field


class PageText(BaseModel):
    page_number: int = Field(ge=1, description="1-based, as printed in PDF viewers")
    text: str
    ocr_used: bool = False


class Clause(BaseModel):
    """One retrievable unit of a contract: a clause, or part of a long clause.

    WHY so much metadata: every field is used later.
    - clause_number + heading: shown to users and prepended before embedding,
      so a fragment like "within thirty (30) days" still says what it is about.
    - page_start / page_end: citations ("Clause 7.2, page 4").
    - part / parts: a long clause split in pieces can be reassembled
      (parent-child retrieval, Phase 4).
    - clause_id: stable id -> deterministic vector-DB ids in Phase 2.
    """

    doc_id: str
    clause_id: str = Field(description='"<doc_id>:<index>", unique and stable')
    index: int = Field(ge=0, description="Position in the document, 0-based")
    clause_number: str = Field(default="", description='"7.2", "IV", or "" when unnumbered')
    heading: str = Field(default="", description='"Termination for Cause", or ""')
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    part: int = Field(default=1, ge=1, description="Which piece of a split clause")
    parts: int = Field(default=1, ge=1, description="How many pieces the clause was split into")
    text: str

    @property
    def label(self) -> str:
        """Human-readable name, e.g. 'Clause 7.2 — Termination (part 2/3)'."""
        if self.clause_number and self.heading:
            name = f"Clause {self.clause_number} — {self.heading}"
        elif self.clause_number:
            name = f"Clause {self.clause_number}"
        elif self.heading:
            name = self.heading
        else:
            name = f"Section {self.index + 1}"
        return f"{name} (part {self.part}/{self.parts})" if self.parts > 1 else name

    def text_for_model(self) -> str:
        """Clause text with its number and heading on top.

        This is what the LLM (and, in Phase 2, the embedding model) sees.
        """
        title = " ".join(x for x in (self.clause_number, self.heading) if x)
        return f"{title}\n{self.text}" if title else self.text


SplitMethod = Literal["clauses", "fallback"]


class ParsedDocument(BaseModel):
    """Everything ingestion produces for one uploaded file."""

    doc_id: str
    filename: str
    page_count: int
    pages: list[PageText]
    full_text: str = Field(description="Cleaned text of all pages, used by summary and Q&A until Phases 3 and 5")
    clauses: list[Clause]
    split_method: SplitMethod
    warnings: list[str] = []
