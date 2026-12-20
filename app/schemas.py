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
    section_id: str = Field(
        default="",
        description='"<doc_id>:s<n>": shared by all parts of one split clause (parent-child retrieval)',
    )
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


# --- Phase 3: grounded answers -----------------------------------------------
class Citation(BaseModel):
    """One piece of evidence for an answer."""

    source_id: str = Field(description='The id of the source used, exactly as given, e.g. "S2"')
    quote: str = Field(description="Exact words copied from that source that support the answer (max 40 words)")


class Answer(BaseModel):
    """What the Q&A model must return. Validated by Pydantic before we use it."""

    found: bool = Field(description="false if the sources do not contain the answer")
    answer: str = Field(description="Plain-English answer for a non-lawyer, 1-5 sentences")
    citations: list[Citation] = Field(default_factory=list, description="Evidence for every claim; empty if found is false")


# --- Phase 5: structured risk analysis ---------------------------------------
# A closed list of categories instead of free text. WHY: findings can be
# counted, filtered and compared with expert labels (CUAD, Phase 7).
RiskCategory = Literal[
    "uncapped_liability", "liability_cap", "indemnity", "termination", "auto_renewal",
    "payment_penalty", "non_compete", "confidentiality", "ip_assignment",
    "governing_law_jurisdiction", "dispute_resolution", "unilateral_change",
    "data_protection", "ambiguous_language", "prompt_injection", "other",
]
Severity = Literal["low", "medium", "high"]


class RiskFinding(BaseModel):
    category: RiskCategory
    severity: Severity
    affected_party: str = Field(max_length=60, description='Who bears the risk, as named in the contract, or "both" / "unclear"')
    quote: str = Field(description="Exact risky words copied from the clause (max 40 words)")
    explanation: str = Field(description="Why this is risky, in plain English, max 60 words")
    question_to_ask: str = Field(description="One question the reader could raise before signing")


class ClauseRiskReport(BaseModel):
    """What the risk model returns for ONE clause."""

    has_risk: bool = Field(description="true if the clause contains at least one risk")
    findings: list[RiskFinding] = Field(default_factory=list, description="Empty when has_risk is false")


# --- Phase 5: map-reduce summary -------------------------------------------
class ClauseFacts(BaseModel):
    """MAP step: facts extracted from a group of clauses. Short phrases, not essays."""

    parties: list[str] = Field(default_factory=list, description="Parties and their roles")
    dates_and_duration: list[str] = Field(default_factory=list, description="Start date, term, renewal, deadlines")
    money: list[str] = Field(default_factory=list, description="Amounts, payment schedule, late fees, penalties")
    obligations: list[str] = Field(default_factory=list, description='Key duties, as "Party: duty"')
    termination: list[str] = Field(default_factory=list, description="How and when the contract can end, notice periods")
    other_notable: list[str] = Field(default_factory=list, description="Liability, indemnity, IP, confidentiality, disputes, anything unusual")


class ContractSummary(BaseModel):
    """REDUCE step: the final summary shown to the user."""

    overview: str = Field(description="2-3 sentences: what this contract is and between whom")
    parties: list[str] = Field(default_factory=list)
    duration: str = Field(description='Term, start date and renewal, or "Not stated"')
    payment: str = Field(description='Amounts, schedule and penalties, or "Not stated"')
    obligations: list[str] = Field(default_factory=list, description='"Party: duty" items')
    termination: str = Field(description='How each party can end it and with what notice, or "Not stated"')
    notable_points: list[str] = Field(default_factory=list, description="Unusual or one-sided terms worth attention")
    not_mentioned: list[str] = Field(default_factory=list, description="Standard topics the contract does not cover")
