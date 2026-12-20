"""Evaluation datasets: one format, two sources (Phase 7).

An EvalCase is one question about one contract plus the "gold" answer key:
which clause sections hold the answer. Everything else (metrics, scripts)
only sees EvalCases, so adding a new dataset means writing one loader.

Sources
- "sample": eval/sample/, 1 hand-labelled contract, 12 questions. Runs in
  seconds; good for learning and for CI smoke tests.
- "cuad":   real contracts annotated by lawyers (eval/cuad.py). Slower, but
  the numbers mean something.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

from app.ingestion.pipeline import ingest_text
from app.schemas import ParsedDocument

from eval.cuad import CATEGORY_QUESTIONS, RISK_MAP, load_cuad, span_in_clause

SAMPLE_DIR = Path(__file__).parent / "sample"


@dataclass
class EvalCase:
    doc_id: str
    question: str
    relevant: set[str]                 # gold section_ids ("<doc_id>:s<n>")
    answerable: bool
    risk_category: str | None = None   # for the risk evaluation
    gold_spans: list[str] = field(default_factory=list)


@dataclass
class EvalSet:
    documents: list[ParsedDocument]
    cases: list[EvalCase]


def load_sample() -> EvalSet:
    doc = ingest_text((SAMPLE_DIR / "contract.txt").read_text(encoding="utf-8"), "sample", "sample.txt")
    by_number = {c.clause_number: c.section_id for c in doc.clauses}
    cases = [
        EvalCase(
            doc_id=doc.doc_id,
            question=q["question"],
            relevant={by_number[n] for n in q["relevant_sections"]},
            answerable=q["answerable"],
            risk_category=q.get("risk_category"),
        )
        for q in json.loads((SAMPLE_DIR / "questions.json").read_text(encoding="utf-8"))
    ]
    return EvalSet([doc], cases)


def load_cuad_set(path: str, max_contracts: int = 20) -> EvalSet:
    """Turn CUAD into EvalCases using the natural questions in CATEGORY_QUESTIONS.

    A section is relevant if one of the lawyer-annotated spans falls inside it.
    A category with no annotated span becomes an UNANSWERABLE case: the right
    behaviour is "not found", which tests that the system doesn't make things up.
    """
    documents, cases = [], []
    for c in load_cuad(path)[:max_contracts]:
        doc = ingest_text(c.text, c.contract_id, c.title)
        documents.append(doc)
        for category, question in CATEGORY_QUESTIONS.items():
            spans = c.spans.get(category, [])
            relevant = {cl.section_id for cl in doc.clauses for s in spans if span_in_clause(s, cl.text)}
            if spans and not relevant:
                continue  # span lost by cleaning/splitting: can't score it fairly
            cases.append(EvalCase(doc_id=doc.doc_id, question=question, relevant=relevant,
                                  answerable=bool(spans), risk_category=RISK_MAP.get(category) if spans else None,
                                  gold_spans=spans))
    return EvalSet(documents, cases)


def load(source: str, cuad_path: str | None = None, max_contracts: int = 20) -> EvalSet:
    if source == "sample":
        return load_sample()
    if source == "cuad":
        if not cuad_path:
            raise SystemExit("--cuad PATH is required for the CUAD dataset (see eval/README.md)")
        return load_cuad_set(cuad_path, max_contracts)
    raise SystemExit(f"Unknown dataset {source!r}")
