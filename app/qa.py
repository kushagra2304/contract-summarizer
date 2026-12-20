"""The question-answering core: retrieve -> answer -> verify (Phases 3, 4, 6).

Moved out of app/api/routes.py in Phase 7 so the API AND the evaluation
scripts (eval/run_qa_eval.py) run exactly the same code. Evaluating a copy of
the logic would measure something other than what users get.

The route keeps the HTTP-specific parts (question guard, rewriting, cache);
this module is plain async Python with no FastAPI in it.
"""
import logging
from dataclasses import dataclass, field

from fastapi.concurrency import run_in_threadpool

from app.chains.qa_chain import format_sources
from app.guardrails.output_guards import quote_is_supported
from app.guardrails.pii import mask, unmask
from app.retrieval.retriever import Retriever, Source
from app.schemas import Answer, Clause

logger = logging.getLogger(__name__)

NOT_FOUND = "I couldn't find anything in this contract about that."
NOT_VERIFIED = "I couldn't verify an answer in the contract text. Try rephrasing, or check the clauses below."


@dataclass
class VerifiedCitation:
    source_id: str
    clause: Clause
    quote: str          # unmasked, for display
    verified: bool      # quote found in the cited clause


@dataclass
class QAResult:
    found: bool
    answer: str
    citations: list[VerifiedCitation] = field(default_factory=list)
    sources: list[Source] = field(default_factory=list)
    model_said_found: bool = False   # before verification (useful in evaluation)


async def retrieve_sources(search_query: str, user_id: str, doc_ids: list[str],
                           retriever: Retriever) -> list[Source]:
    """Step 1. Blocking CPU work (embedding + reranking) -> worker thread."""
    return await run_in_threadpool(retriever.retrieve, search_query, user_id, doc_ids)


async def answer_from_sources(
    search_query: str,
    sources: list[Source],
    pii: dict[str, str],
    qa_chain,
    run_config: dict | None = None,
) -> QAResult:
    """Steps 2-3: ask the model for a cited answer, then verify the quotes.

    Raises whatever the model raises (the API turns it into a 502).
    """
    if not sources:
        return QAResult(found=False, answer=NOT_FOUND)  # no LLM call at all

    # The model only ever sees MASKED text (Phase 6).
    masked_sources = [
        Source(source_id=s.source_id, clause=s.clause.model_copy(update={"text": mask(s.clause.text, pii)}),
               score=s.score, rerank_score=s.rerank_score)
        for s in sources
    ]
    answer: Answer = await qa_chain.ainvoke(
        {"sources": format_sources(masked_sources), "question": mask(search_query, pii)},
        config=run_config,
    )

    # Output guardrails: drop citations of sources never shown; verify each
    # quote against the masked text of the source it cites.
    by_id = {s.source_id: s for s in masked_sources}
    originals = {s.source_id: s.clause for s in sources}
    citations = [
        VerifiedCitation(
            source_id=c.source_id,
            clause=originals[c.source_id],
            quote=unmask(c.quote, pii),
            verified=quote_is_supported(c.quote, by_id[c.source_id].clause.text),
        )
        for c in answer.citations if c.source_id in by_id
    ]

    found, text = answer.found, unmask(answer.answer, pii)
    if found and not any(c.verified for c in citations):
        # An unverifiable legal answer is worse than an honest "couldn't verify".
        logger.warning("Answer had no verifiable citation; replaced")
        found, text = False, NOT_VERIFIED
    return QAResult(found=found, answer=text, citations=citations, sources=sources,
                    model_said_found=answer.found)


async def run_qa(
    search_query: str,
    user_id: str,
    doc_ids: list[str],
    pii: dict[str, str],
    qa_chain,
    retriever: Retriever,
    run_config: dict | None = None,
) -> QAResult:
    """Retrieve clauses, ask the model for a cited answer, verify the quotes.

    Two steps (Phase 8) so the streaming endpoint can report progress between
    them; this function is the one-call version used by /ask and the evals.
    """
    sources = await retrieve_sources(search_query, user_id, doc_ids, retriever)
    return await answer_from_sources(search_query, sources, pii, qa_chain, run_config)
