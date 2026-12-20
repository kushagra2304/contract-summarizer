"""Answer a question from retrieved clauses, with verifiable citations (Phase 3).

Before Phase 3 this chain received the whole contract (cut to 24,000 characters)
and returned free text. Now:
- the input is only the ~5 most relevant clauses, numbered S1..S5 (retrieval
  happens in app/retrieval/retriever.py before this chain runs);
- the output is a validated Answer object: found / answer / citations, where
  each citation names a source id and quotes its exact words.
WHY: fewer, better tokens (cheaper, no lost-in-the-middle), answers for
contracts of any length, and quotes that code can check (Phase 6).
"""
from langchain_core.runnables import Runnable

from app.prompts import load_prompt
from app.retrieval.retriever import Source
from app.schemas import Answer
from app.structured import build_structured_chain, with_format_instructions

QA_PROMPT_VERSION = "qa_v2"   # part of the answer cache key: a new prompt = new answers


def format_sources(sources: list[Source]) -> str:
    """Render sources as labelled XML-style blocks the model can cite."""
    blocks = []
    for s in sources:
        c = s.clause
        pages = f"{c.page_start}" if c.page_start == c.page_end else f"{c.page_start}-{c.page_end}"
        blocks.append(
            f'<source id="{s.source_id}" clause="{c.clause_number or "-"}" '
            f'heading="{c.heading or "-"}" page="{pages}">\n{c.text}\n</source>'
        )
    return "\n\n".join(blocks)


def build_qa_chain() -> Runnable:
    """Input: {"sources": str (from format_sources), "question": str} -> Answer."""
    prompt = with_format_instructions(
        load_prompt(QA_PROMPT_VERSION),
        # Sources first, question last: models answer better when the question
        # follows the material (Day 15).
        "<sources>\n{sources}\n</sources>\n\nQuestion: {question}",
    )
    return build_structured_chain(prompt, Answer)
