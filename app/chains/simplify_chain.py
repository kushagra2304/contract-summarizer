"""Simplify one clause into plain English.

WHY this replaces the old chains/simplify_chains.py:
- LLMChain and chain.run() are deprecated. LCEL (prompt | llm | parser) builds a
  Runnable, which gives .invoke, .batch, .stream and async versions for free (Day 19).
- The model is no longer created inside this file: it comes from app/llm.py, so
  model, temperature, retries and fallback are configured in one place.
- The prompt text lives in app/prompts/simplify_v1.md.
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from app.llm import get_llm
from app.prompts import load_prompt


def build_simplify_chain() -> Runnable:
    """Input: {"clause": str}  ->  Output: str (plain-English version)."""
    prompt = ChatPromptTemplate.from_messages(
        [
            # System message = our instructions. Models are trained to trust it
            # more than user/document text: the first layer of injection defence.
            ("system", load_prompt("simplify_v1")),
            # Human message = the untrusted contract text, fenced in tags so the
            # model can tell data apart from instructions (Day 15).
            ("human", "<clause>\n{clause}\n</clause>"),
        ]
    )
    # StrOutputParser turns the AIMessage the model returns into a plain string.
    return prompt | get_llm() | StrOutputParser()
