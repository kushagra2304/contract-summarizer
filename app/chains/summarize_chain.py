"""Summarize the contract.

Known limitation (fixed in Phase 5): this still sends the contract text in one
call, so very long contracts are cut to MAX_CONTEXT_CHARS by the UI, which warns
the user. Phase 5 replaces this with map-reduce: extract facts from every clause
in parallel, then combine them, so every clause is read no matter the length.
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from app.llm import get_llm
from app.prompts import load_prompt


def build_summarize_chain() -> Runnable:
    """Input: {"contract": str}  ->  Output: str (bullet-point summary)."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", load_prompt("summarize_v1")),
            ("human", "<contract>\n{contract}\n</contract>"),
        ]
    )
    return prompt | get_llm() | StrOutputParser()
