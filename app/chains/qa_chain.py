"""Answer a question about the contract.

WHY this file exists: before Phase 0 the question box reused summarize_chain(),
so every question was wrapped inside "Summarize the following contract in 5-7
bullet points...". The model was told to summarize and answer at the same time,
and answers drifted into summaries. Q&A now has its own prompt and its own
input variables (contract + question).

Known limitation (fixed in Phase 3): the whole contract text (cut to
MAX_CONTEXT_CHARS) is still sent with every question. Phase 3 replaces this with
retrieval: only the 5 most relevant clauses are sent, with citations.
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from app.llm import get_llm
from app.prompts import load_prompt


def build_qa_chain() -> Runnable:
    """Input: {"contract": str, "question": str}  ->  Output: str (answer)."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", load_prompt("qa_v1")),
            # Long document first, question last: models answer better when the
            # question comes after the material it is about (Day 15).
            ("human", "<contract>\n{contract}\n</contract>\n\nQuestion: {question}"),
        ]
    )
    return prompt | get_llm() | StrOutputParser()
