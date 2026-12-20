"""Turn a follow-up question into a standalone search query (Phase 3, Day 24).

WHY: retrieval embeds only the question. "What about if they pay late?" embeds
to almost nothing useful; "What are the penalties if the client pays late?"
finds the payment clause. Runs only when there is conversation history.
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from app.llm import get_llm
from app.prompts import load_prompt


def format_history(history: list[dict]) -> str:
    return "\n".join(f"User: {h['question']}\nAssistant: {h['answer']}" for h in history)


def build_rewrite_chain() -> Runnable:
    """Input: {"history": str, "question": str} -> str (standalone question)."""
    prompt = ChatPromptTemplate.from_messages([
        ("system", load_prompt("rewrite_v1")),
        ("human", "<conversation>\n{history}\n</conversation>\n\nNew question: {question}"),
    ])
    return prompt | get_llm() | StrOutputParser()
