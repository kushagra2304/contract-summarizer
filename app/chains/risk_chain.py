"""Find risky or ambiguous wording in one piece of the contract.

Phase 0 keeps a text answer, but replaces the old check
    if "no risks" not in risk.lower()
with an exact sentinel token, NO_RISKS, that the prompt asks for.

WHY: the old check hid real findings such as "There are no major risks, however
the indemnity is unlimited...", and showed empty findings whenever the model
worded "No risks detected." slightly differently. A fixed token is far less
fragile. Phase 5 removes string checks entirely by returning a Pydantic object
with a has_risk boolean, category and severity.
"""
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from app.llm import get_llm
from app.prompts import load_prompt

NO_RISKS_TOKEN = "NO_RISKS"


def build_risk_chain() -> Runnable:
    """Input: {"clause": str}  ->  Output: str (findings, or exactly NO_RISKS)."""
    prompt = ChatPromptTemplate.from_messages(
        [
            ("system", load_prompt("risk_v1")),
            ("human", "<clause>\n{clause}\n</clause>"),
        ]
    )
    return prompt | get_llm() | StrOutputParser()


def has_risks(model_output: str) -> bool:
    """True unless the model answered with the NO_RISKS token.

    Strips whitespace and punctuation/quotes around the token because small
    models sometimes reply "NO_RISKS." or `NO_RISKS`.
    """
    cleaned = model_output.strip().strip("`'\".").upper()
    return cleaned != NO_RISKS_TOKEN
