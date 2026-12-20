"""Checks on the user's question before any retrieval or LLM call (Phase 6).

Cheap checks first: they cost nothing and stop bad requests before they cost
money. (Length limits are already enforced by AskRequest in app/api/schemas.py.)
"""
import re

from app.guardrails.injection import find_injection


class GuardrailViolation(Exception):
    """A request we refuse on purpose. The message is safe to show the user."""


# Questions asking for a decision rather than an explanation. We still answer
# what the contract says, but add a notice: explaining is fine, advising is not.
ADVICE_PATTERNS = re.compile(
    r"\b(should i|shall i|do i need to|is it (safe|wise|legal|fair) to|would you|"
    r"will i (win|lose)|can i sue|is this (contract|agreement|clause) (legal|enforceable|fair|good|bad))\b",
    re.IGNORECASE,
)

ADVICE_NOTICE = (
    "This explains what the contract says. It is not legal advice; for a decision "
    "like this, please consult a lawyer."
)


def check_question(question: str) -> str | None:
    """Raise GuardrailViolation for injection attempts; return a notice or None."""
    if find_injection(question):
        raise GuardrailViolation(
            "This question looks like an attempt to change how the assistant works. "
            "Please ask about the contract itself."
        )
    if ADVICE_PATTERNS.search(question):
        return ADVICE_NOTICE
    return None
