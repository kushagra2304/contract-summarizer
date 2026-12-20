"""Structured risk analysis of one clause (Phase 5).

Phase 0 returned free text and checked for a "NO_RISKS" token. Now the model
fills a ClauseRiskReport: has_risk (a boolean, no string matching), and for
each finding a category from a closed list, a severity, the affected party,
an exact quote, an explanation and a question to ask.
WHY: findings can be filtered, counted and sorted in the UI, quotes can be
verified by code (Phase 6), and results can be scored against expert labels
(CUAD, Phase 7). Free text allows none of that.
"""
from langchain_core.runnables import Runnable

from app.prompts import load_prompt
from app.schemas import ClauseRiskReport
from app.structured import build_structured_chain, with_format_instructions

RISK_PROMPT_VERSION = "risk_v2"


def build_risk_chain() -> Runnable:
    """Input: {"clause": str} -> ClauseRiskReport."""
    prompt = with_format_instructions(load_prompt(RISK_PROMPT_VERSION), "<clause>\n{clause}\n</clause>")
    return build_structured_chain(prompt, ClauseRiskReport)
