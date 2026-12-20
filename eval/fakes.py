"""Fake LLM chains for smoke-testing the eval scripts (--fake). No API calls.

The fake Q&A model "answers" by quoting the first sentence of S1, so the
verification code path still runs. The numbers it produces mean nothing.
"""
import re

from langchain_core.runnables import RunnableLambda

from app.schemas import Answer, Citation, ClauseRiskReport, RiskFinding

_SOURCE = re.compile(r'<source id="(S\d+)"[^>]*>\n(.*?)\n</source>', re.S)


def _fake_qa(inputs: dict) -> Answer:
    m = _SOURCE.search(inputs["sources"])
    if not m:
        return Answer(found=False, answer="Not stated.")
    quote = re.split(r"(?<=\.)\s", m.group(2).strip())[0][:200]
    return Answer(found=True, answer=quote, citations=[Citation(source_id=m.group(1), quote=quote)])


_KEYWORDS = {"renew": "auto_renewal", "interest": "payment_penalty", "terminate": "termination",
             "owned by": "ip_assignment", "not exceed": "liability_cap", "unlimited": "uncapped_liability"}


def _fake_risk(inputs: dict) -> ClauseRiskReport:
    text = inputs["clause"].lower()
    findings = [RiskFinding(category=cat, severity="medium", affected_party="unclear", quote=inputs["clause"][:80],
                            explanation="keyword match", question_to_ask="Review?")
                for kw, cat in _KEYWORDS.items() if kw in text]
    return ClauseRiskReport(has_risk=bool(findings), findings=findings)


def fake_chains() -> dict:
    return {"qa": RunnableLambda(_fake_qa), "risk": RunnableLambda(_fake_risk)}
