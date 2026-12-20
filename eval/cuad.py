"""Load CUAD and turn it into evaluation sets (Phase 7).

CUAD (Contract Understanding Atticus Dataset): ~510 real commercial contracts
with lawyer annotations for 41 clause types. It is distributed in SQuAD format:
each contract ("paragraph") has 41 questions like
    Highlight the parts (if any) of this contract related to "Governing Law" ...
with the annotated text spans as answers (an empty list = not in this contract).

Get it: download data.zip from https://github.com/TheAtticusProject/cuad
(see eval/README.md), unzip, and point --cuad at test.json (or CUAD_v1.json).
Check the dataset licence (CC BY 4.0 at the time of writing) before reuse.
"""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

CATEGORY_RE = re.compile(r'related to "([^"]+)"')

# Natural questions a user would ask for a CUAD category. WHY rewrite CUAD's
# "Highlight the parts related to X" questions: users don't talk like that, and
# retrieval must be measured on realistic questions.
CATEGORY_QUESTIONS: dict[str, str] = {
    "Governing Law": "Which country's or state's law governs this contract?",
    "Expiration Date": "When does this agreement expire?",
    "Renewal Term": "Does the contract renew automatically, and for how long?",
    "Notice Period To Terminate Renewal": "How much notice is needed to stop the contract from renewing?",
    "Termination For Convenience": "Can a party terminate the agreement without cause?",
    "Non-Compete": "Is there a non-compete restriction?",
    "Exclusivity": "Is either party bound by exclusivity?",
    "Anti-Assignment": "Can a party assign or transfer this agreement to someone else?",
    "Cap On Liability": "Is liability capped or limited?",
    "Uncapped Liability": "Is any party's liability unlimited?",
    "Liquidated Damages": "Are there liquidated damages or penalties?",
    "Ip Ownership Assignment": "Who owns the intellectual property created under this agreement?",
    "Audit Rights": "Does either party have the right to audit the other?",
    "Insurance": "What insurance must a party maintain?",
    "Warranty Duration": "How long do the warranties last?",
    "Minimum Commitment": "Is there a minimum purchase or volume commitment?",
    "Change Of Control": "What happens if a party undergoes a change of control?",
    "Non-Disparagement": "Is there a non-disparagement obligation?",
}

# CUAD categories that are risks in their own right, mapped to our RiskCategory.
# (Many CUAD categories, like Governing Law, mark a clause TYPE, not a risk.)
RISK_MAP: dict[str, str] = {
    "Uncapped Liability": "uncapped_liability",
    "Cap On Liability": "liability_cap",
    "Non-Compete": "non_compete",
    "Termination For Convenience": "termination",
    "Renewal Term": "auto_renewal",
    "Liquidated Damages": "payment_penalty",
    "Ip Ownership Assignment": "ip_assignment",
}


@dataclass
class CuadContract:
    contract_id: str
    title: str
    text: str
    spans: dict[str, list[str]] = field(default_factory=dict)  # category -> annotated spans


def load_cuad(path: str | Path) -> list[CuadContract]:
    """Parse a CUAD SQuAD-format JSON file into one object per contract."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))["data"]
    contracts = []
    for i, doc in enumerate(data):
        for para in doc["paragraphs"]:           # CUAD has one paragraph = whole contract
            c = CuadContract(contract_id=f"cuad{i:03d}", title=doc.get("title", f"contract {i}"),
                             text=para["context"])
            for qa in para["qas"]:
                m = CATEGORY_RE.search(qa["question"])
                if m:
                    c.spans[m.group(1)] = [a["text"] for a in qa.get("answers", []) if a.get("text")]
            contracts.append(c)
    return contracts


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def span_in_clause(span: str, clause_text: str) -> bool:
    """Does an annotated span fall inside this clause?

    Spans can be longer than a clause (crossing a split), so either direction
    counts; long spans are compared by their first 120 characters.
    """
    s, c = _norm(span), _norm(clause_text)
    if not s or not c:
        return False
    return s[:120] in c or (len(c) >= 40 and c in s)
