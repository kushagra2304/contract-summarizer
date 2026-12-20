"""Map-reduce summary over the whole contract (Phase 5, Day 20/23 ideas).

Before: the whole contract went into one call, cut to 24,000 characters, so
long contracts were summarized from their first pages only.
Now:
  MAP     every group of clauses -> ClauseFacts (parties, money, dates...)  [parallel]
  MERGE   combine all facts in code: de-duplicate, cap list lengths          [no LLM]
  REDUCE  merged facts -> ContractSummary                                    [one call]
WHY: every clause is read whatever the length; the map calls are small and run
in parallel; extracting facts first stops the final step from inventing details;
and empty fact lists reveal what the contract does NOT mention.
"""
import json

from langchain_core.runnables import Runnable

from app.prompts import load_prompt
from app.schemas import Clause, ClauseFacts, ContractSummary
from app.structured import build_structured_chain, with_format_instructions

FACT_FIELDS = ["parties", "dates_and_duration", "money", "obligations", "termination", "other_notable"]
MAX_ITEMS_PER_FIELD = 15   # keeps the reduce prompt small for very long contracts


def build_map_chain() -> Runnable:
    """Input: {"clauses": str} -> ClauseFacts."""
    prompt = with_format_instructions(load_prompt("summary_map_v1"), "<clauses>\n{clauses}\n</clauses>")
    return build_structured_chain(prompt, ClauseFacts)


def build_reduce_chain() -> Runnable:
    """Input: {"facts": str} -> ContractSummary."""
    prompt = with_format_instructions(load_prompt("summary_reduce_v1"), "<facts>\n{facts}\n</facts>")
    return build_structured_chain(prompt, ContractSummary)


def group_clauses(clauses: list[Clause], max_chars: int) -> list[str]:
    """Pack consecutive clauses into groups of at most ~max_chars characters.

    WHY groups, not one call per clause: 60 tiny calls cost more (each repeats
    the prompt) and are slower than 10 medium ones. Order is kept, so related
    neighbouring clauses stay together.
    """
    groups: list[str] = []
    current: list[str] = []
    size = 0
    for c in clauses:
        text = c.text_for_model()
        if current and size + len(text) > max_chars:
            groups.append("\n\n".join(current))
            current, size = [], 0
        current.append(text)
        size += len(text)
    if current:
        groups.append("\n\n".join(current))
    return groups


def merge_facts(parts: list[ClauseFacts]) -> ClauseFacts:
    """Combine map results without an LLM: keep order, drop duplicates, cap length."""
    merged: dict[str, list[str]] = {f: [] for f in FACT_FIELDS}
    for p in parts:
        for f in FACT_FIELDS:
            for item in getattr(p, f):
                item = item.strip()
                if item and item.lower() not in {x.lower() for x in merged[f]}:
                    merged[f].append(item)
    return ClauseFacts(**{f: items[:MAX_ITEMS_PER_FIELD] for f, items in merged.items()})


def facts_to_text(facts: ClauseFacts) -> str:
    return json.dumps(facts.model_dump(), indent=1, ensure_ascii=False)
