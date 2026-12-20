"""Phase 5: grouping clauses for the MAP step and merging facts without an LLM."""
from app.chains.summarize_chain import group_clauses, merge_facts
from app.schemas import Clause, ClauseFacts


def _c(i, text):
    return Clause(doc_id="d", clause_id=f"d:{i}", index=i, page_start=1, page_end=1, text=text)


def test_group_clauses_respects_size_and_order():
    clauses = [_c(i, f"clause {i} " + "x" * 400) for i in range(10)]
    groups = group_clauses(clauses, max_chars=1000)
    assert len(groups) > 1
    assert all(len(g) <= 1000 + 500 for g in groups)          # a group may exceed by one clause at most
    assert "clause 0" in groups[0] and "clause 9" in groups[-1]


def test_single_huge_clause_still_gets_a_group():
    assert len(group_clauses([_c(0, "y" * 5000)], max_chars=1000)) == 1


def test_merge_facts_dedupes_case_insensitively_and_keeps_order():
    a = ClauseFacts(parties=["Acme Ltd"], money=["INR 500 per month"])
    b = ClauseFacts(parties=["acme ltd", "Rahul"], money=[])
    merged = merge_facts([a, b])
    assert merged.parties == ["Acme Ltd", "Rahul"]
    assert merged.money == ["INR 500 per month"]
    assert merged.termination == []
