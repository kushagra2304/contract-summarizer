from app.ingestion.clause_splitter import is_successor, roman_to_int, split_into_clauses
from tests.conftest import pages_from

CONTRACT = """SERVICE AGREEMENT
This Agreement is made between Acme Ltd ("Provider") and Rahul ("Client").
1. Definitions
1.1 "Services" means the software services described in Schedule A.
1.2 "Fees" means the amounts payable under clause 3.
2. Term. This Agreement starts on 1 April 2026 and lasts for one year.
3. Fees and Payment
3.1 Invoices. The Client shall pay each invoice within
30 days of receipt.
3.2 Expenses. The Client shall reimburse:
1. travel costs approved in writing;
2. software licences.
4. Termination. Either party may terminate with 30 days notice."""


def split(text, **kw):
    clauses, method = split_into_clauses("doc1", pages_from(text), **kw)
    return clauses, method


def test_finds_numbered_clauses_with_headings():
    clauses, method = split(CONTRACT)
    assert method == "clauses"
    numbers = [c.clause_number for c in clauses]
    assert numbers == ["", "1.1", "1.2", "2", "3.1", "3.2", "4"]
    assert clauses[0].heading == "Preamble" or clauses[0].heading == "Service Agreement"


def test_inline_title_is_separated_from_body():
    clauses, _ = split(CONTRACT)
    term = next(c for c in clauses if c.clause_number == "2")
    assert term.heading == "Term"
    assert term.text.startswith("This Agreement starts")


def test_sub_clause_heading_includes_parent_title():
    clauses, _ = split(CONTRACT)
    invoices = next(c for c in clauses if c.clause_number == "3.1")
    assert invoices.heading == "Fees and Payment › Invoices"


def test_wrapped_line_starting_with_number_is_not_a_clause():
    clauses, _ = split(CONTRACT)
    invoices = next(c for c in clauses if c.clause_number == "3.1")
    assert "30 days of receipt" in invoices.text


def test_numbered_list_inside_clause_stays_inside():
    clauses, _ = split(CONTRACT)
    expenses = next(c for c in clauses if c.clause_number == "3.2")
    assert "travel costs" in expenses.text and "software licences" in expenses.text


def test_text_without_structure_falls_back():
    text = "This is a letter with no numbered clauses. " * 100
    clauses, method = split(text, max_chars=800, overlap_chars=100)
    assert method == "fallback"
    assert len(clauses) > 1
    assert all(len(c.text) <= 800 for c in clauses)


def test_long_clause_is_split_into_parts_with_same_number():
    text = CONTRACT + "\n5. Indemnity. " + "The Provider shall indemnify the Client against all claims. " * 60
    clauses, _ = split(text, max_chars=1000, overlap_chars=100)
    parts = [c for c in clauses if c.clause_number == "5"]
    assert len(parts) > 1
    assert [c.part for c in parts] == list(range(1, len(parts) + 1))
    assert all(c.parts == len(parts) and c.heading == "Indemnity" for c in parts)


def test_page_ranges_follow_the_text():
    page1 = "1. Term. The agreement lasts one year.\n2. Fees. The client pays monthly and the payment terms continue"
    page2 = "onto the next page here.\n3. Notices. Notices must be in writing.\n4. Law. Indian law applies."
    clauses, _ = split_into_clauses("doc1", pages_from(page1, page2))
    by_number = {c.clause_number: c for c in clauses}
    assert (by_number["1"].page_start, by_number["1"].page_end) == (1, 1)
    assert (by_number["2"].page_start, by_number["2"].page_end) == (1, 2)
    assert (by_number["3"].page_start, by_number["3"].page_end) == (2, 2)


def test_clause_ids_are_stable_and_unique():
    a, _ = split(CONTRACT)
    b, _ = split(CONTRACT)
    assert [c.clause_id for c in a] == [c.clause_id for c in b]
    assert len({c.clause_id for c in a}) == len(a)


def test_is_successor_rules():
    assert is_successor(None, (1,))
    assert not is_successor(None, (7,))          # contracts don't start at clause 7
    assert is_successor((7,), (7, 1))            # first sub-clause
    assert is_successor((7, 2), (7, 3))          # next sibling
    assert is_successor((7, 2), (8,))            # next top-level clause
    assert is_successor((7, 2), (8, 1))          # next clause, numbered from its first sub-clause
    assert not is_successor((7, 2), (3,))        # going backwards = a list inside the clause
    assert not is_successor((7,), (12,))         # too big a jump
    assert not is_successor((7, 2), (7, 2, 1))   # deeper than we split


def test_roman_numerals():
    assert roman_to_int("IV") == 4
    assert roman_to_int("xii") == 12
    assert roman_to_int("abc") is None


def test_article_headings_with_roman_numerals():
    text = ("ARTICLE I DEFINITIONS\nTerms used here have defined meanings.\n"
            "ARTICLE II PAYMENT\nThe Client pays monthly.\n"
            "ARTICLE III TERM\nOne year from signing.")
    clauses, method = split(text)
    assert method == "clauses"
    assert [c.clause_number for c in clauses] == ["I", "II", "III"]
