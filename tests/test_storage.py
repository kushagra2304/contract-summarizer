"""Phase 2: the vector store and the SQLite repository."""
import pytest

from app.retrieval.vector_store import ClauseVectorStore, make_client
from app.schemas import Clause
from app.storage.repository import DocumentRecord, Repository
from tests.fakes import FakeDense, FakeSparse


def clause(doc_id: str, i: int, text: str, number: str = "", section: str = "") -> Clause:
    return Clause(doc_id=doc_id, clause_id=f"{doc_id}:{i}", index=i, clause_number=number,
                  heading="", page_start=1, page_end=1, text=text,
                  section_id=section or f"{doc_id}:s{i}")


@pytest.fixture
def store():
    s = ClauseVectorStore(make_client(None, ":memory:"), "test", FakeDense(), FakeSparse(), is_server=False)
    s.ensure_collection()
    s.upsert_clauses([
        clause("d1", 0, "The client pays fees monthly within 30 days of invoice.", "1"),
        clause("d1", 1, "Either party may terminate with ninety days written notice.", "2"),
        clause("d1", 2, "This agreement is governed by the laws of India.", "3"),
    ], user_id="alice")
    s.upsert_clauses([clause("d1", 0, "Bob's private clause about termination fees.", "1")], user_id="bob")
    return s


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid"])
def test_search_finds_relevant_clause(store, mode):
    hits = store.search("terminate notice", "alice", ["d1"], mode=mode, limit=3)
    assert hits[0].clause.clause_number == "2"


def test_users_are_isolated(store):
    hits = store.search("termination fees", "alice", ["d1"], mode="hybrid", limit=10)
    assert all("Bob" not in h.clause.text for h in hits)
    assert len(store.get_clauses("bob", "d1")) == 1


def test_get_clauses_in_document_order(store):
    assert [c.index for c in store.get_clauses("alice", "d1")] == [0, 1, 2]


def test_reupsert_does_not_duplicate(store):
    store.upsert_clauses([clause("d1", 0, "The client pays fees monthly.", "1")], user_id="alice")
    assert len(store.get_clauses("alice", "d1")) == 3


def test_delete_document(store):
    store.delete_document("alice", "d1")
    assert store.get_clauses("alice", "d1") == []
    assert len(store.get_clauses("bob", "d1")) == 1   # other users untouched


def test_get_sections_returns_all_parts(store):
    store.upsert_clauses([clause("d2", 0, "part one", "5", "d2:s0"), clause("d2", 1, "part two", "5", "d2:s0")], "alice")
    assert [c.text for c in store.get_sections("alice", ["d2:s0"])] == ["part one", "part two"]


def test_repository_roundtrip():
    repo = Repository(":memory:")
    repo.save_document(DocumentRecord(user_id="u", doc_id="d", filename="a.pdf", status="ready",
                                      warnings=["w1"], full_text="hello"))
    rec = repo.get_document("u", "d")
    assert rec.filename == "a.pdf" and rec.warnings == ["w1"] and rec.full_text == "hello"
    assert repo.get_document("other-user", "d") is None
    assert [r.doc_id for r in repo.list_documents("u")] == ["d"]

    repo.set_result("u", "d", "summary", {"text": "x"})
    assert repo.get_result("u", "d", "summary") == {"text": "x"}
    assert repo.get_result("u", "d", "summary", max_age_s=-1) is None   # expired

    repo.delete_document("u", "d")
    assert repo.get_document("u", "d") is None and repo.get_result("u", "d", "summary") is None
