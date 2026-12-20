"""Phases 3-4: structured output with repair retry, reranking, parent-child expansion."""
import asyncio

import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel

import app.structured as structured
from app.config import get_settings
from app.retrieval.retriever import Retriever
from app.retrieval.vector_store import ClauseVectorStore, make_client
from app.schemas import Answer, Clause
from app.structured import build_structured_chain, with_format_instructions
from tests.fakes import FakeDense, FakeReranker, FakeSparse


# ---------------------------------------------------------------- structured
def test_prompted_json_is_repaired_after_one_bad_reply(monkeypatch):
    replies = ["Sure! Here is the answer: it lasts one year.",            # not JSON
               '```json\n{"found": true, "answer": "One year.", "citations": []}\n```']
    monkeypatch.setattr(structured, "get_llm", lambda: FakeListChatModel(responses=replies))
    prompt = with_format_instructions("You answer questions.", "Question: {question}")
    chain = build_structured_chain(prompt, Answer, repair_attempts=1)
    result = asyncio.run(chain.ainvoke({"question": "How long?"}))
    assert isinstance(result, Answer) and result.answer == "One year."


def test_prompted_json_gives_up_after_repair_attempts(monkeypatch):
    monkeypatch.setattr(structured, "get_llm", lambda: FakeListChatModel(responses=["nope", "still nope"]))
    chain = build_structured_chain(with_format_instructions("x", "{q}"), Answer, repair_attempts=1)
    with pytest.raises(Exception):
        asyncio.run(chain.ainvoke({"q": "?"}))


# ----------------------------------------------------------------- retriever
def _clause(i, text, number, section, part=1, parts=1):
    return Clause(doc_id="d", clause_id=f"d:{i}", index=i, clause_number=number, heading="",
                  page_start=i + 1, page_end=i + 1, text=text, section_id=section, part=part, parts=parts)


@pytest.fixture
def store():
    s = ClauseVectorStore(make_client(None, ":memory:"), "r", FakeDense(), FakeSparse(), is_server=False)
    s.ensure_collection()
    s.upsert_clauses([
        _clause(0, "Payment of fees is due monthly.", "1", "d:s0"),
        _clause(1, "Termination requires notice. The notice period is ninety days.", "2", "d:s1", 1, 2),
        _clause(2, "After termination the client must return all documents.", "2", "d:s1", 2, 2),
        _clause(3, "Governing law is India.", "3", "d:s2"),
    ], "u")
    return s


def test_rerank_and_top_n(store):
    settings = get_settings().model_copy(update={"retrieval_top_n": 2, "expand_split_clauses": False})
    sources = Retriever(store, FakeReranker(), settings).retrieve("governing law india", "u", ["d"])
    assert len(sources) == 2
    assert sources[0].clause.clause_number == "3"
    assert sources[0].rerank_score >= sources[1].rerank_score
    assert [s.source_id for s in sources] == ["S1", "S2"]


def test_parent_child_expansion_merges_parts(store):
    settings = get_settings().model_copy(update={"retrieval_top_n": 4, "expand_split_clauses": True})
    sources = Retriever(store, FakeReranker(), settings).retrieve("termination notice period", "u", ["d"])
    clause2 = [s for s in sources if s.clause.clause_number == "2"]
    assert len(clause2) == 1                                   # two parts -> one source
    assert "ninety days" in clause2[0].clause.text and "return all documents" in clause2[0].clause.text
    assert (clause2[0].clause.page_start, clause2[0].clause.page_end) == (2, 3)


def test_rerank_threshold_drops_weak_hits(store):
    settings = get_settings().model_copy(update={"rerank_min_score": 0.99, "expand_split_clauses": False})
    sources = Retriever(store, FakeReranker(), settings).retrieve("governing law india", "u", ["d"])
    assert [s.clause.clause_number for s in sources] == ["3"]
