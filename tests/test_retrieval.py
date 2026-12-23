"""Phases 3-4: structured output with repair retry, reranking, parent-child expansion."""
import asyncio

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.runnables import RunnableLambda
from langchain_core.language_models.fake_chat_models import FakeListChatModel

import app.structured as structured
from app.config import get_settings
from app.retrieval.retriever import Retriever
from app.retrieval.vector_store import ClauseVectorStore, make_client
from app.schemas import Answer, Clause
from app.structured import build_structured_chain, with_format_instructions
from tests.fakes import FakeDense, FakeReranker, FakeSparse


# ---------------------------------------------------------------- structured
def _use_settings(monkeypatch, **changes):
    s = get_settings().model_copy(update=changes)
    monkeypatch.setattr(structured, "get_settings", lambda: s)


def test_groq_uses_json_schema_mode_for_primary_and_fallback(monkeypatch):
    # gpt-oss on Groq fails in tool-calling mode, LangChain's usual default.
    calls = []

    class Model:
        def with_structured_output(self, schema, **kwargs):
            calls.append(kwargs)
            return RunnableLambda(lambda _: Answer(found=False, answer="-"))

    _use_settings(monkeypatch, primary_provider="groq", fallback_provider="groq", fallback_model="other")
    monkeypatch.setattr(structured, "_build_chat_model", lambda *a: Model())
    build_structured_chain(with_format_instructions("x", "{q}"), Answer)
    assert calls == [{"method": "json_schema"}] * 2


def test_fallback_can_be_switched_off():
    s = get_settings()
    assert s.model_copy(update={"fallback_provider": "groq", "fallback_model": "m"}).has_fallback
    assert not s.model_copy(update={"fallback_model": "none"}).has_fallback


def test_prompted_json_is_repaired_after_one_bad_reply(monkeypatch):
    _use_settings(monkeypatch, primary_provider="huggingface")
    replies = ["Sure! Here is the answer: it lasts one year.",            # not JSON
               '```json\n{"found": true, "answer": "One year.", "citations": []}\n```']
    monkeypatch.setattr(structured, "get_llm", lambda: FakeListChatModel(responses=replies))
    prompt = with_format_instructions("You answer questions.", "Question: {question}")
    chain = build_structured_chain(prompt, Answer, repair_attempts=1)
    result = asyncio.run(chain.ainvoke({"question": "How long?"}))
    assert isinstance(result, Answer) and result.answer == "One year."


def test_prompted_json_gives_up_after_repair_attempts(monkeypatch):
    _use_settings(monkeypatch, primary_provider="huggingface")
    monkeypatch.setattr(structured, "get_llm", lambda: FakeListChatModel(responses=["nope", "still nope"]))
    chain = build_structured_chain(with_format_instructions("x", "{q}"), Answer, repair_attempts=1)
    with pytest.raises(OutputParserException):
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
