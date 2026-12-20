"""Shared set-up for the evaluation scripts: an index of the eval contracts.

--fake uses the test fakes (hash embeddings, word-overlap reranker): no model
downloads, so it only checks that the scripts RUN. Real numbers need the real
models (the default).
"""
import argparse
import sys
from pathlib import Path

from app.config import get_settings
from app.retrieval.retriever import Retriever
from app.tracing import configure_tracing
from app.retrieval.vector_store import ClauseVectorStore, make_client

EVAL_USER = "eval-user"
RESULTS_DIR = Path(__file__).parent / "results"


def base_args(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--dataset", choices=["sample", "cuad"], default="sample")
    p.add_argument("--cuad", help="Path to CUAD test.json / CUAD_v1.json")
    p.add_argument("--max-contracts", type=int, default=20)
    p.add_argument("--fake", action="store_true", help="Fake models: smoke test only, numbers are meaningless")
    return p


def build_index(documents, fake: bool):
    """Embed every eval contract into a fresh in-memory Qdrant collection.

    In-memory WHY: evaluation must never touch the real user data in data/qdrant.
    """
    settings = get_settings()
    configure_tracing(settings)   # eval runs show up in LangSmith too (tag "eval")
    if fake:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from tests.fakes import FakeDense, FakeReranker, FakeSparse
        dense, sparse, reranker = FakeDense(), FakeSparse(), FakeReranker()
    else:
        from app.retrieval.embeddings import get_dense_embedder, get_sparse_embedder
        from app.retrieval.reranker import get_reranker
        dense, sparse, reranker = get_dense_embedder(), get_sparse_embedder(), get_reranker()

    store = ClauseVectorStore(make_client(None, ":memory:"), "eval", dense, sparse, is_server=False)
    store.ensure_collection()
    for doc in documents:
        store.upsert_clauses(doc.clauses, EVAL_USER)
    return store, reranker, settings


def retriever_for(store, reranker, settings, **overrides) -> Retriever:
    """A Retriever with some settings changed (mode, rerank...), the rest as configured."""
    return Retriever(store, reranker, settings.model_copy(update=overrides))
