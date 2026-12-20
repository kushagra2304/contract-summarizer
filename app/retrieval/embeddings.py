"""Turn text into vectors: dense (meaning) and sparse (exact words, BM25).

WHY two kinds of vectors (Day 21):
- Dense vectors (384 numbers from BAAI/bge-small-en-v1.5) capture MEANING:
  "end the agreement" lands near "terminate this contract".
- Sparse vectors (BM25 over the vocabulary) capture EXACT TERMS: "Section 12.3",
  "Force Majeure", "INR 50,000" - where dense vectors are weakest.
Phase 4 combines both (hybrid search).

WHY fastembed: it runs these models with ONNX Runtime on the CPU, without
PyTorch (a ~2 GB install). Models download once from Hugging Face on first use
and are cached on disk. Embeddings are computed locally, so contract text is
never sent to a third party just to build the index.

WHY Protocol classes: the rest of the code depends on the *shape* "something
with embed_documents / embed_query", not on fastembed. Tests plug in tiny fake
embedders that need no model download, and you could swap in an API embedding
model by writing one small class.
"""
from dataclasses import dataclass
from functools import lru_cache
from typing import Protocol

from app.config import get_settings


@dataclass
class SparseVec:
    """A sparse vector: only the non-zero positions (vocabulary ids) and their weights."""

    indices: list[int]
    values: list[float]


class DenseEmbedder(Protocol):
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...
    def embed_query(self, text: str) -> list[float]: ...


class SparseEmbedder(Protocol):
    def embed_documents(self, texts: list[str]) -> list[SparseVec]: ...
    def embed_query(self, text: str) -> SparseVec: ...


class FastEmbedDense:
    """Dense embeddings with fastembed (default model: BAAI/bge-small-en-v1.5, 384 dims)."""

    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        from fastembed import TextEmbedding  # imported here: tests never load it

        self._model = TextEmbedding(model_name=model_name)
        self._batch_size = batch_size
        self.dim = self._model.embedding_size

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        # passage_embed / query_embed: some models encode questions and passages
        # slightly differently (asymmetric search). Using the right one matters.
        return [v.tolist() for v in self._model.passage_embed(texts, batch_size=self._batch_size)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


class FastEmbedSparse:
    """BM25 sparse vectors with fastembed ("Qdrant/bm25").

    Document vectors hold term-frequency weights; query vectors mark which terms
    appear. Qdrant applies IDF (rare words count more) at search time.
    """

    def __init__(self, model_name: str, batch_size: int = 32) -> None:
        from fastembed import SparseTextEmbedding

        self._model = SparseTextEmbedding(model_name=model_name)
        self._batch_size = batch_size

    def embed_documents(self, texts: list[str]) -> list[SparseVec]:
        return [
            SparseVec(indices=e.indices.tolist(), values=e.values.tolist())
            for e in self._model.embed(texts, batch_size=self._batch_size)
        ]

    def embed_query(self, text: str) -> SparseVec:
        e = next(iter(self._model.query_embed(text)))
        return SparseVec(indices=e.indices.tolist(), values=e.values.tolist())


@lru_cache
def get_dense_embedder() -> DenseEmbedder:
    """Load the dense model once per process (loading takes a second or two)."""
    s = get_settings()
    return FastEmbedDense(s.embed_model, batch_size=s.embed_batch_size)


@lru_cache
def get_sparse_embedder() -> SparseEmbedder:
    s = get_settings()
    return FastEmbedSparse(s.sparse_model, batch_size=s.embed_batch_size)
