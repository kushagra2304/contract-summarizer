"""Tiny stand-ins for the real models, so tests are fast, free and offline.

FakeDense: hashes each word into one of 64 buckets and normalizes the counts.
Texts sharing words get similar vectors, which is enough to test search logic.
FakeSparse: one dimension per word (by hash), value = word count, like BM25 input.
"""
import math
import re
import zlib

from app.retrieval.embeddings import SparseVec

WORD = re.compile(r"[a-z0-9]+")


def _words(text: str) -> list[str]:
    return WORD.findall(text.lower())


def _bucket(word: str, size: int) -> int:
    return zlib.crc32(word.encode()) % size  # stable across runs (unlike hash())


class FakeDense:
    dim = 64

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.dim
        for w in _words(text):
            v[_bucket(w, self.dim)] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / norm for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeSparse:
    def _vec(self, text: str) -> SparseVec:
        counts: dict[int, float] = {}
        for w in _words(text):
            i = _bucket(w, 100_000)
            counts[i] = counts.get(i, 0.0) + 1.0
        return SparseVec(indices=list(counts), values=list(counts.values()))

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeReranker:
    """Scores by word overlap with the query (Phase 4 tests)."""

    def score(self, query: str, texts: list[str]) -> list[float]:
        q = set(_words(query))
        return [len(q & set(_words(t))) / (len(q) or 1) for t in texts]
