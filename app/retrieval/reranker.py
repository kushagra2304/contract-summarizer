"""Re-score retrieved clauses with a cross-encoder (Phase 4, Day 24).

WHY a second model after search:
- The embedding model is a BI-encoder: question and clause are turned into
  vectors separately, then compared. Fast (clause vectors are precomputed) but
  it never sees the two texts together.
- A CROSS-encoder reads the question and one clause TOGETHER and outputs one
  relevance score. Much more precise ("terminate for convenience" vs
  "terminate for cause"), but it must run once per (question, clause) pair, so
  it is only affordable on a few dozen candidates.
=> Two-stage retrieval: search finds ~30 candidates (high recall), the reranker
   picks the best 5 (high precision).

Default model: Xenova/ms-marco-MiniLM-L-6-v2 (~90 MB, fast on CPU). A stronger,
slower option is BAAI/bge-reranker-base (~1 GB). Scores are raw logits: higher
is more relevant; they are not probabilities.
"""
from functools import lru_cache
from typing import Protocol

from app.config import get_settings


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


class FastEmbedReranker:
    def __init__(self, model_name: str) -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self._model = TextCrossEncoder(model_name=model_name)

    def score(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        return [float(s) for s in self._model.rerank(query, texts, batch_size=32)]


@lru_cache
def get_reranker() -> Reranker:
    return FastEmbedReranker(get_settings().rerank_model)
