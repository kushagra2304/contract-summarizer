"""From a question to the few clauses the model should read (Phases 3-4).

    question
      -> search Qdrant (dense, sparse or hybrid)      ~30 candidates, high recall
      -> rerank with a cross-encoder (optional)       best first, high precision
      -> drop weak hits (optional score threshold)
      -> keep the top N (default 5)
      -> expand split clauses to the whole clause     parent-child retrieval
      -> label them S1..Sn                            what the prompt cites

Every step is switchable in settings, so Phase 7 can measure what each one
adds (dense vs hybrid, with vs without rerank) on the same questions.
"""
from dataclasses import dataclass

from app.config import Settings
from app.retrieval.reranker import Reranker
from app.retrieval.vector_store import ClauseVectorStore, ScoredClause
from app.schemas import Clause


@dataclass
class Source:
    """One numbered piece of evidence shown to the model and the user."""

    source_id: str              # "S1", "S2"... short ids are easier for small models to copy
    clause: Clause              # for split clauses: all parts merged into one
    score: float
    rerank_score: float | None


class Retriever:
    def __init__(self, vectors: ClauseVectorStore, reranker: Reranker | None, settings: Settings) -> None:
        self.vectors = vectors
        self.reranker = reranker
        self.s = settings

    def retrieve(self, query: str, user_id: str, doc_ids: list[str]) -> list[Source]:
        """Blocking (embedding + reranking on CPU): call from a worker thread."""
        hits = self.vectors.search(
            query, user_id, doc_ids, mode=self.s.retrieval_mode, limit=self.s.retrieval_candidates
        )
        if self.reranker is not None and self.s.rerank_enabled and hits:
            hits = self._rerank(query, hits)
        hits = hits[: self.s.retrieval_top_n]
        if self.s.expand_split_clauses:
            hits = self._expand(hits, user_id)
        return [
            Source(source_id=f"S{i}", clause=h.clause, score=h.score, rerank_score=h.rerank_score)
            for i, h in enumerate(hits, start=1)
        ]

    def _rerank(self, query: str, hits: list[ScoredClause]) -> list[ScoredClause]:
        scores = self.reranker.score(query, [h.clause.text_for_model() for h in hits])
        for h, sc in zip(hits, scores):
            h.rerank_score = sc
        ranked = sorted(hits, key=lambda h: h.rerank_score, reverse=True)
        if self.s.rerank_min_score is not None:
            # A reranker score is a better "nothing relevant here" signal than
            # cosine similarity. Calibrate the threshold with Phase 7 evaluation.
            ranked = [h for h in ranked if h.rerank_score >= self.s.rerank_min_score]
        return ranked

    def _expand(self, hits: list[ScoredClause], user_id: str) -> list[ScoredClause]:
        """Parent-child retrieval (Day 24): search on small parts, answer from whole clauses.

        If part 2 of 3 of Clause 7 is retrieved, the model gets all of Clause 7.
        Several retrieved parts of the same clause become ONE source.
        """
        split_ids = [h.clause.section_id for h in hits if h.clause.parts > 1 and h.clause.section_id]
        parts_by_section: dict[str, list[Clause]] = {}
        for c in self.vectors.get_sections(user_id, sorted(set(split_ids))):
            parts_by_section.setdefault(c.section_id, []).append(c)

        out: list[ScoredClause] = []
        seen: set[str] = set()
        for h in hits:
            key = h.clause.section_id if h.clause.parts > 1 else h.clause.clause_id
            if key in seen:
                continue  # another part of a clause we already included
            seen.add(key)
            parts = parts_by_section.get(h.clause.section_id) if h.clause.parts > 1 else None
            if parts:
                first = parts[0]
                merged = first.model_copy(update={
                    "text": "\n".join(p.text for p in parts),
                    "page_start": min(p.page_start for p in parts),
                    "page_end": max(p.page_end for p in parts),
                    "part": 1,
                    "parts": 1,
                })
                out.append(ScoredClause(clause=merged, score=h.score, rerank_score=h.rerank_score))
            else:
                out.append(h)
        return out
