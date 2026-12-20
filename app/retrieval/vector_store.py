"""Store clauses as vectors in Qdrant and search them.

WHY Qdrant (Day 22): one point can hold a dense vector, a sparse BM25 vector
and a payload (metadata) together, and one query can combine dense + sparse
search with filters. That is exactly what hybrid, per-user contract search needs.

Two ways to run it, chosen by QDRANT_URL in .env:
- not set (default): **local mode**. qdrant-client runs Qdrant inside this
  Python process and saves to data/qdrant/. No Docker needed; ideal for learning.
  Limit: only one process may open the folder at a time.
- set (e.g. http://localhost:6333): a real Qdrant server (Docker, Phase 8).
  Needed for several API processes, big collections, and payload indexes.
The code below is identical for both.
"""
import logging
import uuid
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient, models

from app.retrieval.embeddings import DenseEmbedder, SparseEmbedder, SparseVec
from app.schemas import Clause

logger = logging.getLogger(__name__)

DENSE = "dense"   # names of the two vectors stored in every point
SPARSE = "bm25"


@dataclass
class ScoredClause:
    clause: Clause
    score: float                 # retrieval score (cosine, BM25 or RRF, depending on mode)
    rerank_score: float | None = None


def make_client(qdrant_url: str | None, local_path: str) -> QdrantClient:
    if qdrant_url:
        return QdrantClient(url=qdrant_url)
    if local_path == ":memory:":
        return QdrantClient(location=":memory:")   # tests: nothing written to disk
    Path(local_path).mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=local_path)


def point_id(user_id: str, clause_id: str) -> str:
    """Deterministic point id.

    WHY: uuid5 always gives the same UUID for the same input. Re-ingesting a
    document overwrites its points instead of creating duplicates (upsert).
    user_id is part of the input, so two users uploading the same file get
    separate points.
    """
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{user_id}:{clause_id}"))


class ClauseVectorStore:
    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        dense: DenseEmbedder,
        sparse: SparseEmbedder,
        is_server: bool,
    ) -> None:
        self.client = client
        self.collection = collection
        self.dense = dense
        self.sparse = sparse
        self.is_server = is_server

    # ------------------------------------------------------------------ setup
    def ensure_collection(self) -> None:
        """Create the collection once. Safe to call at every start-up."""
        if self.client.collection_exists(self.collection):
            return
        self.client.create_collection(
            self.collection,
            vectors_config={
                # COSINE: bge models are trained for cosine similarity (Day 21).
                DENSE: models.VectorParams(size=self.dense.dim, distance=models.Distance.COSINE),
            },
            sparse_vectors_config={
                # IDF modifier: Qdrant computes inverse document frequency over the
                # collection, turning term counts into proper BM25 scores.
                SPARSE: models.SparseVectorParams(modifier=models.Modifier.IDF),
            },
        )
        if self.is_server:
            # Every query filters on these fields; an index keeps filtered search
            # fast. (Local mode ignores payload indexes, so we skip it there.)
            for field in ("user_id", "doc_id", "section_id"):
                self.client.create_payload_index(self.collection, field, models.PayloadSchemaType.KEYWORD)
        logger.info("Created Qdrant collection %r (dense dim %d)", self.collection, self.dense.dim)

    # ----------------------------------------------------------------- writes
    def upsert_clauses(self, clauses: list[Clause], user_id: str) -> None:
        """Embed and store clauses. Blocking (CPU): call from a worker thread."""
        if not clauses:
            return
        # Embed the clause WITH its number and heading (contextual chunk header).
        texts = [c.text_for_model() for c in clauses]
        dense_vecs = self.dense.embed_documents(texts)
        sparse_vecs = self.sparse.embed_documents(texts)
        points = [
            models.PointStruct(
                id=point_id(user_id, c.clause_id),
                vector={
                    DENSE: d,
                    SPARSE: models.SparseVector(indices=s.indices, values=s.values),
                },
                payload={**c.model_dump(), "user_id": user_id},
            )
            for c, d, s in zip(clauses, dense_vecs, sparse_vecs)
        ]
        # Batches of 256 keep each request small for a remote server.
        for i in range(0, len(points), 256):
            self.client.upsert(self.collection, points=points[i:i + 256], wait=True)

    def delete_document(self, user_id: str, doc_id: str) -> None:
        """Remove every clause of one document (before re-ingesting or on delete)."""
        self.client.delete(
            self.collection,
            points_selector=models.FilterSelector(filter=self._filter(user_id, [doc_id])),
            wait=True,
        )

    # ------------------------------------------------------------------ reads
    def get_clauses(self, user_id: str, doc_id: str) -> list[Clause]:
        """All clauses of a document, in document order (no vectors needed)."""
        clauses: list[Clause] = []
        offset = None
        while True:  # scroll = page through matching points
            points, offset = self.client.scroll(
                self.collection,
                scroll_filter=self._filter(user_id, [doc_id]),
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            clauses.extend(_to_clause(p.payload) for p in points)
            if offset is None:
                break
        return sorted(clauses, key=lambda c: c.index)

    def get_sections(self, user_id: str, section_ids: list[str]) -> list[Clause]:
        """All parts of the given split clauses (parent-child expansion, Phase 4)."""
        if not section_ids:
            return []
        flt = models.Filter(must=[
            models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id)),
            models.FieldCondition(key="section_id", match=models.MatchAny(any=section_ids)),
        ])
        points, _ = self.client.scroll(self.collection, scroll_filter=flt, limit=1000,
                                       with_payload=True, with_vectors=False)
        return sorted((_to_clause(p.payload) for p in points), key=lambda c: c.index)

    def search(
        self,
        query: str,
        user_id: str,
        doc_ids: list[str],
        mode: str = "hybrid",
        limit: int = 30,
    ) -> list[ScoredClause]:
        """Find the clauses most relevant to `query`.

        mode = "dense"  : meaning only (cosine similarity)
               "sparse" : exact words only (BM25)
               "hybrid" : both, fused with Reciprocal Rank Fusion (Day 24)
        The user/document filter is applied INSIDE each search, so another
        user's clause can never even become a candidate.
        """
        flt = self._filter(user_id, doc_ids)
        if mode == "dense":
            res = self.client.query_points(
                self.collection, query=self.dense.embed_query(query), using=DENSE,
                query_filter=flt, limit=limit, with_payload=True,
            )
        elif mode == "sparse":
            res = self.client.query_points(
                self.collection, query=_sparse(self.sparse.embed_query(query)), using=SPARSE,
                query_filter=flt, limit=limit, with_payload=True,
            )
        elif mode == "hybrid":
            # prefetch = run both searches; FusionQuery(RRF) = merge their rankings.
            # RRF uses ranks, not raw scores, because cosine (0-1) and BM25
            # (unbounded) scores are on different scales (Day 24).
            res = self.client.query_points(
                self.collection,
                prefetch=[
                    models.Prefetch(query=self.dense.embed_query(query), using=DENSE, filter=flt, limit=limit),
                    models.Prefetch(query=_sparse(self.sparse.embed_query(query)), using=SPARSE, filter=flt, limit=limit),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                limit=limit,
                with_payload=True,
            )
        else:
            raise ValueError(f"Unknown search mode: {mode!r}")
        return [ScoredClause(clause=_to_clause(p.payload), score=p.score) for p in res.points]

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _filter(user_id: str, doc_ids: list[str]) -> models.Filter:
        return models.Filter(must=[
            models.FieldCondition(key="user_id", match=models.MatchValue(value=user_id)),
            models.FieldCondition(key="doc_id", match=models.MatchAny(any=doc_ids)),
        ])


def _sparse(v: SparseVec) -> models.SparseVector:
    return models.SparseVector(indices=v.indices, values=v.values)


def _to_clause(payload: dict) -> Clause:
    # The payload holds every Clause field plus user_id; Clause ignores extras
    # only if told to, so we drop user_id explicitly.
    data = {k: v for k, v in payload.items() if k != "user_id"}
    return Clause(**data)
