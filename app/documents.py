"""Keeping parsed documents in memory between requests.

WHY a store: HTTP is stateless. The browser uploads a PDF once, then makes
separate requests for Simplify, Summary, Red flags and questions. The server
must remember the parsed document and the results it already paid the LLM for.

Phase 1 moved parsing into app/ingestion/. This file now only stores results.
Phase 2 replaces it with Qdrant (clauses) and Phase 8 adds Redis (results), so
data survives restarts and works across several server processes.
"""
import asyncio
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from app.schemas import ParsedDocument


@dataclass
class Document:
    parsed: ParsedDocument
    # Results already computed for this document, e.g. "simplify", "summary",
    # "qa:<question>". Only fully successful results are stored here.
    results: dict[str, Any] = field(default_factory=dict)

    @property
    def doc_id(self) -> str:
        return self.parsed.doc_id


class DocumentStore:
    """A bounded in-memory store of uploaded documents.

    OrderedDict keeps insertion order, so when the store is full the oldest
    document is evicted first (a simple FIFO cache).
    """

    def __init__(self, max_documents: int) -> None:
        self._docs: OrderedDict[str, Document] = OrderedDict()
        self._max = max_documents
        self._locks: dict[str, asyncio.Lock] = {}

    def get(self, doc_id: str) -> Document | None:
        return self._docs.get(doc_id)

    def add(self, parsed: ParsedDocument) -> Document:
        doc = Document(parsed=parsed)
        self._docs[doc.doc_id] = doc
        while len(self._docs) > self._max:
            old_id, _ = self._docs.popitem(last=False)
            self._locks = {k: v for k, v in self._locks.items() if not k.startswith(old_id)}
        return doc

    def lock(self, key: str) -> asyncio.Lock:
        """One lock per (document, task).

        WHY: if the user double-clicks "Simplify", two requests would both see
        "no result yet" and both pay for the same LLM calls. With a lock the
        second request waits, then finds the first one's stored result.
        """
        if key not in self._locks:
            self._locks[key] = asyncio.Lock()
        return self._locks[key]
