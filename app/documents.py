"""The document service: one place that knows how documents are stored.

Phase 0-1 kept parsed documents in a Python dict, so a restart lost everything.
Since Phase 2:
- clauses (text + vectors + metadata) live in Qdrant   -> app/retrieval/vector_store.py
- document records and computed results live in SQLite  -> app/storage/repository.py

WHY a service class between the API and storage: routes stay short ("ingest
this", "give me the clauses") and never touch SQL or Qdrant directly. Swapping
SQLite for Postgres, or local Qdrant for a server, changes nothing in routes.
"""
import asyncio
import logging

from app.config import get_settings
from app.guardrails.pii import build_pii_map
from app.ingestion.parser import InvalidDocumentError, check_pdf
from app.ingestion.pipeline import document_id, ingest_pdf
from app.retrieval.vector_store import ClauseVectorStore
from app.schemas import Clause
from app.storage.repository import DocumentRecord, Repository

logger = logging.getLogger(__name__)


class DocumentService:
    def __init__(self, repo: Repository, vectors: ClauseVectorStore) -> None:
        self.repo = repo
        self.vectors = vectors
        self._locks: dict[str, asyncio.Lock] = {}

    # ------------------------------------------------------------- ingestion
    def start_ingest(self, user_id: str, file_bytes: bytes, filename: str) -> tuple[DocumentRecord, bool]:
        """Fast part of an upload (Phase 8). Returns (record, needs_processing).

        Validates the PDF (milliseconds) and saves a "processing" record; the
        slow part (parse, embed) then runs in the background via process().
        WHY: a 100-page contract takes a while to parse and embed on a CPU.
        Holding the HTTP request open that long hits proxy timeouts and gives
        the user no feedback; answering 202 + polling the status does not.
        Raises parser.InvalidDocumentError for unusable files.
        """
        doc_id = document_id(file_bytes)
        existing = self.repo.get_document(user_id, doc_id)
        if existing is not None and existing.status in ("ready", "processing"):
            return existing, False   # same file again: reuse it / it's already on its way

        page_count = check_pdf(file_bytes, get_settings().max_pages)
        record = DocumentRecord(user_id=user_id, doc_id=doc_id, filename=filename,
                                status="processing", page_count=page_count)
        self.repo.save_document(record)
        return record, True

    def process(self, user_id: str, file_bytes: bytes, filename: str) -> None:
        """Slow part, run as a background task. Never raises: failures become status=failed."""
        doc_id = document_id(file_bytes)
        try:
            self.ingest(user_id, file_bytes, filename)
        except InvalidDocumentError as exc:
            self.repo.set_status(user_id, doc_id, "failed", str(exc))
        except Exception as exc:  # an unexpected bug must not leave it "processing" forever
            logger.exception("Ingestion failed for %s", doc_id)
            self.repo.set_status(user_id, doc_id, "failed", f"Processing failed: {type(exc).__name__}")

    def ingest(self, user_id: str, file_bytes: bytes, filename: str) -> tuple[DocumentRecord, bool]:
        """Parse, embed and store a PDF. Returns (record, already_uploaded).

        Blocking (PDF parsing + embedding on the CPU): call it in a worker thread.
        Raises parser.InvalidDocumentError for unusable files.
        """
        doc_id = document_id(file_bytes)
        existing = self.repo.get_document(user_id, doc_id)
        if existing is not None and existing.status == "ready":
            return existing, True   # same file, same user: reuse everything

        parsed = ingest_pdf(file_bytes, filename)
        # Delete first, then insert: if the splitter changed since the last
        # upload, old clauses with higher indexes must not linger.
        self.vectors.delete_document(user_id, doc_id)
        self.vectors.upsert_clauses(parsed.clauses, user_id)

        record = DocumentRecord(
            user_id=user_id,
            doc_id=doc_id,
            filename=filename,
            status="ready",
            page_count=parsed.page_count,
            clause_count=len(parsed.clauses),
            split_method=parsed.split_method,
            warnings=parsed.warnings,
            full_text=parsed.full_text,
            # Phase 6: placeholders for personal data, built once per document so
            # the same value always gets the same placeholder in every LLM call.
            pii_map=build_pii_map(parsed.full_text) if get_settings().pii_masking_enabled else {},
        )
        self.repo.save_document(record)
        logger.info("Ingested %s for %s: %d clauses", doc_id, user_id, len(parsed.clauses))
        return record, False

    # ----------------------------------------------------------------- reads
    def get(self, user_id: str, doc_id: str) -> DocumentRecord | None:
        return self.repo.get_document(user_id, doc_id)

    def list_documents(self, user_id: str) -> list[DocumentRecord]:
        return self.repo.list_documents(user_id)

    def clauses(self, user_id: str, doc_id: str) -> list[Clause]:
        return self.vectors.get_clauses(user_id, doc_id)

    def delete(self, user_id: str, doc_id: str) -> None:
        self.vectors.delete_document(user_id, doc_id)
        self.repo.delete_document(user_id, doc_id)

    # --------------------------------------------------------------- results
    def get_result(self, user_id: str, doc_id: str, key: str, max_age_s: float | None = None):
        return self.repo.get_result(user_id, doc_id, key, max_age_s)

    def set_result(self, user_id: str, doc_id: str, key: str, value) -> None:
        self.repo.set_result(user_id, doc_id, key, value)

    def lock(self, key: str) -> asyncio.Lock:
        """One lock per (user, document, task): a double-click doesn't pay twice.

        Note: this lock lives in one process. With several API processes (Phase 8
        scaling) a shared lock (e.g. Redis) would be needed.
        """
        if key not in self._locks:
            self._locks[key] = asyncio.Lock()
        return self._locks[key]
