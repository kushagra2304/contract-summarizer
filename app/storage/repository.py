"""SQLite storage for document records and computed results.

WHY a database (replacing Phase 0's in-memory dict):
- Documents and results survive server restarts; no more "please upload again".
- Every row is keyed by user_id, so users never see each other's documents.
- Results (simplify, risks, summary, answers) are stored once and reused.

WHY SQLite: it is built into Python (no install, no server), stores everything
in one file (data/app.db), and handles this workload easily. The class hides
SQL from the rest of the app, so moving to PostgreSQL later changes only this file.
"""
import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    user_id       TEXT NOT NULL,
    doc_id        TEXT NOT NULL,
    filename      TEXT NOT NULL,
    status        TEXT NOT NULL,          -- processing | ready | failed
    error         TEXT,
    page_count    INTEGER DEFAULT 0,
    clause_count  INTEGER DEFAULT 0,
    split_method  TEXT DEFAULT 'clauses',
    warnings      TEXT DEFAULT '[]',      -- JSON list of strings
    full_text     TEXT DEFAULT '',
    pii_map       TEXT DEFAULT '{}',      -- JSON: placeholder -> original (Phase 6)
    created_at    REAL NOT NULL,
    PRIMARY KEY (user_id, doc_id)
);
CREATE TABLE IF NOT EXISTS results (
    user_id     TEXT NOT NULL,
    doc_id      TEXT NOT NULL,
    key         TEXT NOT NULL,            -- "simplify", "risks", "summary", "qa:<hash>"
    value       TEXT NOT NULL,            -- JSON
    created_at  REAL NOT NULL,
    PRIMARY KEY (user_id, doc_id, key)
);
CREATE TABLE IF NOT EXISTS users (
    user_id       TEXT PRIMARY KEY,
    username      TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,          -- salted scrypt, see app/auth.py
    created_at    REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash  TEXT PRIMARY KEY,         -- SHA-256; the token itself is never stored
    user_id     TEXT NOT NULL,
    expires_at  REAL NOT NULL
);
"""


@dataclass
class DocumentRecord:
    user_id: str
    doc_id: str
    filename: str
    status: str
    error: str | None = None
    page_count: int = 0
    clause_count: int = 0
    split_method: str = "clauses"
    warnings: list[str] = field(default_factory=list)
    full_text: str = ""
    pii_map: dict[str, str] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)


class Repository:
    def __init__(self, db_path: str) -> None:
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False: FastAPI may call us from different threads.
        # The lock makes sure only one thread uses the connection at a time.
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row      # rows behave like dicts
        self._lock = threading.Lock()
        with self._lock:
            if db_path != ":memory:":
                # WAL mode: readers don't block the writer; safer on crashes.
                self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    # ------------------------------------------------------- users and sessions
    def create_user(self, user_id: str, username: str, password_hash: str) -> bool:
        """False if the username (ignoring case) is taken."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO users (user_id, username, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (user_id, username, password_hash, time.time()),
            )
            self._conn.commit()
            return cur.rowcount == 1

    def get_user(self, username: str) -> dict | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
        return dict(row) if row else None

    def create_session(self, token_hash: str, user_id: str, expires_at: float) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM sessions WHERE expires_at < ?", (time.time(),))
            self._conn.execute("INSERT INTO sessions VALUES (?, ?, ?)", (token_hash, user_id, expires_at))
            self._conn.commit()

    def session_user(self, token_hash: str, now: float) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT user_id FROM sessions WHERE token_hash = ? AND expires_at > ?", (token_hash, now)
            ).fetchone()
        return row["user_id"] if row else None

    def delete_session(self, token_hash: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM sessions WHERE token_hash = ?", (token_hash,))
            self._conn.commit()

    # -------------------------------------------------------------- documents
    def save_document(self, rec: DocumentRecord) -> None:
        """Insert or replace a document record (an "upsert")."""
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO documents
                   (user_id, doc_id, filename, status, error, page_count, clause_count,
                    split_method, warnings, full_text, pii_map, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                # "?" placeholders: values are passed separately, never pasted
                # into the SQL string. This is what prevents SQL injection.
                (rec.user_id, rec.doc_id, rec.filename, rec.status, rec.error,
                 rec.page_count, rec.clause_count, rec.split_method,
                 json.dumps(rec.warnings), rec.full_text, json.dumps(rec.pii_map), rec.created_at),
            )
            self._conn.commit()

    def set_status(self, user_id: str, doc_id: str, status: str, error: str | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE documents SET status = ?, error = ? WHERE user_id = ? AND doc_id = ?",
                (status, error, user_id, doc_id),
            )
            self._conn.commit()

    def fail_interrupted(self) -> int:
        """At start-up: documents still "processing" were cut off by a restart (Phase 8).

        Background work lives in the process; when it dies, the job is gone.
        Marking them failed lets the user simply upload again instead of
        waiting forever. (A job queue such as Celery/RQ/arq would resume them.)
        """
        with self._lock:
            cur = self._conn.execute(
                "UPDATE documents SET status = 'failed', error = ? WHERE status = 'processing'",
                ("Processing was interrupted by a server restart. Please upload the file again.",),
            )
            self._conn.commit()
            return cur.rowcount

    def get_document(self, user_id: str, doc_id: str) -> DocumentRecord | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE user_id = ? AND doc_id = ?", (user_id, doc_id)
            ).fetchone()
        return _record(row) if row else None

    def list_documents(self, user_id: str) -> list[DocumentRecord]:
        """Newest first. full_text is not loaded: lists should stay light."""
        with self._lock:
            rows = self._conn.execute(
                """SELECT user_id, doc_id, filename, status, error, page_count, clause_count,
                          split_method, warnings, '' AS full_text, '{}' AS pii_map, created_at
                   FROM documents WHERE user_id = ? ORDER BY created_at DESC""",
                (user_id,),
            ).fetchall()
        return [_record(r) for r in rows]

    def delete_document(self, user_id: str, doc_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM results WHERE user_id = ? AND doc_id = ?", (user_id, doc_id))
            self._conn.execute("DELETE FROM documents WHERE user_id = ? AND doc_id = ?", (user_id, doc_id))
            self._conn.commit()

    # ---------------------------------------------------------------- results
    def get_result(self, user_id: str, doc_id: str, key: str, max_age_s: float | None = None) -> Any | None:
        """A stored result, or None. max_age_s: treat older results as missing (a TTL)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT value, created_at FROM results WHERE user_id = ? AND doc_id = ? AND key = ?",
                (user_id, doc_id, key),
            ).fetchone()
        if row is None:
            return None
        if max_age_s is not None and time.time() - row["created_at"] > max_age_s:
            return None
        return json.loads(row["value"])

    def set_result(self, user_id: str, doc_id: str, key: str, value: Any) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO results (user_id, doc_id, key, value, created_at) VALUES (?, ?, ?, ?, ?)",
                (user_id, doc_id, key, json.dumps(value), time.time()),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _record(row: sqlite3.Row) -> DocumentRecord:
    d = dict(row)
    d["warnings"] = json.loads(d["warnings"] or "[]")
    d["pii_map"] = json.loads(d["pii_map"] or "{}")
    return DocumentRecord(**d)
