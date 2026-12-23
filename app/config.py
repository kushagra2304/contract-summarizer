"""All settings in one place.

WHY: before Phase 0 the model name, temperature and token limit were copy-pasted
into three chain files, and load_dotenv() ran in every file. Changing the model
meant editing three places. Now every setting lives here, is read once from the
environment / .env file, and is type-checked by Pydantic at start-up, so a typo
such as TEMPERATURE=hot fails immediately instead of in the middle of a request.
"""
from functools import lru_cache
from typing import Literal

from dotenv import load_dotenv
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

# Provider clients (Groq, OpenAI...) read their API keys from the process
# environment, not from our Settings object. Variables already set win.
load_dotenv(".env")


class Settings(BaseSettings):
    # Read variables from the process environment first, then from .env.
    # Names are case-insensitive: HUGGINGFACEHUB_API_TOKEN -> huggingfacehub_api_token.
    # extra="ignore" lets .env hold variables that other tools use (e.g. LangSmith later).
    # env_ignore_empty=True: a line like "RERANK_MIN_SCORE=" (empty) means "use
    # the default", instead of failing to parse "" as a number.
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore", env_ignore_empty=True
    )

    # --- Secrets -----------------------------------------------------------
    # SecretStr hides the value in logs and error messages (prints as '**********').
    huggingfacehub_api_token: SecretStr | None = None

    # --- Models ------------------------------------------------------------
    # "provider" decides which LangChain integration builds the model (see app/llm.py).
    # Groq needs GROQ_API_KEY. (The original default, Mistral-7B on Hugging Face,
    # is no longer hosted by any inference provider.)
    primary_provider: str = "groq"
    primary_model: str = "openai/gpt-oss-120b"
    # Second model used when the primary fails or is rate-limited. Groq limits
    # each model separately, so the smaller one adds real headroom.
    # Empty FALLBACK_MODEL in .env keeps this default; "none" switches it off.
    fallback_provider: str | None = "groq"
    fallback_model: str | None = "openai/gpt-oss-20b"

    # 0.0 = greedy decoding: the most likely token every time. Contract analysis
    # should be repeatable, so randomness is a bug here, not a feature (Day 14).
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    # Includes the hidden reasoning tokens of models such as gpt-oss.
    max_new_tokens: int = Field(default=1500, gt=0)

    # --- Reliability -------------------------------------------------------
    request_timeout_s: int = Field(default=60, gt=0)   # never wait forever on one call
    max_retries: int = Field(default=4, ge=0)          # retries AFTER the first attempt
    # How many LLM calls may run at the same time in .batch(). LLM calls are I/O-bound,
    # so parallelism helps, but too many trigger 429 rate-limit errors (Day 17).
    max_concurrency: int = Field(default=2, ge=1)

    # --- Limits (cost and abuse control) -----------------------------------
    max_upload_mb: int = Field(default=15, gt=0)
    # Checked before any text is extracted: a 2,000-page upload would cost
    # minutes of CPU and hundreds of LLM calls.
    max_pages: int = Field(default=150, gt=0)

    # --- Ingestion (Phase 1) ---------------------------------------------
    # Try OCR on pages without text (needs Tesseract installed on the machine).
    ocr_enabled: bool = True
    # Clauses longer than this are split into parts. ~2,000 characters is about
    # 500 tokens: it fits small embedding models (512-token limit) in Phase 2.
    clause_max_chars: int = Field(default=2000, ge=300)
    # Overlap between parts of a split clause, so a sentence cut at a boundary
    # still appears whole in one part.
    clause_overlap_chars: int = Field(default=200, ge=0)

    # --- Storage (Phase 2) -------------------------------------------------
    # SQLite file for document records and computed results.
    sqlite_path: str = "data/app.db"
    # Qdrant: leave QDRANT_URL empty to run Qdrant inside this process, saving
    # to qdrant_path (no Docker needed). Set it (http://localhost:6333) to use a
    # Qdrant server. ":memory:" for either path = nothing saved (used by tests).
    qdrant_url: str | None = None
    qdrant_path: str = "data/qdrant"
    qdrant_collection: str = "clauses"

    # --- Embeddings (Phase 2) ----------------------------------------------
    # Small, fast English model (384 dims, 512-token input), runs on CPU.
    embed_model: str = "BAAI/bge-small-en-v1.5"
    # BM25 sparse vectors for exact-term matching.
    sparse_model: str = "Qdrant/bm25"
    embed_batch_size: int = Field(default=32, gt=0)

    # --- Retrieval (Phases 3-4) --------------------------------------------
    # "dense" (meaning), "sparse" (BM25 exact words) or "hybrid" (both, RRF).
    retrieval_mode: Literal["dense", "sparse", "hybrid"] = "hybrid"
    # Stage 1 casts a wide net (recall); stage 2 keeps the best few (precision).
    retrieval_candidates: int = Field(default=30, gt=0)
    retrieval_top_n: int = Field(default=5, gt=0)
    rerank_enabled: bool = True
    rerank_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    # Drop candidates the reranker scores below this (None = keep top N anyway).
    # Calibrate it with the Phase 7 evaluation before switching it on.
    rerank_min_score: float | None = None
    # Parent-child: when one part of a split clause is found, send the whole clause.
    expand_split_clauses: bool = True
    # Rewrite follow-up questions into standalone search queries.
    query_rewrite_enabled: bool = True

    # --- Summaries (Phase 5) ------------------------------------------------
    # Clauses are packed into groups of about this many characters for the MAP
    # step: fewer, medium-sized calls instead of one tiny call per clause.
    summary_group_chars: int = Field(default=6000, ge=1000)

    # --- Guardrails (Phase 6) -----------------------------------------------
    # Replace emails, phones, PAN, Aadhaar, IFSC, GSTIN and account numbers with
    # placeholders before any text is sent to the LLM provider.
    pii_masking_enabled: bool = True

    # --- Reliability and limits (Phase 8) -----------------------------------
    circuit_failure_threshold: int = 5     # failed requests in a row -> breaker opens
    circuit_reset_s: float = 30.0          # pause before one trial request
    rate_limit_per_minute: int = 30        # LLM-backed requests per user per minute
    rate_limit_burst: int = 10             # how many may arrive at once
    # Price of your model per 1,000 tokens, for the cost estimate in /metrics.
    # 0 = free tier / unknown. Look up your provider's current price.
    cost_per_1k_input_tokens_usd: float = 0.0
    cost_per_1k_output_tokens_usd: float = 0.0

    # --- Tracing (Phase 7) --------------------------------------------------
    # LangSmith records every chain run (inputs, outputs, latency, tokens) so
    # you can debug "why did it answer that?". Free tier: smith.langchain.com
    langsmith_tracing: bool = False
    langsmith_api_key: SecretStr | None = None
    langsmith_project: str = "contract-simplifier"

    # --- API ---------------------------------------------------------------
    session_days: int = Field(default=30, gt=0)   # how long a sign-in lasts
    # Browsers block a page on localhost:3000 from reading responses from
    # localhost:8000 unless the API says that origin is allowed (CORS).
    # In .env write it as JSON: CORS_ORIGINS=["http://localhost:3000"]
    cors_origins: list[str] = ["http://localhost:3000"]

    @property
    def has_fallback(self) -> bool:
        return all(v and v.lower() != "none" for v in (self.fallback_provider, self.fallback_model))


@lru_cache
def get_settings() -> Settings:
    """Build Settings once and reuse it.

    WHY lru_cache: reading and validating .env on every call is wasted work, and
    one shared object means every module sees the same configuration.
    """
    return Settings()
