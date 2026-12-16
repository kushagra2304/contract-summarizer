"""All settings in one place.

WHY: before Phase 0 the model name, temperature and token limit were copy-pasted
into three chain files, and load_dotenv() ran in every file. Changing the model
meant editing three places. Now every setting lives here, is read once from the
environment / .env file, and is type-checked by Pydantic at start-up, so a typo
such as TEMPERATURE=hot fails immediately instead of in the middle of a request.
"""
from functools import lru_cache

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Read variables from the process environment first, then from .env.
    # Names are case-insensitive: HUGGINGFACEHUB_API_TOKEN -> huggingfacehub_api_token.
    # extra="ignore" lets .env hold variables that other tools use (e.g. LangSmith later).
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- Secrets -----------------------------------------------------------
    # SecretStr hides the value in logs and error messages (prints as '**********').
    huggingfacehub_api_token: SecretStr | None = None

    # --- Models ------------------------------------------------------------
    # "provider" decides which LangChain integration builds the model (see app/llm.py).
    primary_provider: str = "huggingface"
    primary_model: str = "mistralai/Mistral-7B-Instruct-v0.3"
    # Optional second model used when the primary fails (e.g. provider "groq",
    # model "llama-3.1-8b-instant"). Needs that provider's package + API key.
    fallback_provider: str | None = None
    fallback_model: str | None = None

    # 0.0 = greedy decoding: the most likely token every time. Contract analysis
    # should be repeatable, so randomness is a bug here, not a feature (Day 14).
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_new_tokens: int = Field(default=700, gt=0)

    # --- Reliability -------------------------------------------------------
    request_timeout_s: int = Field(default=60, gt=0)   # never wait forever on one call
    max_retries: int = Field(default=2, ge=0)          # retries AFTER the first attempt
    # How many LLM calls may run at the same time in .batch(). LLM calls are I/O-bound,
    # so parallelism helps, but too many trigger 429 rate-limit errors (Day 17).
    max_concurrency: int = Field(default=4, ge=1)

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
    # Summarize and Q&A still send raw text until Phases 3 and 5 replace them.
    # Mistral-7B's context is ~32k tokens; ~24k characters (~6k tokens) leaves room
    # for the prompt and the answer. We cut the text and warn instead of letting
    # the endpoint fail or silently truncate.
    max_context_chars: int = Field(default=24_000, gt=1_000)
    # Uploaded documents are kept in server memory until Phase 2 adds Qdrant.
    # A cap stops memory from growing forever: the oldest document is dropped.
    max_documents_in_memory: int = Field(default=50, gt=0)

    # --- API ---------------------------------------------------------------
    # Browsers block a page on localhost:3000 from reading responses from
    # localhost:8000 unless the API says that origin is allowed (CORS).
    # In .env write it as JSON: CORS_ORIGINS=["http://localhost:3000"]
    cors_origins: list[str] = ["http://localhost:3000"]


@lru_cache
def get_settings() -> Settings:
    """Build Settings once and reuse it.

    WHY lru_cache: reading and validating .env on every call is wasted work, and
    one shared object means every module sees the same configuration.
    """
    return Settings()
