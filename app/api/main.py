"""FastAPI application: the backend the Next.js frontend talks to.

Run from the project root (with the venv active):
    uvicorn app.api.main:app --reload --port 8000
Interactive API docs: http://localhost:8000/docs

WHY a separate backend instead of Streamlit:
- The UI (Next.js) and the AI logic (Python) can be developed, tested and
  deployed separately. Any other client (mobile app, CLI) can reuse the API.
- FastAPI is async: while one request waits seconds for the LLM, the server
  keeps handling other requests.
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.chains.qa_chain import build_qa_chain
from app.chains.risk_chain import build_risk_chain
from app.chains.simplify_chain import build_simplify_chain
from app.chains.summarize_chain import build_summarize_chain
from app.config import get_settings
from app.documents import DocumentStore

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at start-up (before yield) and once at shutdown (after yield).

    WHY build chains here: they are created once and shared by every request,
    instead of on every call like the old code. A missing API token also fails
    here, at start-up, with a clear error, not on a user's first request.
    """
    settings = get_settings()
    app.state.store = DocumentStore(max_documents=settings.max_documents_in_memory)
    app.state.chains = {
        "simplify": build_simplify_chain(),
        "summarize": build_summarize_chain(),
        "risk": build_risk_chain(),
        "qa": build_qa_chain(),
    }
    logging.getLogger(__name__).info("Model: %s / %s", settings.primary_provider, settings.primary_model)
    yield


app = FastAPI(title="Contract Simplifier API", version="0.2.0", lifespan=lifespan)

# CORS: the browser only lets the page at localhost:3000 read our responses if
# we list that origin here. Listing exact origins (never "*") keeps other
# websites from calling this API from their visitors' browsers.
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

app.include_router(router)


@app.get("/health")
async def health() -> dict:
    """Liveness check for monitoring tools and, later, Docker."""
    return {"status": "ok"}
