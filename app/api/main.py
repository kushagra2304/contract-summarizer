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

from fastapi import Depends, FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import get_user_id, router
from app.auth import AuthService
from app.chains.qa_chain import build_qa_chain
from app.chains.rewrite_chain import build_rewrite_chain
from app.chains.risk_chain import build_risk_chain
from app.chains.simplify_chain import build_simplify_chain
from app.chains.summarize_chain import build_map_chain, build_reduce_chain
from app.config import get_settings
from app.tracing import configure_tracing
from app.documents import DocumentService
from app.llm import _BREAKERS
from app.observability import METRICS, RequestContextMiddleware
from app.reliability import TokenBucket
from app.retrieval.embeddings import get_dense_embedder, get_sparse_embedder
from app.retrieval.reranker import get_reranker
from app.retrieval.retriever import Retriever
from app.retrieval.vector_store import ClauseVectorStore, make_client
from app.storage.repository import Repository

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Runs once at start-up (before yield) and once at shutdown (after yield).

    WHY build everything here: models, database and chains are created once and
    shared by every request. A missing API token or a broken database fails
    here, at start-up, with a clear error, not on a user's first request.
    """
    settings = get_settings()
    configure_tracing(settings)

    logger.info("Loading embedding and reranking models (first run downloads them, ~250 MB)...")
    dense, sparse = get_dense_embedder(), get_sparse_embedder()

    client = make_client(settings.qdrant_url, settings.qdrant_path)
    vectors = ClauseVectorStore(
        client, settings.qdrant_collection, dense, sparse, is_server=bool(settings.qdrant_url)
    )
    vectors.ensure_collection()
    repo = Repository(settings.sqlite_path)
    interrupted = repo.fail_interrupted()   # Phase 8: jobs cut off by the last shutdown
    if interrupted:
        logger.warning("%d document(s) were still processing at shutdown; marked failed", interrupted)
    app.state.repo, app.state.qdrant = repo, client
    app.state.limiter = TokenBucket(settings.rate_limit_burst, settings.rate_limit_per_minute / 60)

    app.state.auth = AuthService(repo, settings.session_days)
    app.state.auth_limiter = TokenBucket(settings.rate_limit_burst, settings.rate_limit_per_minute / 60)

    app.state.documents = DocumentService(repo, vectors)
    # The reranker is only loaded when enabled (it is another ~90 MB model).
    reranker = get_reranker() if settings.rerank_enabled else None
    app.state.retriever = Retriever(vectors, reranker, settings)
    app.state.chains = {
        "simplify": build_simplify_chain(),
        "summary_map": build_map_chain(),
        "summary_reduce": build_reduce_chain(),
        "risk": build_risk_chain(),
        "qa": build_qa_chain(),
        "rewrite": build_rewrite_chain(),
    }
    logger.info("Model: %s / %s", settings.primary_provider, settings.primary_model)
    yield
    # Shutdown: release files. Local-mode Qdrant locks its folder; closing it lets
    # the next process (e.g. after --reload) open it again.
    client.close()
    repo.close()


app = FastAPI(title="Contract Simplifier API", version="0.9.0", lifespan=lifespan)

# Phase 8: request id + timing + metrics for every request. Added BEFORE CORS
# so that CORS (added later = outermost) also covers its responses.
app.add_middleware(RequestContextMiddleware)

# CORS: the browser only lets the page at localhost:3000 read our responses if
# we list that origin here. Listing exact origins (never "*") keeps other
# websites from calling this API from their visitors' browsers.
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
    # Let the browser's JavaScript read these response headers too.
    expose_headers=["X-Request-ID", "Retry-After"],
)

app.include_router(router)


@app.get("/health")
async def health() -> dict:
    """Liveness: the process is up. Docker's HEALTHCHECK calls this."""
    return {"status": "ok"}


@app.get("/health/ready")
async def ready(request: Request):
    """Readiness: can we serve requests? Checks the database and the vector store.

    WHY two health checks: "alive" and "ready" differ. A process that is up
    but can't reach Qdrant should be taken out of the load balancer, not
    restarted. (Kubernetes calls these liveness and readiness probes.)
    """
    checks = {}
    try:
        request.app.state.repo.list_documents("__health__")
        checks["database"] = "ok"
    except Exception as exc:
        checks["database"] = f"error: {type(exc).__name__}"
    try:
        request.app.state.qdrant.get_collections()
        checks["vector_store"] = "ok"
    except Exception as exc:
        checks["vector_store"] = f"error: {type(exc).__name__}"
    ok = all(v == "ok" for v in checks.values())
    return JSONResponse({"status": "ready" if ok else "not ready", "checks": checks}, status_code=200 if ok else 503)


@app.get("/metrics", dependencies=[Depends(get_user_id)])
async def metrics() -> dict:
    """Request counts, latency percentiles, LLM calls/tokens/cost, cache hits,
    rate-limit rejections and circuit-breaker states (Phase 8).

    Needs a sign-in; in production also keep it on an internal port.
    """
    s = get_settings()
    return {
        **METRICS.snapshot(s.cost_per_1k_input_tokens_usd, s.cost_per_1k_output_tokens_usd),
        "circuit_breakers": {name: b.state for name, b in _BREAKERS.items()},
    }
