# Contract Simplifier

Upload a contract (PDF) to get a plain-English version, a summary, red flags,
and answers to questions with verified citations. Rebuilt phase by phase
(Phases 0-8) into a production-style RAG system. What changed in each phase,
file by file and with the reasons: `docs/phase_notes/PHASE_N_CHANGES.txt`.

## Architecture

```
Next.js (frontend/, :3000)
   │  HTTP/JSON + Server-Sent Events (streamed /ask progress)
   ▼
FastAPI (app/api/, :8000)  ── middleware: request id, timing, /metrics
   ├─ Upload: validate → 202 → background: parse → clean → split → embed      app/ingestion, app/documents.py
   ├─ Storage: SQLite (records, cached results)  +  Qdrant (clauses + vectors)  app/storage, app/retrieval
   ├─ Retrieval: hybrid (dense bge-small + BM25, RRF) → reranker → parent expansion
   ├─ Guardrails: injection checks, PII masking, quote verification            app/guardrails
   ├─ Chains (LCEL): simplify, risks (structured), summary (map-reduce), Q&A, rewrite
   └─ LLM (app/llm.py): provider choice, retries, circuit breaker, fallback, token tracking
Evaluation (eval/): retrieval metrics, Q&A + faithfulness, risk P/R/F1, on a sample set or CUAD
```

## Run it locally (Windows, two terminals)

**Terminal 1: backend** (Python 3.10)

```
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env          (first time only, then add your Groq API key)
uvicorn app.api.main:app --reload --port 8000
```

The first start downloads the embedding, BM25 and reranker models (~250 MB,
once). Data is kept in `data/` (SQLite `app.db` and the local Qdrant folder);
delete that folder to start fresh. API docs: http://localhost:8000/docs

**Terminal 2: frontend** (Node.js 20.9 or newer)

```
cd frontend
npm install
npm run dev
```

Open http://localhost:3000 and create an account (stored in your local database).

Groq's free tier limits requests per day and tokens per minute. Simplify and
Red flags use one request per clause, so long contracts are slow and can use up
the daily limit.

## Run everything with Docker

```
docker compose up --build
```

Starts Qdrant (as a server), the API and the frontend; open
http://localhost:3000. Secrets come from your `.env`, never from the image.

## Tests and evaluation

```
pytest                                   (fake models: free, no network)
python -m eval.run_retrieval_eval        (dense vs BM25 vs hybrid vs rerank)
python -m eval.run_qa_eval [--judge]     (answers, refusals, citations)
python -m eval.run_risk_eval             (risk precision / recall per category)
```

See `eval/README.md` for datasets (a hand-labelled sample is included; CUAD
is downloaded separately).

## Useful endpoints

All except `/auth/*` and `/health*` need `Authorization: Bearer <token>`.

| Endpoint | What |
| --- | --- |
| `POST /auth/register` · `/auth/login` · `/auth/logout` | Accounts; the first two return a session token |
| `POST /documents` | Upload; 202 + `processing`, then poll `GET /documents/{id}` |
| `POST /documents/{id}/simplify` · `/risks` · `/summary` | The three analyses (cached) |
| `POST /documents/{id}/ask` · `/ask/stream` | Q&A, as one JSON reply or as Server-Sent Events |
| `GET /health` · `/health/ready` | Liveness · readiness (database + vector store) |
| `GET /metrics` | Requests, latency p50/p95, LLM calls/tokens/cost, cache hits, breakers |

Optional: scanned PDFs need OCR. Install Tesseract
(https://github.com/UB-Mannheim/tesseract/wiki for Windows) and add it to PATH;
without it, scanned pages are skipped with a warning.

## Project layout

| Path | Purpose |
| --- | --- |
| `app/config.py` | All settings, read from `.env` and validated |
| `app/llm.py` | Model factory: provider, retries, circuit breaker, fallback |
| `app/auth.py` | Accounts, password hashing, session tokens |
| `app/structured.py` | Validated structured output (native or prompted JSON + repair) |
| `app/prompts/` | Versioned prompt files |
| `app/chains/` | LCEL chains: simplify, risk, summary (map/reduce), qa, rewrite |
| `app/qa.py` | Retrieve → answer → verify; shared by the API and the evals |
| `app/schemas.py` | Domain models (Clause, Answer, RiskFinding, ContractSummary...) |
| `app/ingestion/` | parser (PyMuPDF), cleaner, clause_splitter, pipeline |
| `app/retrieval/` | embeddings, Qdrant vector store, reranker, retriever |
| `app/storage/` | SQLite repository |
| `app/guardrails/` | PII masking, injection checks, input and output guards |
| `app/documents.py` | Document service: ingestion steps, records, cached results |
| `app/reliability.py` | Circuit breaker, token-bucket rate limiter |
| `app/observability.py` | Request ids, metrics, token/cost tracking |
| `app/tracing.py` | LangSmith tracing switch |
| `app/api/` | FastAPI app, routes and request/response models |
| `eval/` | Evaluation scripts, sample dataset, CUAD loader |
| `tests/` | pytest tests |
| `frontend/` | Next.js UI |
| `docs/phase_notes/` | What changed in each phase, and why |
| `Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml` | Containers |
| `.github/workflows/ci.yml` | CI: backend tests, frontend checks, Docker smoke test |
| `_old_v1/` | The original Streamlit version, kept for comparison |
