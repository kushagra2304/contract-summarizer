# Contract Simplifier

Upload a contract (PDF) to get a plain-English version, a summary, red flags,
and answers to questions. Being rebuilt phase by phase into a production-style
RAG system; see the upgrade blueprint.

## Architecture (after Phase 1)

```
Next.js (frontend/, port 3000)  --HTTP/JSON-->  FastAPI (app/api/, port 8000)
                                                   ├─ Ingestion (app/ingestion/): PDF -> pages -> clean -> clauses
                                                   └─ LangChain LCEL chains (app/chains/)
                                                        └─ LLM via app/llm.py (Hugging Face by default)
```

## Run it locally (Windows, two terminals)

**Terminal 1 — backend**

```
venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env          (first time only, then add your HF token)
uvicorn app.api.main:app --reload --port 8000
```

API docs: http://localhost:8000/docs

**Terminal 2 — frontend** (needs Node.js 20.9 or newer)

```
cd frontend
npm install
npm run dev
```

Open http://localhost:3000.

## Tests

```
pytest            (from the project root, venv active)
```

Tests use fake models, so they are free and need no API key or network.

Optional: scanned PDFs need OCR. Install Tesseract
(https://github.com/UB-Mannheim/tesseract/wiki for Windows) and add it to PATH;
without it, scanned pages are skipped with a warning.

## Project layout

| Path | Purpose |
| --- | --- |
| `app/config.py` | All settings, read from `.env` and validated |
| `app/llm.py` | Builds the model: provider choice, retries, timeouts, fallback |
| `app/prompts/` | Versioned prompt files |
| `app/chains/` | LCEL chains: simplify, summarize, risk, qa |
| `app/schemas.py` | Domain models: PageText, Clause, ParsedDocument |
| `app/ingestion/` | parser (PyMuPDF), cleaner, clause_splitter, pipeline |
| `app/documents.py` | In-memory document store (replaced by Qdrant in Phase 2) |
| `app/api/` | FastAPI app, routes and request/response models |
| `tests/` | pytest unit and API tests |
| `frontend/` | Next.js UI |
| `_old_v1/` | The original Streamlit version and its utils/, kept for comparison |
