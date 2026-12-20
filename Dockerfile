# Backend image (Phase 8). Build from the project root:
#   docker build -t contract-simplifier-api .
#
# python:3.10-slim matches the development Python, so the pinned versions in
# requirements.txt resolve exactly as they do locally.
FROM python:3.10-slim

# PYTHONDONTWRITEBYTECODE: no .pyc clutter; PYTHONUNBUFFERED: logs appear
# immediately in `docker logs`. FASTEMBED_CACHE_PATH: where the ONNX models
# live inside the image (see the download step below).
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 FASTEMBED_CACHE_PATH=/models

WORKDIR /srv

# Dependencies first, code later: Docker caches each step, so editing code
# does not re-run the slow pip install.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Download the embedding, BM25 and reranker models AT BUILD TIME. WHY: a
# container must start fast and work without internet; downloading ~250 MB
# on every start would make restarts slow and fragile.
RUN python -c "from fastembed import TextEmbedding, SparseTextEmbedding; \
from fastembed.rerank.cross_encoder import TextCrossEncoder; \
TextEmbedding('BAAI/bge-small-en-v1.5'); SparseTextEmbedding('Qdrant/bm25'); \
TextCrossEncoder('Xenova/ms-marco-MiniLM-L-6-v2')"

COPY app ./app

# Never run as root inside the container: if the app is compromised, the
# attacker gets an unprivileged user.
RUN useradd --create-home appuser && mkdir -p /srv/data && chown -R appuser /srv/data /models
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# One worker on purpose: rate limits, locks, metrics and background jobs live
# in this process's memory. More workers need Redis + a job queue first.
CMD ["uvicorn", "app.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
