"""End-to-end API tests with fake chains (no real LLM, no network, free).

WHY fakes: tests must be fast, free and deterministic. A RunnableLambda behaves
like a chain (it has invoke / ainvoke / abatch) but just returns fixed text.
"""
import os

import pytest
from fastapi.testclient import TestClient
from langchain_core.runnables import RunnableLambda

os.environ.setdefault("HUGGINGFACEHUB_API_TOKEN", "hf_test_dummy")  # the factory needs some value

from app.api.main import app  # noqa: E402  (import after setting the env var)

CONTRACT_PAGES = [[
    "SERVICE AGREEMENT",
    "This Agreement is between Acme Ltd and Rahul Sharma.",
    "1. Term. This Agreement lasts for one year from signing.",
    "2. Fees. The Client shall pay INR 50,000 per month.",
    "3. Termination. The Provider may terminate at any time without notice.",
]]


@pytest.fixture
def client():
    with TestClient(app) as c:
        # Replace the real chains (built at start-up) with fakes.
        app.state.chains = {
            "simplify": RunnableLambda(lambda x: "Plain: " + x["clause"][:20]),
            "risk": RunnableLambda(lambda x: "High risk: no notice" if "without notice" in x["clause"] else "NO_RISKS"),
            "summarize": RunnableLambda(lambda x: "- One-year service agreement"),
            "qa": RunnableLambda(lambda x: "One year (Clause 1)."),
        }
        yield c


@pytest.fixture
def pdf_bytes(pdf_factory):
    # Built once per test: every generated PDF embeds a new creation time and
    # ID, so two "identical" PDFs have different bytes and different hashes.
    return pdf_factory(CONTRACT_PAGES)


@pytest.fixture
def doc_id(client, pdf_bytes):
    r = client.post("/documents", files={"file": ("msa.pdf", pdf_bytes, "application/pdf")})
    assert r.status_code == 201, r.text
    return r.json()["doc_id"]


def test_upload_returns_clause_structure(client, pdf_factory):
    r = client.post("/documents", files={"file": ("msa.pdf", pdf_factory(CONTRACT_PAGES), "application/pdf")})
    body = r.json()
    assert body["split_method"] == "clauses"
    assert body["clause_count"] == 4  # preamble + 3 clauses
    assert body["page_count"] == 1


def test_reupload_is_recognised(client, doc_id, pdf_bytes):
    r = client.post("/documents", files={"file": ("again.pdf", pdf_bytes, "application/pdf")})
    assert r.json()["already_uploaded"] is True


def test_clauses_endpoint(client, doc_id):
    clauses = client.get(f"/documents/{doc_id}/clauses").json()["clauses"]
    assert [c["clause_number"] for c in clauses] == ["", "1", "2", "3"]
    assert clauses[3]["label"] == "Clause 3 — Termination"
    assert clauses[3]["page_start"] == 1


def test_risks_flag_only_risky_clauses(client, doc_id):
    body = client.post(f"/documents/{doc_id}/risks").json()
    assert body["flagged_count"] == 1
    flagged = [i for i in body["items"] if i["has_risks"]]
    assert flagged[0]["clause_number"] == "3"


def test_results_are_cached(client, doc_id):
    first = client.post(f"/documents/{doc_id}/simplify").json()
    second = client.post(f"/documents/{doc_id}/simplify").json()
    assert first["cached"] is False and second["cached"] is True
    # The model saw the clause number and heading (text_for_model).
    assert first["items"][1]["output"].startswith("Plain: 1 Term")


def test_ask_and_validation(client, doc_id):
    assert client.post(f"/documents/{doc_id}/ask", json={"question": "How long?"}).json()["answer"] == "One year (Clause 1)."
    assert client.post(f"/documents/{doc_id}/ask", json={"question": ""}).status_code == 422
    assert client.post(f"/documents/{doc_id}/ask", json={"question": "x" * 501}).status_code == 422


def test_bad_uploads(client):
    assert client.post("/documents", files={"file": ("x.pdf", b"not a pdf", "application/pdf")}).status_code == 422
    assert client.post("/documents/unknown/summary").status_code == 404
