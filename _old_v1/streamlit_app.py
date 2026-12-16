"""Streamlit UI for Contract Simplifier (Phase 0).

Run from the project root:   streamlit run streamlit_app.py

WHY this file replaces app.py:
- The backend now lives in a package called `app/`. A file named app.py next to a
  folder named app/ makes `import app` ambiguous, so the UI got its own name.
- Streamlit re-runs this whole script from top to bottom on EVERY interaction
  (switching the radio button, typing a question). Before, each rerun re-parsed
  the PDF and called the LLM again for every chunk: slow, and you paid each time.
  Now parsing is cached by file content, chains are built once, and LLM results
  are stored per document in st.session_state.
- Chunks are processed in parallel with .batch() instead of a slow for loop.
- Errors are shown per chunk instead of crashing the page.
"""
import hashlib
import io

import streamlit as st

from app.chains.qa_chain import build_qa_chain
from app.chains.risk_chain import build_risk_chain, has_risks
from app.chains.simplify_chain import build_simplify_chain
from app.chains.summarize_chain import build_summarize_chain
from app.config import get_settings
from utils.pdfloader import extract_text  # replaced in Phase 1 (page-aware parsing)
from utils.splitter import split          # replaced in Phase 1 (clause-aware chunks)

settings = get_settings()

st.set_page_config(page_title="Contract Simplifier + Risk Detector", layout="wide")
st.title("📜 Contract Simplifier + Risk Detector")
st.caption("Upload a contract → simplify, summarize, find red flags, and ask questions.")
st.info("This tool explains what a contract says. It is not legal advice.", icon="ℹ️")


# ---------------------------------------------------------------------------
# Cached building blocks
# ---------------------------------------------------------------------------
@st.cache_resource
def get_chains() -> dict:
    """Build every chain once per server process.

    WHY cache_resource (not cache_data): chains hold model clients, which are
    objects to share, not data to copy. Building them on every rerun would
    recreate HTTP clients for no reason.
    """
    return {
        "simplify": build_simplify_chain(),
        "summarize": build_summarize_chain(),
        "risk": build_risk_chain(),
        "qa": build_qa_chain(),
    }


@st.cache_data(show_spinner="Reading the PDF...")
def parse_pdf(file_bytes: bytes) -> tuple[str, list[str]]:
    """Extract text and split it into chunks, cached by the file's bytes.

    WHY cache_data: Streamlit hashes the argument (the file content), so the same
    file is parsed only once, even across reruns and browser tabs.
    """
    text = extract_text(io.BytesIO(file_bytes))
    return text, split(text)


def run_batch(chain, inputs: list[dict]) -> list:
    """Run a chain on many inputs in parallel.

    WHY batch: each LLM call mostly waits on the network, so running
    MAX_CONCURRENCY calls at once cuts total time several-fold (Day 17).
    return_exceptions=True: one failed chunk returns its error instead of
    cancelling the whole batch.
    """
    return chain.batch(
        inputs,
        config={"max_concurrency": settings.max_concurrency},
        return_exceptions=True,
    )


def store_if_complete(key: str, results: list) -> None:
    """Keep results for this document only if every call succeeded.

    WHY: caching a failure would show the same error forever. If something
    failed, the next rerun (or the Retry button) tries again.
    """
    if not any(isinstance(r, Exception) for r in results):
        st.session_state[key] = results


def fit_to_context(text: str) -> tuple[str, bool]:
    """Cut text to MAX_CONTEXT_CHARS; return (text, was_cut).

    Temporary guard until Phases 3 and 5 stop sending whole contracts.
    """
    limit = settings.max_context_chars
    return (text[:limit], True) if len(text) > limit else (text, False)


# ---------------------------------------------------------------------------
# Upload and parse
# ---------------------------------------------------------------------------
uploaded_file = st.file_uploader("📄 Upload your contract (PDF)", type=["pdf"])
if not uploaded_file:
    st.stop()

file_bytes = uploaded_file.getvalue()

# Size check before doing any work: protects memory and your API bill.
if len(file_bytes) > settings.max_upload_mb * 1024 * 1024:
    st.error(f"File is larger than {settings.max_upload_mb} MB. Please upload a smaller PDF.")
    st.stop()

# The SHA-256 of the bytes identifies the document: same file -> same id.
# Results are stored under this id, so switching modes never recomputes them.
doc_id = hashlib.sha256(file_bytes).hexdigest()[:16]

try:
    text, chunks = parse_pdf(file_bytes)
except Exception as exc:  # corrupted or encrypted PDFs
    st.error(f"Could not read this PDF: {exc}")
    st.stop()

# PyPDF2 returns no text for scanned (image-only) PDFs. Before, the app silently
# analysed an empty string. Phase 1 adds OCR; for now we stop with a clear message.
if len(text.strip()) < 50:
    st.error("No readable text found. This looks like a scanned PDF; OCR support comes in Phase 1.")
    st.stop()

st.caption(f"Document id `{doc_id}` · {len(text):,} characters · {len(chunks)} chunks")

chains = get_chains()

st.sidebar.header("Choose mode")
mode = st.sidebar.radio("Select mode", ["Simplify", "Summarize", "Find Red Flags"])
if st.sidebar.button("Retry / recompute this mode"):
    st.session_state.pop(f"{doc_id}:{mode}", None)


# ---------------------------------------------------------------------------
# Modes
# ---------------------------------------------------------------------------
key = f"{doc_id}:{mode}"

if mode == "Simplify":
    st.subheader("🧾 Simplified text")
    if key not in st.session_state:
        with st.spinner(f"Simplifying {len(chunks)} chunks..."):
            results = run_batch(chains["simplify"], [{"clause": c} for c in chunks])
        store_if_complete(key, results)
    else:
        results = st.session_state[key]

    for i, (chunk, result) in enumerate(zip(chunks, results), start=1):
        # "Chunk", not "Clause": these are still 1,000-character pieces. Phase 1
        # makes them real clauses with numbers and page references.
        with st.expander(f"Chunk {i}", expanded=i <= 3):
            if isinstance(result, Exception):
                st.error(f"Failed: {result}")
                continue
            left, right = st.columns(2)
            left.markdown("**Original**")
            left.write(chunk)
            right.markdown("**Simplified**")
            right.write(result)

elif mode == "Summarize":
    st.subheader("📘 Contract summary")
    contract_text, was_cut = fit_to_context(text)
    if was_cut:
        st.warning(
            f"Only the first {settings.max_context_chars:,} characters were summarized. "
            "Full-length summaries arrive in Phase 5."
        )
    if key not in st.session_state:
        try:
            with st.spinner("Summarizing..."):
                st.session_state[key] = chains["summarize"].invoke({"contract": contract_text})
        except Exception as exc:
            st.error(f"Summary failed: {exc}")
    if key in st.session_state:
        st.markdown(st.session_state[key])

elif mode == "Find Red Flags":
    st.subheader("⚠️ Potential risks or ambiguous wording")
    if key not in st.session_state:
        with st.spinner(f"Checking {len(chunks)} chunks for risks..."):
            results = run_batch(chains["risk"], [{"clause": c} for c in chunks])
        store_if_complete(key, results)
    else:
        results = st.session_state[key]

    flagged = 0
    for i, (chunk, result) in enumerate(zip(chunks, results), start=1):
        if isinstance(result, Exception):
            st.error(f"Chunk {i} failed: {result}")
        elif has_risks(result):
            flagged += 1
            with st.expander(f"Chunk {i}", expanded=True):
                st.markdown(result)
                with st.popover("Show original text"):
                    st.write(chunk)
    if flagged == 0 and not any(isinstance(r, Exception) for r in results):
        st.success("No risks were flagged. This is a model's opinion, not a legal review.")


# ---------------------------------------------------------------------------
# Questions
# ---------------------------------------------------------------------------
st.markdown("---")
st.subheader("💬 Ask a question about the contract")

# A form submits only when the button is pressed, so typing doesn't rerun the app.
with st.form("qa_form", clear_on_submit=False):
    question = st.text_input("Your question", max_chars=500)
    asked = st.form_submit_button("Ask")

if asked and question.strip():
    qa_key = f"{doc_id}:qa:{question.strip().lower()}"
    if qa_key not in st.session_state:
        contract_text, was_cut = fit_to_context(text)
        if was_cut:
            st.warning("Only the first part of a long contract is searched until Phase 3 adds retrieval.")
        try:
            with st.spinner("Thinking..."):
                st.session_state[qa_key] = chains["qa"].invoke(
                    {"contract": contract_text, "question": question.strip()}
                )
        except Exception as exc:
            st.error(f"Could not answer: {exc}")
    if qa_key in st.session_state:
        st.write(st.session_state[qa_key])
