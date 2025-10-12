import streamlit as st
from utils.pdfloader import extract_text
from utils.splitter import split
from chains.simplify_chains import simplify_chain
from chains.summarize_chains import summarize_chain
from chains.risk_chains import get_risk_chain
import os
from dotenv import load_dotenv
load_dotenv()

hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")
st.set_page_config(page_title="Contract Simplifier + Risk Detector", layout="wide")

st.title("📜 Contract Simplifier + Risk Detector")
st.caption("Upload a contract → Simplify, Summarize, and Detect Risks using LangChain")

uploaded_file = st.file_uploader("📄 Upload your contract (PDF)", type=["pdf"])

if uploaded_file:
    text = extract_text(uploaded_file)
    chunks = split(text)

    st.sidebar.header("Choose Mode")
    mode = st.sidebar.radio("Select Mode", ["Simplify", "Summarize", "Find Red Flags"])

    if mode == "Simplify":
        st.subheader("🧾 Simplified Clauses")
        chain = simplify_chain()
        for i, chunk in enumerate(chunks):
            simple = chain.run(chunk)
            st.markdown(f"**Clause {i+1}:**\n{simple}\n---")

    elif mode == "Summarize":
        st.subheader("📘 Contract Summary")
        chain = summarize_chain()
        summary = chain.run("\n".join(chunks))
        st.write(summary)

    elif mode == "Find Red Flags":
        st.subheader("⚠️ Potential Risks or Ambiguous Clauses")
        chain = get_risk_chain()
        for i, chunk in enumerate(chunks):
            risk = chain.run(chunk)
            if "no risks" not in risk.lower():
                st.markdown(f"**Clause {i+1}:** {risk}\n---")

    st.markdown("---")
    st.subheader("💬 Ask Questions about the Contract")
    question = st.text_input("Type your question here...")
    if question:
        qa_chain = summarize_chain()  # reuse or make a retrievalQA chain
        response = qa_chain.run(f"Answer this question based on the contract: {question}\n\n{text}")
        st.write(response)
