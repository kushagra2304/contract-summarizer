from langchain.prompts import PromptTemplate
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint
from langchain.chains import LLMChain
from dotenv import load_dotenv
import os
load_dotenv()
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

def get_risk_chain():
    template = """You are an expert legal risk analyst.
    Identify any risky, ambiguous, or unfair clauses in the following text.
    Focus on:
    - Liability
    - Indemnity
    - Termination
    - Confidentiality
    - Arbitration
    - Payment obligations
    If no risks found, respond "No risks detected."

    Clause:
    {text}

    Risks:"""

    prompt = PromptTemplate(input_variables=["text"], template=template)

    llm = HuggingFaceEndpoint(
        model="mistralai/Mistral-7B-Instruct-v0.3",  # ✅ positional argument
        temperature=0.3,                                   # ✅ positional argument
        max_new_tokens=512,                                # ✅ positional argument
        huggingfacehub_api_token=hf_token                 # ✅ positional argument
    )
    llm = ChatHuggingFace(llm=llm)
    chain=LLMChain(llm=llm,prompt=prompt)
    return chain
