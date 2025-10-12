from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
load_dotenv()
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")


def simplify_chain():
    template="""You are a legal assistant.
    Simplify the following legal text into plain English for a layperson, without losing meaning:
    ---
    {clause}
    ---
    Simplified version:"""
    prompt=PromptTemplate(
        input_variables=["clause"],
        template=template
    )
    llm = HuggingFaceEndpoint(
        model="mistralai/Mistral-7B-Instruct-v0.3",  # ✅ positional argument
        temperature=0.3,                                   # ✅ positional argument
        max_new_tokens=512,                                # ✅ positional argument
        huggingfacehub_api_token=hf_token                 # ✅ positional argument
    )
    llm = ChatHuggingFace(llm=llm)
    chain=LLMChain(llm=llm,prompt=prompt)
    return chain