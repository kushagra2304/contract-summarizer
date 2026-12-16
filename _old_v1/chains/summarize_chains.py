from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
import os
load_dotenv()
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

def summarize_chain():
    template = """You are an expert contract lawyer.
    Summarize the following contract in 5-7 bullet points focusing on:
    - Parties involved
    - Duration
    - Obligations
    - Payment/penalty terms
    - Termination conditions

    Contract Text:
    {text}

    Summary:"""
    prompt = PromptTemplate(
        input_variables=["text"],
        template=template
    )
    llm = HuggingFaceEndpoint(
        model="mistralai/Mistral-7B-Instruct-v0.3",  
        temperature=0.3,                                
        max_new_tokens=512,                                
        huggingfacehub_api_token=hf_token                
    )
    llm = ChatHuggingFace(llm=llm)
    chain=LLMChain(llm=llm,prompt=prompt)
    return chain