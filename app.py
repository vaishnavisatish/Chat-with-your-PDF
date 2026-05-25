import json
import os
import sys
import boto3
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

os.environ["LANGCHAIN_API_KEY"] = os.getenv("LANGCHAIN_API_KEY")
os.environ["LANGCHAIN_TRACING_V2"] = "true"

## We will be using Titan Embeddings Model To generate Embedding
# from langchain_community.embeddings import BedrockEmbeddings
# from langchain_community.llms import Bedrock

## Data Ingestion
import numpy as np
# from langchain_text_splitters import RecursiveCharacterTextSplitter
# from langchain_community.document_loaders import PyPDFDirectoryLoader

# # Vector Embedding And Vector Store
# from langchain_community.vectorstores import FAISS

# ## LLm Models
# from langchain_core.prompts import PromptTemplate
# from langchain.chains.retrieval_qa.base import RetrievalQA

from langchain_community.embeddings import BedrockEmbeddings
from langchain_community.llms import Bedrock
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_community.vectorstores import FAISS

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
## Bedrock Clients
bedrock = boto3.client(
    service_name="bedrock-runtime",
    region_name="us-east-1"
)
bedrock_embeddings = BedrockEmbeddings(model_id="amazon.titan-embed-text-v1", client=bedrock)


## Data Ingestion Implementation
def data_ingestion():
    loader = PyPDFDirectoryLoader("data")
    documents = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = text_splitter.split_documents(documents)
    return docs

# Vector Embedding and Vector Store Implementation
def get_vector_store(docs):
    vectorstore_faiss = FAISS.from_documents(docs, bedrock_embeddings)
    vectorstore_faiss.save_local("faiss_index")

def get_mistral_llm():
    llm = Bedrock(model_id="mistral.mistral-7b-instruct-v0:2", client=bedrock,
                  model_kwargs={'max_tokens': 500})
    return llm

def get_llama3_llm():
    llm = Bedrock(model_id="meta.llama3-8b-instruct-v1:0", client=bedrock,
                  model_kwargs={'max_gen_len': 500})
    return llm

def get_amazon_llm():
    llm = Bedrock(model_id="amazon.titan-text-lite-v1", client=bedrock,
                  model_kwargs={'maxTokenCount': 500})
    return llm

prompt_template = """
Human: Use the following pieces of context to provide a 
concise answer to the question at the end but use at least summarize with 
250 words with detailed explanations. If you don't know the answer, 
just say that you don't know, don't try to make up an answer.
<context>
{context}
</context>
Question: {question}
Assistant:
"""

PROMPT = PromptTemplate(
    template=prompt_template, input_variables=["context", "question"]
)

def get_response_llm(llm, vectorstore_faiss, query):
    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore_faiss.as_retriever(
            search_type="similarity", search_kwargs={"k": 3}
        ),
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT}
    )
    answer = qa({"query": query})
    return answer['result']

def main():
    st.set_page_config(
        page_title="RAG PDF Assistant",
        page_icon="📄",
        layout="wide"
    )

    st.markdown("""
        <style>
            .main {
                background-color: #f8fafc;
            }

            .hero {
                padding: 2rem;
                border-radius: 20px;
                background: linear-gradient(135deg, #111827, #1f2937);
                color: white;
                text-align: center;
                margin-bottom: 2rem;
            }

            .hero h1 {
                font-size: 2.4rem;
                margin-bottom: 0.5rem;
            }

            .hero p {
                font-size: 1rem;
                color: #d1d5db;
            }

            .card {
                background: white;
                padding: 1.5rem;
                border-radius: 18px;
                box-shadow: 0 8px 25px rgba(0,0,0,0.06);
                border: 1px solid #e5e7eb;
                margin-bottom: 1rem;
            }

            .model-title {
                font-size: 1.2rem;
                font-weight: 700;
                margin-bottom: 0.75rem;
                color: #111827;
            }

            .footer {
                text-align: center;
                margin-top: 2rem;
                color: #9ca3af;
                font-size: 0.85rem;
            }
        </style>
    """, unsafe_allow_html=True)

    st.markdown("""
        <div class="hero">
            <h1>📄 RAG PDF Assistant</h1>
            <p>Upload PDFs, build a vector store, and compare answers from Llama 3, Mistral, and Amazon Titan.</p>
        </div>
    """, unsafe_allow_html=True)

    with st.sidebar:
        st.title("⚙️ Control Panel")

        st.markdown("### 1. Upload PDFs")
        uploaded_files = st.file_uploader(
            "Choose PDF files",
            type=["pdf"],
            accept_multiple_files=True
        )

        if uploaded_files:
            os.makedirs("data", exist_ok=True)

            for uploaded_file in uploaded_files:
                with open(os.path.join("data", uploaded_file.name), "wb") as f:
                    f.write(uploaded_file.getbuffer())

            st.success("PDF files uploaded successfully.")

        st.markdown("---")

        st.markdown("### 2. Build Vector Store")
        if st.button("Update Vector Store", use_container_width=True):
            with st.spinner("Reading PDFs and creating embeddings..."):
                docs = data_ingestion()
                get_vector_store(docs)
                st.success("Vector store updated successfully.")

        st.markdown("---")
        st.info("Upload PDFs first, then update the vector store before asking questions.")

    st.markdown('<div class="card">', unsafe_allow_html=True)

    user_question = st.text_input(
        "Ask a question from your PDF files",
        placeholder="Example: Summarize the main idea of this document..."
    )

    st.markdown('</div>', unsafe_allow_html=True)

    if "llama3_response" not in st.session_state:
        st.session_state.llama3_response = ""

    if "mistral_response" not in st.session_state:
        st.session_state.mistral_response = ""

    if "amazon_response" not in st.session_state:
        st.session_state.amazon_response = ""

    if user_question:
        tab1, tab2, tab3 = st.tabs(["🦙 Llama 3", "🌪️ Mistral", "🟠 Amazon Titan"])

        with tab1:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="model-title">Llama 3 Response</div>', unsafe_allow_html=True)

            if st.button("Generate Llama 3 Answer", use_container_width=True):
                with st.spinner("Generating Llama 3 response..."):
                    faiss_index = FAISS.load_local(
                        "faiss_index",
                        bedrock_embeddings,
                        allow_dangerous_deserialization=True
                    )
                    llm = get_llama3_llm()
                    response = get_response_llm(llm, faiss_index, user_question)
                    st.session_state.llama3_response = response

            st.write(st.session_state.llama3_response)
            st.markdown('</div>', unsafe_allow_html=True)

        with tab2:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="model-title">Mistral Response</div>', unsafe_allow_html=True)

            if st.button("Generate Mistral Answer", use_container_width=True):
                with st.spinner("Generating Mistral response..."):
                    faiss_index = FAISS.load_local(
                        "faiss_index",
                        bedrock_embeddings,
                        allow_dangerous_deserialization=True
                    )
                    llm = get_mistral_llm()
                    response = get_response_llm(llm, faiss_index, user_question)
                    st.session_state.mistral_response = response

            st.write(st.session_state.mistral_response)
            st.markdown('</div>', unsafe_allow_html=True)

        with tab3:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown('<div class="model-title">Amazon Titan Response</div>', unsafe_allow_html=True)

            if st.button("Generate Titan Answer", use_container_width=True):
                with st.spinner("Generating Amazon Titan response..."):
                    faiss_index = FAISS.load_local(
                        "faiss_index",
                        bedrock_embeddings,
                        allow_dangerous_deserialization=True
                    )
                    llm = get_amazon_llm()
                    response = get_response_llm(llm, faiss_index, user_question)
                    st.session_state.amazon_response = response

            st.write(st.session_state.amazon_response)
            st.markdown('</div>', unsafe_allow_html=True)

    else:
        st.info("Enter a question to generate answers from your PDFs.")

    st.markdown('<div class="footer">Built with Streamlit, LangChain, FAISS, and Amazon Bedrock.</div>', unsafe_allow_html=True)
if __name__ == "__main__":
    main()
