# RAG PDF Assistant

A Streamlit-based Retrieval-Augmented Generation (RAG) application that lets users upload PDF documents, build a local FAISS vector store, and ask questions against the uploaded content using Amazon Bedrock models.

The app compares responses from multiple foundation models, including Meta Llama 3, Mistral 7B Instruct, and Amazon Titan Text Lite.

## Features

- Upload one or more PDF files through a Streamlit sidebar
- Parse and chunk PDF documents using LangChain
- Generate embeddings with Amazon Titan Embeddings through Amazon Bedrock
- Store document embeddings locally using FAISS
- Ask natural language questions about uploaded PDFs
- Compare answers across:
  - Meta Llama 3
  - Mistral 7B Instruct
  - Amazon Titan Text Lite
- Uses a custom prompt template to ground answers in retrieved context
- Clean Streamlit interface with tabs for model-specific responses

## Tech Stack

- Python
- Streamlit
- LangChain
- Amazon Bedrock
- FAISS
- Boto3
- Amazon Titan Embeddings
- Meta Llama 3
- Mistral 7B Instruct

## Project Structure

```text
.
├── app.py
├── data/
│   └── uploaded PDF files
├── faiss_index/
│   └── local FAISS vector store
├── requirements.txt
├── .env
└── README.md
```

## How It Works

1. The user uploads PDF files through the Streamlit sidebar.
2. Uploaded PDFs are saved into the `data/` directory.
3. The app loads the PDFs using `PyPDFDirectoryLoader`.
4. Documents are split into chunks using `RecursiveCharacterTextSplitter`.
5. Amazon Titan Embeddings generate vector representations for each chunk.
6. FAISS stores the embeddings locally in `faiss_index/`.
7. When the user asks a question, the app retrieves the top relevant chunks.
8. The retrieved context is passed into the selected Bedrock LLM.
9. The answer is displayed in the corresponding model tab.

## Prerequisites

Before running the project, make sure you have:

- Python 3.9 or later
- An AWS account with Amazon Bedrock access enabled
- Access to the following Bedrock models:
  - `amazon.titan-embed-text-v1`
  - `meta.llama3-8b-instruct-v1:0`
  - `mistral.mistral-7b-instruct-v0:2`
  - `amazon.titan-text-lite-v1`
- AWS credentials configured locally
- A LangChain API key for tracing

## Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git
cd YOUR_REPOSITORY_NAME
```

Create and activate a virtual environment:

```bash
python -m venv venv
source venv/bin/activate
```

For Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Variables

Create a `.env` file in the project root:

```env
LANGCHAIN_API_KEY=your_langchain_api_key
```

Also make sure your AWS credentials are configured. You can configure them using:

```bash
aws configure
```

The app uses the AWS region:

```python
us-east-1
```

## Example `requirements.txt`

```text
streamlit
boto3
python-dotenv
numpy
langchain
langchain-community
faiss-cpu
pypdf
```

## Running the App

Start the Streamlit app:

```bash
streamlit run app.py
```

Then open the local Streamlit URL in your browser.

## Usage

1. Upload one or more PDF files from the sidebar.
2. Click **Update Vector Store** to generate embeddings and build the FAISS index.
3. Enter a question about your PDF content.
4. Choose one of the model tabs:
   - Llama 3
   - Mistral
   - Amazon Titan
5. Click the model-specific button to generate an answer.

## Example Questions

```text
Summarize the main idea of this document.
```

```text
What are the key findings in the uploaded PDF?
```

```text
Explain the methodology used in this paper.
```

```text
What conclusions does the document provide?
```

## Key Code Components

### PDF Ingestion

```python
loader = PyPDFDirectoryLoader("data")
documents = loader.load()
```

### Text Splitting

```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
docs = text_splitter.split_documents(documents)
```

### Vector Store Creation

```python
vectorstore_faiss = FAISS.from_documents(docs, bedrock_embeddings)
vectorstore_faiss.save_local("faiss_index")
```

### Retrieval QA Chain

```python
qa = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore_faiss.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3}
    ),
    return_source_documents=True,
    chain_type_kwargs={"prompt": PROMPT}
)
```

## Notes

- Upload PDFs before building the vector store.
- Rebuild the vector store whenever you add new PDFs.
- Do not commit `.env`, AWS credentials, uploaded PDFs, or local FAISS index files unless intentionally needed.
- The app currently loads FAISS using `allow_dangerous_deserialization=True`, so only load indexes that you created and trust.

## Recommended `.gitignore`

```text
.env
__pycache__/
*.pyc
data/
faiss_index/
.DS_Store
venv/
```

## Future Improvements

- Add source document citations in the UI
- Add support for deleting uploaded PDFs
- Add support for more Bedrock models
- Add chat history
- Add document-level filtering
- Add model response evaluation
- Add Docker support for deployment

## Author

Vaishnavi Satish
