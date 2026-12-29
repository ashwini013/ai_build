# PDF RAG Streamlit

## Overview

This project is a local PDF question-answering application built with Streamlit, LangChain, Chroma, and Hugging Face embeddings. A user uploads a PDF, the application extracts text, splits it into chunks, stores the embeddings in a local Chroma vector database, and answers questions using a Databricks-hosted Llama model.

The application also maintains chat history in Streamlit session state, allowing follow-up questions to use earlier user and assistant messages as context.

**In one sentence:** upload a PDF -> extract and chunk text -> create local embeddings -> retrieve relevant chunks -> answer with the Databricks LLM.

### Key components

| Component | Name | Purpose |
| --- | --- | --- |
| Frontend | `app.py` | Streamlit page, PDF upload, chat interface and session history |
| RAG logic | `rag_utility.py` | PDF loading, chunking, embeddings, Chroma storage and answer generation |
| PDF loader | `PyPDFLoader` | Extracts text from normal text-based PDF files |
| Text splitter | `RecursiveCharacterTextSplitter` | Splits documents into retrievable chunks |
| Embeddings | `HuggingFaceEmbeddings` | Converts document chunks and questions into vectors |
| Vector store | Chroma | Stores vectors locally under `doc_vectorstore` |
| LLM | `databricks-meta-llama-3-3-70b-instruct` | Generates answers from retrieved context |
| Chat state | `st.session_state.chat_history` | Keeps user and assistant messages for follow-ups |

## Project structure

* `app.py` - Streamlit UI and upload/chat flow.
* `rag_utility.py` - PDF ingestion and RAG implementation.
* `requirements.txt` - Python dependencies.
* `.env` - Environment variables and credentials.
* `Apple.pdf` - Example uploaded PDF, if present.
* `doc_vectorstore/` - Persisted local Chroma data created after processing a PDF.

## Step-by-step process

### Step 1 - Upload a PDF

`app.py` uses `st.file_uploader` to accept PDF files. It saves the uploaded file to the project directory and compares the filename with `st.session_state.processed_file`.

The PDF is processed again only when the filename changes. When a new document is selected, the previous chat history is cleared.

### Step 2 - Load PDF text

`rag_utility.py` uses:

```python
loader = PyPDFLoader(f"{working_dir}/{file_name}")
documents = loader.load()
```

This approach is intended for PDFs that contain selectable text. It does not provide OCR or layout-aware extraction for scanned or image-only PDFs.

### Step 3 - Split text into chunks

The loaded document is split with:

```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=2000,
    chunk_overlap=200,
)
texts = text_splitter.split_documents(documents)
```

The overlap helps preserve context across adjacent chunks.

### Step 4 - Create embeddings and store them in Chroma

The Hugging Face embedding model is initialized in `rag_utility.py`:

```python
embeddings = HuggingFaceEmbeddings()
```

Chunks are stored with:

```python
Chroma.from_documents(
    documents=texts,
    embedding=embeddings,
    persist_directory=f"{working_dir}/doc_vectorstore",
)
```

The vector store is persisted locally in `doc_vectorstore`.

### Step 5 - Accept and display follow-up questions

The app initializes:

```python
st.session_state.chat_history = []
```

It displays both roles with `st.chat_message(message["role"])`. New questions are submitted through `st.chat_input`.

The app appends the latest user message to history, passes recent history to `answer_question`, and then appends the assistant response.

### Step 6 - Retrieve relevant document chunks

`answer_question` loads the persisted Chroma store and creates a retriever:

```python
vectordb = Chroma(
    persist_directory=f"{working_dir}/doc_vectorstore",
    embedding_function=embeddings,
)
retriever = vectordb.as_retriever()
```

The retriever finds document chunks relevant to the user's question.

### Step 7 - Include conversation history

The latest up to six conversation messages are converted into a text summary and combined with the latest question:

```text
Previous conversation:
User: ...
Assistant: ...

Answer the latest follow-up question using the document
and the previous conversation when useful:
<latest question>
```

This allows follow-up questions such as "What did it mean by that?" or "Explain the first point."

### Step 8 - Generate an answer

A LangChain `RetrievalQA` chain sends the retrieved context and user question to `ChatDatabricks`:

```python
llm = ChatDatabricks(
    model="databricks-meta-llama-3-3-70b-instruct",
    max_tokens=500,
)
```

The returned `result` field is displayed in the assistant chat message.

## Setup

### 1. Install dependencies

Create and activate a project virtual environment first. This avoids Windows
package permissions and keeps dependencies isolated:

```powershell
cd "C:\Git Repo\ai_build\PDF RAG Streamlit"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install the spaCy language model used by Unstructured:

```powershell
python -m spacy download en_core_web_sm
```

### 2. Install OCR system dependencies

OCR support requires Tesseract and Poppler. Install both with Winget:

```powershell
winget install -e --id UB-Mannheim.TesseractOCR
winget install -e --id oschwartz10612.Poppler
```

Close and reopen PowerShell or VS Code after installation so updated `PATH` values are loaded.

Verify both tools:

```powershell
tesseract --version
pdftoppm -h
```

If Tesseract was installed but `tesseract --version` is still not recognized, add its installation directory to the user `PATH`:

```powershell
$tesseractDir = "C:\Program Files\Tesseract-OCR"
$userPath = [Environment]::GetEnvironmentVariable("PATH", "User")
if (($userPath -split ";") -notcontains $tesseractDir) {
    [Environment]::SetEnvironmentVariable(
        "PATH",
        (($userPath.TrimEnd(";") + ";" + $tesseractDir).Trim(";")),
        "User"
    )
}
```

Then close and reopen PowerShell or VS Code.

Alternatively, set the exact executable path in the project's `.env` file:

```env
TESSERACT_CMD=C:\Program Files\Tesseract-OCR\tesseract.exe
```

If `pdftoppm` is not found, locate Poppler's `Library\bin` directory and add it to the user `PATH`. Winget packages are commonly under:

```text
$env:LOCALAPPDATA\Microsoft\WinGet\Packages\oschwartz10612.Poppler_Microsoft.Winget.Source_8wekyb3d8bbwe
```

### 3. Configure Databricks access

Set the Databricks credentials expected by `databricks-langchain` in the environment or `.env` file, such as workspace host and token settings.

Do not commit real credentials.

### 4. Run the app

```powershell
python -m streamlit run "PDF RAG Streamlit/app.py"
```

Upload a text-based PDF and then ask a question.

## Current dependencies

The project uses:

* `streamlit`
* `python-dotenv`
* `sentence-transformers`
* `langchain`
* `langchain-community`
* `langchain-huggingface`
* `langchain-text-splitters`
* `langchain-chroma`
* `langchain-groq`
* `databricks-langchain`
* `pypdf`

## Known limitations

* `PyPDFLoader` works best with PDFs containing real selectable text.
* It does not OCR scanned or image-only PDFs.
* Chat history is passed as text context; it is not a separate LangChain memory object.
* Only the latest six chat messages are included in follow-up context.
* Hugging Face may show an unauthenticated download warning when embeddings are downloaded; a `HF_TOKEN` can reduce download limits and authentication warnings.
* Uploading a different PDF clears chat history and replaces the content source.
* The project uses a local Chroma directory, so it is not shared across separate deployments.

