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
| PDF loader | `UnstructuredLoader` | Extracts text from text-based, scanned and image-heavy PDFs |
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

`rag_utility.py` first uses PyMuPDF for fast embedded-text extraction:

```python
page_text = page.get_text("text").strip()
```

If the PDF yields less than 40 extracted characters, it falls back to
LangChain's `UnstructuredLoader` for OCR/text extraction. Tesseract and Poppler
provide OCR and PDF rendering support for scanned or image-only pages.

### Filter document metadata

Unstructured may attach nested PDF metadata, including coordinate dictionaries:

```python
texts = filter_complex_metadata(texts)
```

This keeps Chroma-compatible metadata values and prevents nested dictionaries from
causing `upsert` validation errors.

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

Create a project virtual environment first. This avoids Windows package
permissions and keeps dependencies isolated:

```powershell
cd "C:\Git Repo\ai_build\PDF RAG Streamlit"
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Install the spaCy language model used by Unstructured:

```powershell
.\.venv\Scripts\python.exe -m spacy download en_core_web_sm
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

Run directly through the project virtual environment. This avoids PowerShell
activation-script execution-policy restrictions:

```powershell
cd "C:\Git Repo\ai_build\PDF RAG Streamlit"
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Upload a PDF and then ask a question. The app supports text-based and OCR-extracted PDF content.

When a PDF is processed, the app uses local Hugging Face vision models:

* `HuggingFaceTB/SmolVLM-Instruct` for detailed image captions and scene descriptions.
* `IDEA-Research/grounding-dino-base` to verify nouns extracted from SmolVLM's description.

SmolVLM describes the scene. SpaCy extracts candidate object and animal nouns
from that description, and Grounding DINO verifies those nouns against the page
image before labels are indexed. Vision models are initialized only when a PDF
is uploaded with vision enabled. No vision model is guaranteed
to be perfectly accurate; uncertain labels should be checked against the source PDF.

The vision model downloads on first use and can be replaced by setting:

```env
VLM_MODEL_NAME=HuggingFaceTB/SmolVLM-Instruct
GROUNDING_DINO_MODEL_NAME=IDEA-Research/grounding-dino-base
ENABLE_VISION=true
VISION_DPI=100
MAX_VISION_PAGES=0
```

Set `ENABLE_VISION=false` for faster text/OCR-only uploads. `MAX_VISION_PAGES`
limits the number of pages analyzed visually; `0` analyzes every page.
The upload screen also provides an **Enable image/visual analysis** checkbox.
It is disabled by default so normal PDFs process without loading Idefics3 or
Grounding DINO.

Vision frameworks are imported and loaded only after a PDF upload enables vision
processing. Hugging Face embeddings are initialized lazily on the first indexing
or retrieval operation and reused by the process. This avoids loading the
embedding and large vision models while the Streamlit page is starting.

The uploaded filename is tracked in session state, so an unchanged PDF is not
processed again during Streamlit reruns.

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
* `databricks-langchain`
* `langchain-unstructured`
* `unstructured`
* `unstructured[pdf]`
* `unstructured-inference`
* `spacy`
* `pytesseract`
* `pdf2image`
* `pillow`
* `PyMuPDF`

## Known limitations

* Scanned and image-heavy PDFs require Tesseract and Poppler to be available on the system.
* OCR accuracy depends on PDF image quality and the selected Tesseract language data.
* Complex nested Unstructured metadata is filtered before Chroma upsert.
* Chat history is passed as text context; it is not a separate LangChain memory object.
* Only the latest six chat messages are included in follow-up context.
* Hugging Face may show an unauthenticated download warning when embeddings are downloaded; a `HF_TOKEN` can reduce download limits and authentication warnings.
* Uploading a different PDF clears chat history and replaces the content source.
* The project uses a local Chroma directory, so it is not shared across separate deployments.

