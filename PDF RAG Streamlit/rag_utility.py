import os
import shutil

from databricks_langchain import ChatDatabricks
from dotenv import load_dotenv

from langchain_unstructured import UnstructuredLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_community.vectorstores.utils import filter_complex_metadata
try:
    from langchain_classic.chains import RetrievalQA
except ImportError:
    from langchain.chains import RetrievalQA

import pytesseract
import unstructured_pytesseract.pytesseract as unstructured_pytesseract

#load environment variables from .env file
load_dotenv()

working_dir = os.path.dirname(os.path.abspath(__file__))

# tesseract_cmd = os.getenv("TESSERACT_CMD")
# if not tesseract_cmd:
#     tesseract_cmd = shutil.which("tesseract")
# if not tesseract_cmd and os.name == "nt":
#     for program_files in (
#         os.getenv("ProgramFiles"),
#         os.getenv("ProgramFiles(x86)"),
#         os.getenv("LOCALAPPDATA"),
#     ):
#         if program_files:
#             candidate = os.path.join(program_files, "Tesseract-OCR", "tesseract.exe")
#             if os.path.isfile(candidate):
#                 tesseract_cmd = candidate
#                 break

# if tesseract_cmd:
#     pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
#     unstructured_pytesseract.tesseract_cmd = tesseract_cmd

#load the embeddings model
embeddings = HuggingFaceEmbeddings()

#load the databricks model

# llm= ChatGroq(
#     model="llama-3.3-70b-versatile",  # use it when using groq api key
#     temperature=0.0,

# )

llm = ChatDatabricks(
    model="databricks-meta-llama-3-3-70b-instruct",
    max_tokens=500,
) 

def process_document_to_chroma_db(file_name):
    # Use Unstructured for text, scanned pages and OCR-enabled PDF processing.
    loader = UnstructuredLoader(f"{working_dir}/{file_name}")
    documents = loader.load()
    # Split the text into chunks for embedding
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=2000, chunk_overlap=200)
    texts = text_splitter.split_documents(documents)
    texts = filter_complex_metadata(texts)
    # Store the document chunks in a Chroma vector database
    vecordb = Chroma.from_documents(
        documents=texts, 
        embedding=embeddings,
        persist_directory=f"{working_dir}/doc_vectorstore"
        )
    return 0

def answer_question(user_question, chat_history=None):
    # Load the persistent Chroma vector database
    vectordb = Chroma(
        persist_directory=f"{working_dir}/doc_vectorstore", 
        embedding_function=embeddings
        )
    # Create a retriever for document search
    retriever = vectordb.as_retriever()

    # Create a RetrievalQA chain to answer questions based on the retrieved documents
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        # return_source_documents=True
    )
    history_text = ""
    if chat_history:
        history_lines = [
            f"{message['role'].capitalize()}: {message['content']}"
            for message in chat_history[-6:]
        ]
        history_text = "\n".join(history_lines)

    query = user_question
    if history_text:
        query = (
            "Previous conversation:\n"
            f"{history_text}\n\n"
            "Answer the latest follow-up question using the document "
            "and the previous conversation when useful:\n"
            f"{user_question}"
        )

    response = qa_chain.invoke({"query": query})
    answer = response["result"]

    return answer