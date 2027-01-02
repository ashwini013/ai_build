import os
import streamlit as st

from rag_utility import process_document_to_chroma_db, answer_question

# set the working directory
working_dir = os.path.dirname(os.path.abspath(__file__))

st.title("PDF RAG App")

# Initialize and display chat history.
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# file uploader widget
uploaded_file = st.file_uploader("Upload a PDF file", type=["pdf"])
enable_vision = st.checkbox(
    "Enable image/visual analysis",
    value=False,
    help="Slower. Use only when the PDF contains important images or scanned pages.",
)

if uploaded_file is not None:
    is_new_document = st.session_state.get("processed_file") != uploaded_file.name
    if is_new_document:
        st.session_state.chat_history = []
        st.session_state.processed_file = uploaded_file.name
        
        # define save path
        save_path = os.path.join(working_dir, uploaded_file.name)
        # save the file
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

        with st.spinner("Extracting text and preparing the document..."):
            process_document_to_chroma_db(
                uploaded_file.name,
                enable_vision=enable_vision,
            )
        st.info("PDF processed and stored in Chroma vector database.")

for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

user_question = st.chat_input("Ask a question about the document")

if user_question:
    st.session_state.chat_history.append({
        "role": "user",
        "content": user_question,
    })

    with st.chat_message("user"):
        st.markdown(user_question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = answer_question(
                user_question,
                st.session_state.chat_history[:-1],
            )
        st.markdown(answer)

    st.session_state.chat_history.append({
        "role": "assistant",
        "content": answer,
    })