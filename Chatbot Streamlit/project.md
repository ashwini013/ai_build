# Chatbot Streamlit

## Overview

This project is a simple conversational Streamlit application powered by a Databricks-hosted Llama model. It maintains a chat history in Streamlit session state and sends the complete conversation to the model so the assistant can answer follow-up questions.

Unlike the PDF RAG project, this chatbot has no document retrieval or vector database. Its answers come from the configured LLM and the conversation messages sent in the prompt.

**In one sentence:** enter a question -> add it to chat history -> send conversation plus a system prompt to Databricks -> display and store the response.

### Key components

| Component | Name | Purpose |
| --- | --- | --- |
| Frontend | `chatbot.py` | Streamlit chat interface and session state |
| LLM | `databricks-meta-llama-3-3-70b-instruct` | Generates conversational responses |
| Chat state | `st.session_state.chat_history` | Stores the complete user and assistant conversation |
| Environment loader | `python-dotenv` | Loads variables from `.env` |

## Project structure

* `chatbot.py` - Streamlit application and LLM interaction.
* `requirements.txt` - Python dependencies.
* `.env` - Environment variables and credentials.
* `flow.txt` - Short description of the request-response flow.

## Step-by-step process

### Step 1 - Configure the Streamlit page

`chatbot.py` sets the page title, icon and centered layout:

```python
st.set_page_config(
    page_title="Chatbot",
    page_icon="🤖",
    layout="centered",
)
```

It then displays the application title.

### Step 2 - Initialize chat history

The application initializes session state once:

```python
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
```

Existing messages are displayed before accepting a new input:

```python
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
```

### Step 3 - Initialize the model

The LLM is configured with `ChatDatabricks`:

```python
llm = ChatDatabricks(
    model="databricks-meta-llama-3-3-70b-instruct",
    max_tokens=500,
)
```

### Step 4 - Accept a user prompt

The chat input stores the submitted text as `user_prompt`:

```python
user_prompt = st.chat_input("Ask chatbot")
```

When a prompt is submitted, it is immediately displayed and added to session state.

### Step 5 - Send conversation to the LLM

The system message and complete chat history are sent to the model:

```python
response = llm.invoke(
    input=[
        {
            "role": "system",
            "content": "You are a helpful assistant.",
        },
        *st.session_state.chat_history,
    ]
)
```

The system message defines the assistant's general behavior. The chat history gives the model previous turns for follow-up context.

### Step 6 - Display and store the response

The model response is available at `response.content`.

The application:

1. Adds the assistant response to `st.session_state.chat_history`.
2. Opens an assistant chat message container.
3. Displays `assistant_response` with Markdown rendering.

The next rerun reads this state and redraws the complete conversation.

## Setup

### 1. Install dependencies

Run this from the repository root:

```powershell
python -m pip install -r "Chatbot Streamlit/requirements.txt"
```

### 2. Configure Databricks access

Set the credentials expected by `databricks-langchain` in the environment or `.env` file, such as workspace host and token settings.

The existing `.env` file contains a GROQ placeholder, but the active `ChatDatabricks` implementation does not use `GROQ_API_KEY`.

Do not commit real credentials.

### 3. Run the app

```powershell
python -m streamlit run "Chatbot Streamlit/chatbot.py"
```

## Current dependencies

The project uses:

* `streamlit`
* `python-dotenv`
* `langchain-community`
* `langchain-groq`
* `databricks-langchain`
* `databricks-agents`

`langchain-groq` and `databricks-agents` are present in the requirements, but the active chat implementation uses `databricks-langchain`.

## Known limitations

* Chat history is stored only in Streamlit session state and is lost after a session refresh or restart.
* The complete chat history is sent to the model on every turn.
* The application does not retrieve external documents or maintain a vector database.
* The chat prompt does not include a retrieval context or custom domain-specific instructions.
* Long conversations may increase token usage and model input size.
* Authenticated Databricks access must be configured for `ChatDatabricks` to work.
