# Definitions — Key Terms & Models Used in This Project (Interview Guide)

Every term below is written the way you'd answer it in an interview: **a crisp one-liner first, then the elaboration, then exactly how it appears in this project.** Terms are grouped from data storage to serving so the story reads end-to-end.

## 1. Core AI concepts

### LLM (Large Language Model)

**One-liner:** A neural network trained on massive text corpora to predict the next token, capable of understanding and generating natural language.

**Elaborate:** An LLM is built on the Transformer architecture (self-attention over tokens). It has no database of facts — it generates answers from patterns learned during training. That is both its power (fluent, general reasoning) and its weakness (hallucination: it can confidently make things up). Two families matter in practice: **foundation models** used as-is (like Llama), and **fine-tuned / custom** models adapted to a task. LLMs are consumed either by calling a hosted **inference endpoint** (API) or by self-hosting the weights on your own GPU infrastructure.

**In this project:** the reasoning engine is the foundation model `databricks-meta-llama-3-3-70b-instruct`, called through a **managed endpoint** — no GPUs of our own, no deployment work.

### Tokens / max_tokens

**One-liner:** A token is the atomic unit of text an LLM reads or writes (a word, part of a word, or punctuation); `max_tokens` caps how much the model may generate per response.

**Elaborate:** Models are priced and limited per token. Capping output tokens keeps answers concise and controls cost/latency.

**In this project:** `ChatDatabricks(endpoint=..., max_tokens=200)` keeps chatbot answers short and bounded.

### Prompt / prompt template / system prompt

**One-liner:** A prompt is the natural-language instruction sent to the model; a **prompt template** is that instruction with placeholders (variables) filled at runtime.

**Elaborate:** In RAG, the classic template shape is: *persona + rules + retrieved context + question*. The rules in the prompt are your main guardrail against out-of-scope answers and hallucination.

**In this project:** a `PromptTemplate` with `{context}` and `{question}` variables. The rules scope the bot to pancake topics supported by the documents, tell it to refuse unrelated questions, to admit when the context lacks an answer, and to answer in a requested language. Same chain, same model — a different template changes the bot's behavior entirely.

### Embeddings

**One-liner:** An embedding is a dense numeric vector (a long list of floats) that represents the *meaning* of a piece of text, produced by an embedding model.

**Elaborate:** The key property: **texts with similar meaning get vectors that are mathematically close** (measured by cosine similarity and similar metrics) — even if they share no keywords. "How do I make pancakes" and "batter recipe" are far apart as strings but close as embeddings. Embedding models are small (hundreds of millions of parameters) and cheap relative to LLMs, because they only encode — they don't generate.

**In this project:** embeddings are computed by the managed model `databricks-qwen3-embedding-0-6b` — inside the vector index itself, not in our code.

### Vector

**One-liner:** A vector is the array of numbers that *is* the embedding — e.g. a 0.6B embedding model might output a 1024+ dimension float array per text chunk.

**Elaborate:** Once text is a vector, "searching for meaning" becomes a geometry problem: find the stored vectors nearest to the query vector. This is why vector stores and LLMs pair so naturally: vectors retrieve, the LLM reasons and writes.

### Vector database

**One-liner:** A system purpose-built to store vectors and answer **nearest-neighbor** queries ("which stored vectors are closest to this query vector?") fast, over millions of rows.

**Elaborate:** Dedicated vector databases (Pinecone, Weaviate, Milvus, pgvector…) index vectors with algorithms like HNSW/IVF so similarity search stays sub-second at scale. On Databricks you don't need a separate product: **Databricks Vector Search is the vector database**, built into the platform and governed by Unity Catalog.

**In this project:** the vector database role is played by the Vector Search index `self_chatbot.rag.docs_idx` on endpoint `doc_vector_endpoint`. No external service, no data leaving the workspace.

### Vector index

**One-liner:** The searchable structure inside a vector database that organizes vectors (plus their source text and metadata) for fast similarity search.

**Elaborate:** Two flavors matter: a **direct-access index** (you push vectors yourself) and a **Delta Sync index** (the index is *automatically kept in sync with a Delta table* — you never touch vectors; every insert/update/delete on the table flows into the index). A second axis: pure **semantic** search (vectors only) vs **hybrid** search (semantic + keyword), which is more robust because it catches exact terms (names, codes) that embeddings can blur.

**In this project:** `self_chatbot.rag.docs_idx` is a **Delta Sync, HYBRID** index over the Delta table `self_chatbot.rag.docs_text`: primary key `id`, embedding column `text` embedded by `databricks-qwen3-embedding-0-6b`, triggered sync. Inserting chunk rows into the table is the *only* step needed to make them searchable — the index picks them up from the table's Change Data Feed.

### Vector Search endpoint

**One-liner:** The managed compute that hosts vector indexes and serves their similarity queries (a server, not a model).

**Elaborate:** Separate from the LLM endpoint. It can host many indexes and also fronts managed embedding models.

**In this project:** `doc_vector_endpoint` — a standard (serverless-style, autoscaling) Vector Search endpoint, hosting the single index.

### RAG (Retrieval-Augmented Generation)

**One-liner:** An architecture where, before the LLM answers, a retrieval step fetches relevant passages from your own data and puts them in the prompt — so the model answers from evidence instead of memory.

**Elaborate (the interview centerpiece):** A pure LLM knows only its training data — stale, generic, and unaware of your documents; asking it about your private PDFs invites hallucination. RAG fixes this in four steps: **(1) Ingest** documents, **(2) Chunk** them and embed each chunk into vectors, **(3) Retrieve** the top-k most similar chunks for the user's question, **(4) Generate** an answer with those chunks in the prompt. Benefits: answers grounded in current, private data; citations are possible (show which chunks were used); updating knowledge = updating documents (no retraining); far cheaper than fine-tuning. Trade-offs: retrieval quality caps answer quality, and prompts grow with chunk size.

**In this project:** the whole pipeline *is* RAG: PDFs in a Unity Catalog volume → `pdfplumber` extraction → chunking (1000 chars / 200 overlap) → Delta table → hybrid vector index → retriever → RetrievalQA chain → Llama 3.3 70B.

### Hallucination & grounding

**One-liner:** Hallucination is an LLM generating fluent but false content; grounding is constraining it to supplied context.

**In this project:** the prompt says "if you don't know / the context doesn't contain it, say so — don't make up an answer." That instruction plus retrieved context is the anti-hallucination mechanism.

## 2. Data platform terms

### Unity Catalog (catalog / schema / volume / table / registered model)

**One-liner:** Unity Catalog is Databricks' centralized governance layer — one place for permissions, lineage, and metadata for every table, volume, model and index.

**Elaborate:** Objects nest: **catalog** → **schema** → tables/volumes/registered models. A **volume** is Unity Catalog-governed storage for *files* (PDFs, CSVs) in cloud storage — the governed replacement for ad-hoc DBFS paths.

**In this project:** everything lives in `self_chatbot` (catalog) → `rag` (schema): the `pdf_vol` volume (pancake-related PDFs), `docs_text` + `docs_track` tables, `docs_idx` index, and the registered model `pancake_chatbot_model` (a legacy infrastructure name for the pancake chatbot).

### Delta Lake / Delta table

**One-liner:** Delta Lake is Databricks' storage format layer over Parquet adding ACID transactions, schema enforcement, and time travel; tables stored this way are Delta tables.

**In this project:** `docs_text` and `docs_track` are Delta tables; CDF (next) rides on Delta.

### Change Data Feed (CDF)

**One-liner:** A Delta Lake feature that exposes, commit by commit, exactly which rows were inserted/updated/deleted — a stream of *changes* rather than a snapshot.

**Elaborate:** Downstream consumers can process only what changed. That is precisely what a Delta Sync vector index needs: each commit's row changes become vector upserts/deletes.

**In this project:** both tables created with `delta.enableChangeDataFeed = true` — this is the plumbing that lets the vector index track `docs_text` automatically.

### Incremental ingestion

**One-liner:** Processing only *new* data on each run, instead of reprocessing everything.

**In this project:** `docs_track` records processed file names; each run extracts text only from PDFs in the volume not yet in that table, then records them. Re-running the notebook after dropping a new PDF into the volume is safe and cheap.

### Chunking / RecursiveCharacterTextSplitter / chunk overlap

**One-liner:** Splitting long documents into retrieval-sized pieces; a *recursive* splitter tries the largest separators first (`\n\n`, then `\n`, then space) so chunks break on natural boundaries.

**Elaborate:** Chunk size is a retrieval-quality dial: too small → context fragments, retriever returns shards without full meaning; too large → each chunk is diluted and the prompt bloats. **Overlap** (here 200 of 1000 chars) repeats a tail of the previous chunk so a sentence straddling a boundary isn't cut in half and lost from both sides.

**In this project:** `RecursiveCharacterTextSplitter(separators=["\n\n","\n"," ",""], chunk_size=1000, chunk_overlap=200)`, then chunks are inserted as rows in `docs_text`.

### pandas UDF

**One-liner:** A Spark user-defined function that runs vectorized pandas logic per batch, bridging Python code and distributed Spark SQL.

**In this project:** a `get_chunks` pandas UDF carries the Python-side chunk list into a SQL `explode()` insert — Spark-native insertion of chunks into `docs_text`.

## 3. Framework & MLOps terms

### LangChain

**One-liner:** The orchestration framework that standardizes how you wire prompts, LLMs, retrievers and memory into repeatable components and chains.

**Elaborate:** Instead of hand-writing retrieval + prompt-filling + API calls, LangChain gives you interchangeable abstractions: chat models, prompt templates, retrievers, vectorstore wrappers, and chains that compose them.

**In this project (the exact pieces):**

* `ChatDatabricks` — chat-model wrapper for a Databricks foundation-model endpoint
* `DatabricksVectorSearch` — vectorstore wrapper that turns the VS index into a retriever
* `PromptTemplate` — the templated persona/rules prompt
* `RetrievalQA` — the ready-made RAG chain: retrieve → fill prompt → call LLM
* `chain_type="stuff"` — the simplest document strategy: *stuff* all retrieved chunks into one prompt. (Alternatives — `map_reduce`, `refine` — process chunks in multiple LLM calls; overkill when a few 1000-char chunks fit one context window.)

### LangGraph

**One-liner:** LangChain's library for building agents as **state graphs** — nodes (steps), edges (transitions), shared state — enabling cycles, branching and tool-calling loops that plain chains can't express.

**Elaborate:** A chain is a straight line (retrieve → generate). An *agent* decides its own path: does it need to retrieve? call a tool? ask the user? LangGraph makes that a controllable, inspectable graph.

**In this project:** installed in the dependency set (a prerequisite of `databricks-agents`), but the chatbot itself is a linear RAG chain — no branching — so LangGraph is the foundation you'd graduate to if the bot gained tools or multi-step reasoning.

### MLflow

**One-liner:** The open-source platform for the ML lifecycle: tracking experiments, packaging models, and managing versions.

**In this project (three concrete roles):**

* **Tracking** — the chain is logged in a run under experiment "RAG Chatbot"
* **Registry** — `mlflow.set_registry_uri("databricks-uc")` + `registered_model_name` registers the model in **Unity Catalog** (`self_chatbot.rag.pancake_chatbot_model`) with versioning and aliases — this is what Model Serving deploys
* **pyfunc** — the packaging flavor that wraps any Python model behind one uniform `predict` interface, so serving never needs to know it's a LangChain chain inside

### Models-from-code

**One-liner:** Logging a model by pointing MLflow at a *source file* whose `mlflow.models.set_model(model)` entry point rebuilds the model at load time — instead of serializing the model object itself.

**Elaborate (a real lesson from this project):** MLflow's langchain flavor tried to serialize the RetrievalQA chain to config YAML — lossy, the custom prompt and LLM config were silently dropped, and the artifact was unloadable in serving. **Models-from-code fixes it**: MLflow stores only (a) the code path and (b) the pip requirements; Model Serving re-imports the file and calls `load_context`, so the *exact same code* builds the retriever, LLM and chain in the container. Rule of thumb: prefer models-from-code for anything with rich custom Python objects.

### ResponsesAgent / agent schema

**One-liner:** MLflow's standard input/output contract for conversational agents — requests arrive as `{"input": [...]}` (a message list), responses return typed text output items — the format chat UIs like the Databricks Playground speak natively.

**In this project:** `ChatbotAgent` extends `mlflow.pyfunc.ResponsesAgent`; `predict` extracts the latest question from the message list, invokes the RAG chain, and returns a `ResponsesAgentResponse` — which is exactly why the same served model works in the Agent Playground and Review App with zero UI code.

### Model Serving endpoint / scale-to-zero / provisioned concurrency

**One-liner:** A Model Serving endpoint is Databricks-managed infrastructure that serves a model behind a REST API — you never see the container, load balancer or autoscaler.

**Elaborate:** **Scale-to-zero** means compute cost drops to nothing when idle (with cold-start latency on the first request after idle). **Provisioned concurrency** is how many simultaneous requests the endpoint can serve at its cap. Serving also supports **secrets as environment variables** — the deployed agent gets `DATABRICKS_TOKEN` and `DATABRICKS_HOST` injected so it can authenticate to Vector Search from inside the container.

**In this project:** `chatbot_endpoint` — CPU compute, scale-to-zero, max provisioned concurrency 4, env var `DATABRICKS_TOKEN={{secrets/demo/azure3-token}}`.

### Model version / alias

**One-liner:** Every log of the same registered model creates a new **version**; an **alias** (like `model-to-deploy`) is a named pointer to one version — deploy the alias, not the hardcoded number.

**In this project:** the deploy notebook sets alias `model-to-deploy` to the latest version, removes incompatible older deployments, and updates the endpoint to the alias.

### Agent Playground / Review App

**One-liner:** Databricks UIs to chat with a served agent and leave structured feedback — a free "test UI" for your endpoint.

**In this project:** the registered model page hosts the playground; feedback can later be used for evaluation.

### Environment validation (uv / env_manager)

**One-liner:** Re-loading the logged model in a *clean* environment with only its declared pip requirements, and scoring it — catching dependency errors *before* a 5–10 minute serving build fails.

**In this project:** `mlflow.models.predict(..., env_manager="uv")` in the RAG Chatbot notebook — the gate that must pass before deploying.

### Authentication: PAT / secret scope

**One-liner:** A **personal access token** authenticates API calls; a **secret scope** is Databricks' vault for storing and referencing secrets without hardcoding.

**In this project:** secret scope `demo`, key `azure3-token`. The notebooks read it for auth; the serving endpoint injects the same token as an env var for the deployed agent. (Production note: service principals are recommended over PATs.)

## 4. Models used in this project — and why these, not others

### Embedding model: `databricks-qwen3-embedding-0-6b`

* **What:** a Databricks-managed embedding model (0.6B-parameter Qwen3 embedding family), consumed as a pay-per-token endpoint.
* **Why this one:**
  1. **Managed & index-native** — the Delta Sync index calls it directly: zero deployment, zero embedding code, zero GPU ops. An external/self-hosted embedder would mean running and paying for extra serving infrastructure.
  2. **Right size** — 0.6B params is cheap and fast per chunk; embeddings are a high-volume, low-reasoning workload — spending on a larger embedder rarely improves retrieval for a single-document-domain bot.
  3. **Multilingual** — the prompt supports answering in requested languages (Hindi, French…), which only works if retrieval is multilingual too; Qwen3 embedding models are trained multilingual.
* **Why not others:**
  * *Self-hosted open embedders (BGE, GTE via a custom serving endpoint)* — more control, but extra infra, cost, and a second artifact to maintain; unnecessary when a managed equivalent is index-integrated.
  * *A larger embedding model* — marginal quality gain, higher per-chunk cost and latency, at chunk volumes this small.
  * *No embedding model at all in code* — worth stressing: because the index computes embeddings, our code contains **no embedding call** — one less dependency (this is exactly why `databricks-vectorsearch` alone suffices in the agent).

### LLM: `databricks-meta-llama-3-3-70b-instruct`

* **What:** Meta's Llama 3.3 70B Instruct — open-weights, instruction-tuned, ~128K-token context, multilingual — served on Databricks as a **pay-per-token foundation model endpoint**.
* **Why this one:**
  1. **Open weights on your own platform** — runs inside Databricks governance: no data leaves the workspace to a third-party API, which matters for private documents. Closed external APIs (OpenAI, Anthropic) would take prompt content (retrieved document chunks) out of the governed environment.
  2. **Quality at cost** — 70B-class instruct models follow RAG prompts well (refusals, "I don't know", language switching). Llama 3.3 70B was specifically trained to rival much larger models at far lower cost.
  3. **Zero ops** — it is a ready-made foundation-model endpoint: no GPUs, no deployment, no version management; you pay only per token.
  4. **Multilingual** — matches the product requirement of answering in a user-requested language.
  5. **Long context** — the `stuff` strategy (all chunks in one prompt) is only safe because the context window comfortably fits retrieved chunks.
* **Why not others:**
  * *Smaller models (Llama 3.x 8B / Qwen 7B-class)* — cheaper and faster, but noticeably weaker instruction-following for strict refusal/grounding prompts; hallucination risk rises exactly where RAG guardrails need obedience.
  * *Frontier closed models (GPT-4-class, Claude)* — stronger on some benchmarks, but per-token cost is higher and document content would leave the workspace's governed boundary; no such quality need exists for a recipe-domain bot.
  * *Older Databricks foundation models (DBRX)* — an earlier MoE generation; Llama 3.3 70B superseded it on quality-per-dollar.
  * *Self-hosting open weights on GPU serving* — full control, but you'd own GPU cost, autoscaling and uptime for zero benefit over the managed endpoint at this scale.

### The served model: `self_chatbot.rag.pancake_chatbot_model` (MLflow pyfunc; legacy resource name)

* **What:** not an LLM — the *packaged chatbot*: `ChatbotAgent` (ResponsesAgent) wrapping the retriever + prompt + Llama 3.3 70B chain.
* **Why pyfunc models-from-code:** one uniform `predict` contract Model Serving can deploy regardless of what's inside; and the whole chain is rebuilt from `chatbot_agent.py` at load time — the fix for the lossy langchain serialization (see *Models-from-code* above).

### Quick reference — every model/endpoint in the project

| Name | Role | Type |
| --- | --- | --- |
| `databricks-qwen3-embedding-0-6b` | Embeds text chunks & queries | Managed foundation model (used by index) |
| `databricks-meta-llama-3-3-70b-instruct` | Generates answers | Managed foundation model (pay-per-token) |
| `doc_vector_endpoint` | Hosts the vector index | Vector Search endpoint (server) |
| `self_chatbot.rag.docs_idx` | Hybrid vector search over chunks | Delta Sync index |
| `self_chatbot.rag.pancake_chatbot_model` | The packaged chatbot agent | MLflow pyfunc registered in UC |
| `chatbot_endpoint` | Serves the agent | Model Serving endpoint (CPU, scale-to-zero) |

## 5. Interview one-paragraph answers (memorize these)

* **"What is RAG and why use it?"** — Retrieval-Augmented Generation fetches relevant passages from my own data and injects them into the LLM's prompt before it answers, so it responds from evidence rather than parametric memory. I use it because it grounds answers in current, private documents without retraining any model — updating knowledge is just updating documents.
* **"Vector index vs vector database?"** — The database is the system that stores vectors and answers nearest-neighbor queries; the index is the searchable data structure inside it that organizes those vectors. In my project both roles collapse into one platform component: a Databricks Vector Search Delta Sync index.
* **"LangChain vs LangGraph?"** — LangChain composes prompts, models and retrievers into linear chains; LangGraph generalizes that into stateful graphs with cycles for agentic behavior — routing, tools, retries. My chatbot is a linear RetrievalQA chain (LangChain); LangGraph ships in the stack for when it needs to become a real agent.
* **"Why Llama 3.3 70B?"** — Open weights inside my workspace's governance boundary, no infra to run, pay-per-token, 128K context for stuffing retrieved chunks, and strong multilingual instruction-following that my grounding and refusal prompt depends on — at a fraction of frontier-model or self-hosted-GPU cost.
* **"Why did your model break in serving, and how did you fix it?"** — Two causes: lossy chain serialization (langchain flavor dropped the custom prompt and LLM from model.yaml) and broken/missing pip requirements. Fix: models-from-code pyfunc — the chain is rebuilt from source at load time, with a fully pinned dependency list validated in an isolated `uv` environment before deploy.

---
*Definitions tailored to this project's stack: Databricks, Unity Catalog, Delta Lake, Databricks Vector Search, LangChain, MLflow, Model Serving. Generic text-book wording was adapted to how each term is actually used here.*
