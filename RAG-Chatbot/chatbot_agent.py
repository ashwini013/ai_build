"""Appliance chatbot: RAG chain over a Databricks Vector Search index.

Logged to MLflow as a models-from-code pyfunc model
(self_chatbot.rag.appliance_chatbot_model) and served on chatbot_endpoint.
The retriever, LLM and chain are rebuilt from this code at load time (inside
Model Serving), so nothing lossy is serialized into the artifact — the
langchain config-based serialization dropped the custom prompt and the LLM.
"""

import os

from uuid import uuid4

import mlflow
from mlflow.pyfunc import ResponsesAgent
from mlflow.types.responses import ResponsesAgentRequest, ResponsesAgentResponse
from databricks.vector_search.client import VectorSearchClient
from databricks_langchain import ChatDatabricks
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

INDEX_NAME = "self_chatbot.rag.docs_idx"
VECTOR_SEARCH_ENDPOINT_NAME = "doc_vector_endpoint"
LLM_ENDPOINT_NAME = "databricks-meta-llama-3-3-70b-instruct"

TEMPLATE = """You are an assistant for pancake-related questions: recipes, ingredients, cooking methods, variations and serving ideas for pancakes. If the question is not related to pancakes or food made from your documents, kindly decline to answer. If you don't know the answer, just say that you don't know, don't try to make up an answer. If the context doesn't contain the recipe or information asked for, say so. Keep the answer explanatory. If the question explicitly asks for a specific language (for example "in Hindi" or "answer in French"), provide the answer in that language; otherwise answer in English.
Use the following pieces of context to answer the question at the end:
{context}

Question: {question}
Answer:
"""


def get_retriever():
    """Build the retriever from the vector search index.

    DATABRICKS_TOKEN / DATABRICKS_HOST are injected by the serving endpoint
    config ({{secrets/demo/azure3-token}}); otherwise fall back to ambient
    auth, which works in notebooks and in Model Serving.
    """
    from langchain_community.vectorstores import DatabricksVectorSearch

    token = os.environ.get("DATABRICKS_TOKEN")
    host = os.environ.get("DATABRICKS_HOST")
    if token and host:
        vs = VectorSearchClient(workspace_url=host, personal_access_token=token)
    else:
        vs = VectorSearchClient(disable_notice=True)
    vs_index = vs.get_index(
        endpoint_name=VECTOR_SEARCH_ENDPOINT_NAME,
        index_name=INDEX_NAME,
    )
    # The index computes embeddings itself (databricks-qwen3-embedding-0-6b),
    # so no embedding model is needed here.
    vectorstore = DatabricksVectorSearch(vs_index, text_column="text")
    return vectorstore.as_retriever()


class ChatbotAgent(mlflow.pyfunc.ResponsesAgent):
    """Speaks the agent schema the Playground/Review App uses: requests arrive
    as {"input": [...]} (ResponsesAgentRequest) and answers go back as assistant
    text output items — same pattern as the ai-agent demo's agent.py."""

    def load_context(self, context):
        prompt = PromptTemplate(template=TEMPLATE, input_variables=["context", "question"])
        self.chain = RetrievalQA.from_chain_type(
            llm=ChatDatabricks(endpoint=LLM_ENDPOINT_NAME, max_tokens=200),
            chain_type="stuff",
            retriever=get_retriever(),
            chain_type_kwargs={"prompt": prompt},
        )

    @staticmethod
    def _extract_question(request) -> str:
        if isinstance(request.input, str):
            return request.input
        last = request.input[-1]
        content = getattr(last, "content", last)
        if isinstance(content, list):
            return " ".join(
                c.get("text", "") if isinstance(c, dict) else getattr(c, "text", str(c))
                for c in content
            )
        return str(content)

    def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
        question = self._extract_question(request)
        result = self.chain.invoke({"query": question})
        answer = result["result"] if isinstance(result, dict) else str(result)
        return ResponsesAgentResponse(
            output=[self.create_text_output_item(text=answer, id=str(uuid4()))],
            custom_outputs=request.custom_inputs,
        )


# Models-from-code entry point: MLflow imports this file and uses this model
# both when logging and when loading inside Model Serving.
model = ChatbotAgent()
mlflow.models.set_model(model)