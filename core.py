# core.py – manual RAG pipeline without RetrievalQA

import time
from typing import List, Tuple

from langchain_community.embeddings import SentenceTransformerEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama


# 1. Load vector store and LLM once
def load_components():
    """Load the existing FAISS index from .index/ and the local Ollama model."""
    embeddings = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")

    # Load your already existing FAISS index safely
    vectorstore = FAISS.load_local(
        ".index",                 # 👈 this is your folder
        embeddings,
        index_name="index",       # 👈 because the files are index.faiss / index.pkl
        allow_dangerous_deserialization=True
    )

    llm = ChatOllama(
        model="llama3.2",  # or whatever model name your app uses
        temperature=0.2,
    )

    return vectorstore, llm


VECTORSTORE, LLM = load_components()


def _build_context(docs, max_chars: int = 2000) -> str:
    """Concatenate retrieved docs into a context string, truncated if too long."""
    parts = []
    total = 0
    for d in docs:
        text = d.page_content
        if total + len(text) > max_chars:
            break
        parts.append(text)
        total += len(text)
    return "\n\n".join(parts)


def ask_byd_assistant(query: str) -> Tuple[str, List[str], float]:
    """
    Core function used by both the Streamlit app and eval_text.py.
    Returns: answer_text, retrieved_doc_ids, latency_seconds
    """
    start = time.time()

    # 1) Retrieve top-k relevant documents
    docs = VECTORSTORE.similarity_search(query, k=3)
    retrieved_ids = [str(d.metadata.get("id", "")) for d in docs]

    context = _build_context(docs)

    # 2) Build a simple RAG-style prompt
    prompt = f"""You are a BYD electric vehicle assistant.

Use ONLY the information in the context below to answer the user's question.
If the answer is not in the context, say that the information is not available.

Context:
{context}

Question: {query}

Answer:"""

    # 3) Generate answer with Ollama
    response = LLM.invoke(prompt)
    # ChatOllama returns an object with .content in recent versions
    answer = getattr(response, "content", response)

    end = time.time()
    latency = end - start

    return answer.strip(), retrieved_ids, latency
