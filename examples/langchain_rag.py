#!/usr/bin/env python3
"""End-to-end RAG demo: TextSearchDB + LangChain + Cerebras.

Run:
    export CEREBRAS_API_KEY=...
    python examples/langchain_rag.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from faiss_db import TextSearchDB
from langchain_integration import TextSearchDBVectorStore
from langchain_integration.rag import build_rag_chain


CORPUS = [
    (
        "Python is a high-level, interpreted programming language known for "
        "its readability. It supports multiple paradigms including procedural, "
        "object-oriented, and functional.",
        {"source": "python-overview.md"},
    ),
    (
        "FAISS (Facebook AI Similarity Search) is a library for efficient "
        "similarity search and clustering of dense vectors. It supports both "
        "exact and approximate nearest neighbor search.",
        {"source": "faiss-overview.md"},
    ),
    (
        "Sentence-Transformers is a Python framework for state-of-the-art "
        "sentence and text embeddings. The all-MiniLM-L6-v2 model produces "
        "384-dimensional embeddings and is widely used as a default.",
        {"source": "sentence-transformers.md"},
    ),
    (
        "Retrieval-Augmented Generation (RAG) combines a retrieval step "
        "(usually over a vector store) with a generative LLM. The retrieved "
        "context is inserted into the prompt to ground the model's response.",
        {"source": "rag-overview.md"},
    ),
    (
        "Cerebras Inference serves Llama models at very high throughput, "
        "typically over 2000 tokens per second. It is accessed via an "
        "OpenAI-compatible HTTP API.",
        {"source": "cerebras-overview.md"},
    ),
]

QUESTIONS = [
    "What does FAISS do, and is it exact or approximate?",
    "Why use RAG instead of just asking the LLM directly?",
    "What embedding dimension does the default Sentence-Transformers model use?",
]


def main() -> int:
    if not os.environ.get("CEREBRAS_API_KEY"):
        print("CEREBRAS_API_KEY is not set. Get a key at https://cloud.cerebras.ai")
        return 1

    print("Building knowledge base...")
    db = TextSearchDB()
    vs = TextSearchDBVectorStore(db)
    texts = [t for t, _ in CORPUS]
    metas = [m for _, m in CORPUS]
    vs.add_texts(texts, metadatas=metas)
    print(f"  indexed {len(db)} documents\n")

    chain = build_rag_chain(vs, k=3)

    for q in QUESTIONS:
        print(f"Q: {q}")
        result = chain.invoke({"input": q})
        print(f"A: {result['answer']}\n")
        print("  retrieved:")
        for doc in result["context"]:
            src = doc.metadata.get("source", "?")
            print(f"    - [{src}] {doc.page_content[:80]}...")
        print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
