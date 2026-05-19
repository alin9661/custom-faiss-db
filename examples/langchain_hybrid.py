#!/usr/bin/env python3
"""Hybrid + re-rank demo: compare pure-semantic vs hybrid vs hybrid+rerank.

Headline scenario: a query for a rare proper noun ("Quibblesort") that
the bi-encoder doesn't represent well. BM25's lexical signal lifts it,
and the cross-encoder confirms it.

Run:
    python examples/langchain_hybrid.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from faiss_db import TextSearchDB
from langchain_integration import TextSearchDBVectorStore
from langchain_integration.hybrid import build_hybrid_retriever, build_reranked_retriever


CORPUS = [
    "Python is a high-level programming language.",
    "Machine learning models learn patterns from data.",
    "Sorting algorithms order elements by a comparison key.",
    "FAISS performs efficient similarity search over dense vectors.",
    "Quibblesort is an experimental in-place sorting algorithm with O(n log n) worst-case behavior.",
    "Natural language processing involves syntactic and semantic analysis.",
    "Vector databases store embeddings for retrieval.",
    "Cloud computing provides on-demand compute resources.",
    "Cross-encoders score query-document pairs jointly.",
    "BM25 ranks documents using term frequency and inverse document frequency.",
]

QUERY = "What is Quibblesort?"
K = 3


def fmt(docs, n=K):
    return [d.page_content[:70] for d in docs[:n]]


def main() -> int:
    db = TextSearchDB()
    vs = TextSearchDBVectorStore(db)
    vs.add_texts(CORPUS)

    print(f"Query: {QUERY!r}\n")

    print(f"-- Pure semantic (top {K}) --")
    for i, doc in enumerate(vs.similarity_search(QUERY, k=K), 1):
        print(f"  {i}. {doc.page_content[:70]}")
    print()

    print(f"-- Hybrid (semantic 0.6 + BM25 0.4, top {K}) --")
    hybrid = build_hybrid_retriever(vs, weights=(0.6, 0.4), k=K)
    docs = hybrid.invoke(QUERY)
    for i, doc in enumerate(docs[:K], 1):
        print(f"  {i}. {doc.page_content[:70]}")
    print()

    print(f"-- Hybrid + cross-encoder rerank (top {K}) --")
    reranked = build_reranked_retriever(hybrid, top_n=K)
    docs = reranked.invoke(QUERY)
    for i, doc in enumerate(docs[:K], 1):
        print(f"  {i}. {doc.page_content[:70]}")
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
