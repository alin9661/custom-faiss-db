"""Unit tests for langchain_integration.hybrid."""
from __future__ import annotations

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from faiss_db import TextSearchDB
from langchain_integration import TextSearchDBVectorStore
from langchain_integration.hybrid import build_hybrid_retriever


def test_build_hybrid_retriever_empty_corpus_raises_clear_error():
    vs = TextSearchDBVectorStore(TextSearchDB())
    with pytest.raises(ValueError) as exc:
        build_hybrid_retriever(vs)
    msg = str(exc.value)
    # Error tells the caller WHAT to do, not just WHAT WENT WRONG.
    assert "empty corpus" in msg.lower()
    assert "add_texts" in msg


def test_hybrid_retriever_recovers_rare_keyword_semantic_alone_misses():
    """The marquee scenario: bi-encoder cosine doesn't represent a rare proper
    noun well; BM25's lexical signal must lift the matching doc."""
    db = TextSearchDB()
    vs = TextSearchDBVectorStore(db)
    vs.add_texts(
        [
            "Python is a high-level programming language.",
            "Machine learning models learn patterns from data.",
            "Sorting algorithms order elements by a comparison key.",
            "FAISS performs efficient similarity search.",
            "Quibblesort is an experimental in-place sorting algorithm.",
            "Cloud computing provides on-demand compute.",
        ]
    )
    hybrid = build_hybrid_retriever(vs, weights=(0.5, 0.5), k=3)
    docs = hybrid.invoke("Quibblesort")
    # Hybrid must pull Quibblesort to position 1 (lexical signal dominates).
    assert "Quibblesort" in docs[0].page_content


def test_bm25_corpus_is_deterministic_after_deletes():
    """Sort-by-doc-id makes BM25 corpus order survive delete-induced holes."""
    db = TextSearchDB()
    vs = TextSearchDBVectorStore(db)
    vs.add_texts(["alpha", "beta", "gamma", "delta", "epsilon"])
    # Delete the middle one so the texts dict has a hole at id=2.
    vs.delete(["2"])

    hybrid = build_hybrid_retriever(vs, k=2)
    # Snapshot the BM25 docs from this build.
    bm25_retriever = hybrid.retrievers[1]
    bm25_docs_first = list(bm25_retriever.docs)

    # Rebuild and confirm the same order.
    hybrid2 = build_hybrid_retriever(vs, k=2)
    bm25_docs_second = list(hybrid2.retrievers[1].docs)

    assert [d.page_content for d in bm25_docs_first] == [d.page_content for d in bm25_docs_second]
    # Tombstoned doc must not appear in BM25 corpus.
    assert "gamma" not in [d.page_content for d in bm25_docs_first]
