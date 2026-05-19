"""Tests for langchain_integration.vectorstore.TextSearchDBVectorStore.

No LLM calls and no network — only the adapter contract.
"""
from __future__ import annotations

import os
import sys
import tempfile

import pytest

# Allow `from faiss_db import ...` when pytest is run from the repo root.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from faiss_db import TextSearchDB
from langchain_core.documents import Document

from langchain_integration import TextSearchDBVectorStore


@pytest.fixture
def small_corpus():
    return [
        ("Python is a high-level programming language.", {"category": "programming", "year": 2024, "rating": 4.5}),
        ("Machine learning enables computers to learn from data.", {"category": "AI", "year": 2023, "rating": 4.7}),
        ("FAISS is a library for similarity search.", {"category": "tools", "year": 2022, "rating": 4.2}),
        ("Natural language processing models understand text.", {"category": "AI", "year": 2024, "rating": 4.4}),
        ("Cloud computing provides on-demand resources.", {"category": "cloud", "year": 2021, "rating": 3.9}),
    ]


@pytest.fixture
def vs(small_corpus):
    db = TextSearchDB()
    store = TextSearchDBVectorStore(db)
    texts = [t for t, _ in small_corpus]
    metas = [m for _, m in small_corpus]
    store.add_texts(texts, metadatas=metas)
    return store


def test_add_texts_returns_string_ids(small_corpus):
    db = TextSearchDB()
    vs = TextSearchDBVectorStore(db)
    texts = [t for t, _ in small_corpus]
    ids = vs.add_texts(texts, metadatas=[m for _, m in small_corpus])
    assert ids == [str(i) for i in range(len(texts))]
    assert len(db) == len(texts)


def test_similarity_search_returns_documents(vs):
    docs = vs.similarity_search("programming languages", k=3)
    assert len(docs) == 3
    assert all(isinstance(d, Document) for d in docs)
    assert all(d.page_content for d in docs)
    # the Python doc should be a strong match
    assert any("Python" in d.page_content for d in docs)


def test_similarity_search_with_score_normalized(vs):
    pairs = vs.similarity_search_with_score("AI and learning", k=4)
    assert len(pairs) == 4
    scores = [s for _, s in pairs]
    # all scores in (0, 1]
    assert all(0.0 < s <= 1.0 for s in scores)
    # sorted descending (best match first)
    assert scores == sorted(scores, reverse=True)


def test_filter_passthrough_exact_match(vs):
    docs = vs.similarity_search("anything", k=5, filter={"category": "AI"})
    assert len(docs) > 0
    assert all(d.metadata.get("category") == "AI" for d in docs)


def test_filter_passthrough_dollar_in(vs):
    docs = vs.similarity_search("topic", k=5, filter={"category": {"$in": ["AI", "tools"]}})
    assert len(docs) > 0
    assert all(d.metadata.get("category") in {"AI", "tools"} for d in docs)


def test_filter_passthrough_range(vs):
    docs = vs.similarity_search("any", k=5, filter={"year": {"$gte": 2023}})
    assert len(docs) > 0
    assert all(d.metadata.get("year") >= 2023 for d in docs)


def test_save_load_round_trip(vs, small_corpus, tmp_path):
    path = str(tmp_path / "store")
    vs.db.save(path)
    loaded = TextSearchDB.load(path)
    loaded_vs = TextSearchDBVectorStore(loaded)
    a = [d.page_content for d in vs.similarity_search("python", k=3)]
    b = [d.page_content for d in loaded_vs.similarity_search("python", k=3)]
    assert a == b


def test_delete_by_id(vs):
    docs_before = vs.similarity_search("python language", k=5)
    target_id = next(d.metadata["_faiss_id"] for d in docs_before if "Python" in d.page_content)
    ok = vs.delete([str(target_id)])
    assert ok is True
    docs_after = vs.similarity_search("python language", k=5)
    assert not any("Python is a high-level" in d.page_content for d in docs_after)


def test_as_retriever_invokes(vs):
    retriever = vs.as_retriever(search_kwargs={"k": 2})
    docs = retriever.invoke("machine learning")
    assert len(docs) == 2
    assert all(isinstance(d, Document) for d in docs)


def test_from_texts_classmethod(small_corpus):
    texts = [t for t, _ in small_corpus]
    metas = [m for _, m in small_corpus]
    vs = TextSearchDBVectorStore.from_texts(texts, embedding=None, metadatas=metas)
    assert len(vs.db) == len(texts)
    docs = vs.similarity_search("programming", k=1)
    assert len(docs) == 1


def test_id_metadata_is_attached(vs):
    docs = vs.similarity_search("FAISS", k=1)
    assert "_faiss_id" in docs[0].metadata
    assert isinstance(docs[0].metadata["_faiss_id"], int)


# ---------------------------------------------------------------------------
# Edge cases surfaced by the /review pass
# ---------------------------------------------------------------------------


def test_similarity_search_on_empty_store_returns_empty():
    vs = TextSearchDBVectorStore(TextSearchDB())
    assert vs.similarity_search("anything", k=4) == []
    assert vs.similarity_search_with_score("anything", k=4) == []


def test_similarity_search_exact_duplicate_score_one(small_corpus):
    db = TextSearchDB()
    vs = TextSearchDBVectorStore(db)
    vs.add_texts([t for t, _ in small_corpus], metadatas=[m for _, m in small_corpus])
    query = small_corpus[0][0]
    pairs = vs.similarity_search_with_score(query, k=1)
    assert len(pairs) == 1
    _, score = pairs[0]
    assert score == pytest.approx(1.0, abs=1e-3)


def test_delete_nonexistent_id_returns_false(vs):
    assert vs.delete(["99999"]) is False


def test_delete_empty_list_returns_false(vs):
    assert vs.delete([]) is False
    assert vs.delete(None) is False


def test_delete_non_numeric_id_returns_false_not_raises(vs):
    # UUIDs and other non-numeric ids must not crash the adapter.
    assert vs.delete(["not-a-number"]) is False
    assert vs.delete(["550e8400-e29b-41d4-a716-446655440000"]) is False


def test_delete_then_search_excludes_deleted(vs):
    docs_before = vs.similarity_search("python language", k=5)
    target_id = next(d.metadata["_faiss_id"] for d in docs_before if "Python" in d.page_content)
    vs.delete([str(target_id)])
    # Ask for the full corpus size; tombstoned doc must not surface.
    leftover = vs.similarity_search("anything", k=10)
    assert all(d.metadata["_faiss_id"] != target_id for d in leftover)
    assert not any("Python is a high-level" in d.page_content for d in leftover)


def test_filter_zero_matches_returns_empty(vs):
    docs = vs.similarity_search("any", k=5, filter={"category": "no-such-category"})
    assert docs == []


def test_k_larger_than_corpus_returns_all(vs):
    n = len(vs.db)
    docs = vs.similarity_search("anything", k=n + 50)
    assert len(docs) == n


def test_caller_id_metadata_preserved():
    """Caller-supplied `_id` must survive — adapter injects `_faiss_id` instead."""
    db = TextSearchDB()
    vs = TextSearchDBVectorStore(db)
    vs.add_texts(
        ["doc with caller id"],
        metadatas=[{"_id": "caller-uuid", "category": "x"}],
    )
    docs = vs.similarity_search("doc with caller id", k=1)
    assert docs[0].metadata["_id"] == "caller-uuid"
    assert docs[0].metadata["_faiss_id"] == 0
