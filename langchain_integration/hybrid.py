"""Hybrid (semantic + BM25) retrieval and cross-encoder re-ranking."""
from __future__ import annotations

from typing import List, Optional, Tuple

from langchain_classic.retrievers import (
    ContextualCompressionRetriever,
    EnsembleRetriever,
)
from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_community.retrievers import BM25Retriever
from langchain_core.retrievers import BaseRetriever

from .vectorstore import TextSearchDBVectorStore


def build_hybrid_retriever(
    vectorstore: TextSearchDBVectorStore,
    weights: Tuple[float, float] = (0.6, 0.4),
    k: int = 4,
) -> EnsembleRetriever:
    """Combine semantic retrieval (TextSearchDB) with lexical (BM25).

    BM25 is built from a one-shot snapshot of the corpus; documents added
    to the underlying DB after this call will not appear in BM25 results.
    Rebuild via this function if you mutate the store.

    Args:
        vectorstore: the LangChain VectorStore backed by TextSearchDB.
        weights: (semantic, lexical) — must sum to 1.0 for clean RRF.
        k: top-k from each retriever before fusion.
    """
    if not vectorstore.db.texts:
        raise ValueError("Cannot build BM25 over an empty corpus.")

    texts = list(vectorstore.db.texts.values())
    metadatas = [
        {**vectorstore.db.metadata.get(doc_id, {}), "_id": doc_id}
        for doc_id in vectorstore.db.texts.keys()
    ]

    bm25 = BM25Retriever.from_texts(texts, metadatas=metadatas)
    bm25.k = k

    semantic = vectorstore.as_retriever(search_kwargs={"k": k})
    return EnsembleRetriever(retrievers=[semantic, bm25], weights=list(weights))


def build_reranked_retriever(
    base_retriever: BaseRetriever,
    top_n: int = 5,
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> ContextualCompressionRetriever:
    """Wrap a retriever with a cross-encoder reranker.

    The cross-encoder scores (query, doc) pairs jointly, which usually
    beats bi-encoder cosine on precision at small top_n.

    Args:
        base_retriever: any LangChain retriever (e.g. hybrid).
        top_n: final number of documents after re-ranking.
        model: HuggingFace cross-encoder model name.
    """
    encoder = HuggingFaceCrossEncoder(model_name=model)
    compressor = CrossEncoderReranker(model=encoder, top_n=top_n)
    return ContextualCompressionRetriever(
        base_compressor=compressor, base_retriever=base_retriever
    )
