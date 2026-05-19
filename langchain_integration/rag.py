"""Loader pipeline + RAG chain.

Build a knowledge base from local files / URLs, then assemble a
retrieval-augmented generation chain that synthesizes answers via Cerebras.
"""

from __future__ import annotations

import os
from typing import List, Optional

from langchain_cerebras import ChatCerebras
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_community.document_loaders import TextLoader, WebBaseLoader
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from langchain_text_splitters import RecursiveCharacterTextSplitter

from faiss_db import TextSearchDB

from .vectorstore import TextSearchDBVectorStore

DEFAULT_MODEL = "qwen-3-235b-a22b-instruct-2507"


RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You answer questions using only the context provided. "
            "If the context is insufficient, say so explicitly. "
            "Cite each claim with [source: <filename>] using the 'source' "
            "field from the context metadata.",
        ),
        ("human", "Context:\n{context}\n\nQuestion: {input}"),
    ]
)


def _load_one(path: str) -> List[Document]:
    """Dispatch a single path to the right LangChain loader.

    SECURITY: ``path`` is trusted. Do NOT pass user-controlled input here.
    URLs reach internal hosts (e.g., cloud-metadata endpoints, intranet
    services); local paths read anywhere the process can. If/when this
    library gets wrapped in a server, add scheme/host allowlists and a
    filesystem-root prefix check before calling this function.
    """
    if path.startswith(("http://", "https://")):
        return WebBaseLoader(path).load()

    lower = path.lower()
    if lower.endswith(".pdf"):
        # PDF support is best-effort — pypdf may not be available.
        from langchain_community.document_loaders import PyPDFLoader

        return PyPDFLoader(path).load()
    if lower.endswith((".md", ".markdown", ".txt", ".rst")):
        return TextLoader(path, encoding="utf-8").load()

    # Fallback: treat as plaintext.
    return TextLoader(path, encoding="utf-8").load()


def build_kb_from_files(
    paths: List[str],
    db_path: Optional[str] = None,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> TextSearchDBVectorStore:
    """Load files/URLs, chunk them, and index into a fresh TextSearchDB.

    SECURITY: ``paths`` is trusted. See ``_load_one`` for details — passing
    untrusted input enables SSRF and arbitrary file read.

    Note on chunk sizing: the default 1000/200 matches LangChain conventions
    and works for embedding models with ~512+ token windows. The default
    embedder (``all-MiniLM-L6-v2``) only sees 256 tokens, so 1000-char
    chunks get silently truncated mid-text. For that model, prefer
    ``chunk_size=400, chunk_overlap=80``.

    Args:
        paths: file paths or URLs to ingest. MUST be trusted.
        db_path: if provided, save the resulting DB to this directory.
        chunk_size: target characters per chunk.
        chunk_overlap: overlap between adjacent chunks.

    Returns:
        A populated TextSearchDBVectorStore.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    texts: List[str] = []
    metadatas: List[dict] = []
    for path in paths:
        for raw in _load_one(path):
            for i, chunk in enumerate(splitter.split_text(raw.page_content)):
                texts.append(chunk)
                metadatas.append(
                    {**(raw.metadata or {}), "source": path, "chunk_index": i}
                )

    db = TextSearchDB()
    vs = TextSearchDBVectorStore(db)
    if texts:
        vs.add_texts(texts, metadatas=metadatas)

    if db_path:
        db.save(db_path)

    return vs


def build_rag_chain(
    vectorstore: TextSearchDBVectorStore,
    model: str = DEFAULT_MODEL,
    k: int = 4,
    api_key: Optional[str] = None,
    timeout: float = 60.0,
    max_retries: int = 2,
) -> Runnable:
    """Compose a retrieval chain over the given vector store.

    The chain takes ``{"input": <question>}`` and returns a dict with
    ``answer`` (str) and ``context`` (list[Document]).

    The caller is responsible for loading ``.env`` (e.g. via
    ``python-dotenv``) before calling this function — library code does
    not touch ``os.environ`` beyond reading the key.

    Args:
        vectorstore: the LangChain VectorStore to retrieve from.
        model: Cerebras model name.
        k: number of chunks to retrieve.
        api_key: override CEREBRAS_API_KEY env var.
        timeout: per-request timeout in seconds. A hung connection no
            longer blocks the chain forever.
        max_retries: client-side retries for transient 429/5xx. Set 0 to
            disable.
    """
    key = api_key or os.environ.get("CEREBRAS_API_KEY")
    if not key:
        raise RuntimeError(
            "CEREBRAS_API_KEY is not set. Get a key at https://cloud.cerebras.ai "
            "and export it before building the chain."
        )

    llm = ChatCerebras(
        model=model,
        api_key=key,
        timeout=timeout,
        max_retries=max_retries,
    )
    doc_chain = create_stuff_documents_chain(llm, RAG_PROMPT)
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    return create_retrieval_chain(retriever, doc_chain)
