from __future__ import annotations

from typing import Any, Iterable, List, Optional

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from faiss_db import TextSearchDB


class TextSearchDBEmbeddings(Embeddings):
    """Embeddings shim that delegates to a TextSearchDB's SentenceTransformer.

    Exposed so downstream LangChain features that re-embed queries
    (MMR, MultiQueryRetriever) have a usable handle.
    """

    def __init__(self, db: TextSearchDB):
        self._db = db

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._db.model.encode(texts).tolist()

    def embed_query(self, text: str) -> List[float]:
        return self._db.model.encode(text).tolist()


class TextSearchDBVectorStore(VectorStore):
    """LangChain VectorStore adapter for TextSearchDB.

    Wraps an existing TextSearchDB so it plugs into any LangChain chain,
    retriever, or agent. The underlying DB owns its own embedding model;
    the LangChain `embedding` parameter is therefore optional.
    """

    def __init__(self, db: TextSearchDB):
        self.db = db
        self._embeddings = TextSearchDBEmbeddings(db)

    @property
    def embeddings(self) -> Embeddings:
        return self._embeddings

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: Optional[List[dict]] = None,
        **kwargs: Any,
    ) -> List[str]:
        text_list = list(texts)
        int_ids = self.db.add_documents_batch(text_list, metadatas)
        return [str(i) for i in int_ids]

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: Optional[dict] = None,
        **kwargs: Any,
    ) -> List[Document]:
        return [doc for doc, _ in self.similarity_search_with_score(query, k=k, filter=filter)]

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        filter: Optional[dict] = None,
        **kwargs: Any,
    ) -> List[tuple[Document, float]]:
        if filter:
            raw = self.db.search_with_filter(query, filter_criteria=filter, k=k)
        else:
            raw = self.db.search(query, k=k)

        out: List[tuple[Document, float]] = []
        for r in raw:
            # TextSearchDB.search now filters tombstoned ids, so empty-text
            # results should never reach here — but keep the guard for
            # forward-compat (custom searches, partial restores).
            if not r.get("text"):
                continue
            caller_metadata = r["metadata"] or {}
            # Namespaced key so caller-supplied `_id` survives. Some users
            # migrate from Chroma/Pinecone where `_id` is a common field.
            doc_metadata = {**caller_metadata, "_faiss_id": r["id"]}
            doc = Document(page_content=r["text"], metadata=doc_metadata)
            score = 1.0 / (1.0 + float(r["distance"]))
            out.append((doc, score))
        return out

    def delete(self, ids: Optional[List[str]] = None, **kwargs: Any) -> bool:
        """Delete by id. Non-numeric ids (e.g. UUIDs from another store) are
        treated as 'not found' rather than raising, matching LangChain's
        contract that False indicates at least one id was not deleted.
        """
        if not ids:
            return False
        all_ok = True
        for sid in ids:
            try:
                int_id = int(sid)
            except (TypeError, ValueError):
                all_ok = False
                continue
            ok = self.db.delete_document(int_id)
            all_ok = all_ok and ok
        return all_ok

    @classmethod
    def from_texts(
        cls,
        texts: List[str],
        embedding: Optional[Embeddings] = None,
        metadatas: Optional[List[dict]] = None,
        *,
        model_name: str = "all-MiniLM-L6-v2",
        index_type: str = "flat",
        **kwargs: Any,
    ) -> "TextSearchDBVectorStore":
        db = TextSearchDB(model_name=model_name, index_type=index_type)
        vs = cls(db)
        vs.add_texts(texts, metadatas=metadatas)
        return vs

    @classmethod
    def from_db(cls, db: TextSearchDB) -> "TextSearchDBVectorStore":
        return cls(db)
