import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import json
import os
import warnings
from typing import List, Dict, Any, Optional, Set

class TextSearchDB:
    """
    A FAISS-based database for text search using sentence embeddings.
    """

    def __init__(self, model_name: str = 'all-MiniLM-L6-v2', dimension: Optional[int] = None, index_type: str = 'flat'):
        """
        Initialize the database.

        Args:
            model_name: Name of the sentence transformer model
            dimension: Embedding dimension (auto-detected if None)
            index_type: Type of FAISS index ('flat' for exact, 'ivf' for approximate)
        """
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        if dimension is None:
            # Get dimension from a dummy encoding
            dummy_embedding = self.model.encode("test")
            self.dimension = dummy_embedding.shape[0]
        else:
            self.dimension = dimension

        self.index_type = index_type

        # Create FAISS index
        if index_type == 'flat':
            self.index = faiss.IndexFlatL2(self.dimension)
        elif index_type == 'ivf':
            # IVF index with flat quantizer - start with reasonable default
            nlist = 100  # Will be adjusted when training
            quantizer = faiss.IndexFlatL2(self.dimension)
            self.index = faiss.IndexIVFFlat(quantizer, self.dimension, nlist)
        else:
            raise ValueError(f"Unsupported index_type: {index_type}. Use 'flat' or 'ivf'")

        # Storage
        self.metadata: Dict[int, Dict[str, Any]] = {}
        self.texts: Dict[int, str] = {}
        self.next_id = 0
        self._trained = False
        # Tombstones: deleted ids whose vectors still live in the FAISS index.
        # search()/search_with_filter() over-fetch and filter these out.
        self._deleted: Set[int] = set()

    def _min_train_size(self) -> int:
        """Minimum real-embedding count required to train IVF on real data.

        FAISS recommends >= 39 * nlist; we floor at 256 so tiny corpora
        don't slip through.
        """
        if self.index_type != 'ivf':
            return 0
        nlist = getattr(self.index, 'nlist', 100)
        return max(39 * nlist, 256)

    def train_index(self, training_vectors: Optional[np.ndarray] = None):
        """
        Train the index (required for IVF indexes).

        IVF refuses to train on synthetic random vectors — they have nothing
        to do with the embedding manifold, and centroids learned from them
        produce non-deterministic, low-recall results. If the corpus is too
        small AND the caller hasn't supplied real training vectors, the
        index auto-downgrades to flat (exact) and emits a warning.

        Args:
            training_vectors: Training vectors. If None, uses current documents.
                              Must be real embeddings, not synthetic.
        """
        if self.index_type == 'flat':
            self._trained = True
            return

        if self._trained:
            return

        if training_vectors is None:
            if len(self) < self._min_train_size():
                self._downgrade_to_flat(
                    f"IVF needs >= {self._min_train_size()} real embeddings to train; "
                    f"corpus has {len(self)}. Downgraded to flat (exact) index."
                )
                return
            training_vectors = np.array(
                [self.model.encode(self.texts[doc_id]) for doc_id in self.texts.keys()]
            ).astype(np.float32)

        self.index.train(training_vectors)
        self._trained = True

    def _downgrade_to_flat(self, reason: str) -> None:
        """Replace the (untrained) IVF index with a flat one. Visible via warnings.warn."""
        warnings.warn(reason, RuntimeWarning, stacklevel=3)
        self.index = faiss.IndexFlatL2(self.dimension)
        self.index_type = 'flat'
        self._trained = True

    def add_document(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> int:
        """
        Add a document to the database.

        Args:
            text: The text content
            metadata: Optional metadata dictionary

        Returns:
            Document ID
        """
        # Ensure index is trained
        if not self._trained:
            self.train_index()

        # Generate embedding
        embedding = self.model.encode(text).astype(np.float32)

        # Add to FAISS index
        self.index.add(embedding.reshape(1, -1))

        # Store text and metadata
        doc_id = self.next_id
        self.texts[doc_id] = text
        self.metadata[doc_id] = metadata or {}

        self.next_id += 1
        return doc_id

    def add_documents_batch(self, texts: List[str], metadata_list: Optional[List[Dict[str, Any]]] = None) -> List[int]:
        """
        Add multiple documents in batch for better performance.

        Args:
            texts: List of text contents
            metadata_list: Optional list of metadata dictionaries

        Returns:
            List of document IDs
        """
        if metadata_list is None:
            metadata_list = [{}] * len(texts)
        elif len(metadata_list) != len(texts):
            raise ValueError("metadata_list must have same length as texts")

        # Ensure index is trained
        if not self._trained:
            self.train_index()

        # Generate embeddings in batch
        embeddings = self.model.encode(texts, batch_size=32).astype(np.float32)

        # Add to FAISS index
        self.index.add(embeddings)

        # Store texts and metadata
        doc_ids = []
        for i, (text, meta) in enumerate(zip(texts, metadata_list)):
            doc_id = self.next_id + i
            self.texts[doc_id] = text
            self.metadata[doc_id] = meta or {}
            doc_ids.append(doc_id)

        self.next_id += len(texts)
        return doc_ids

    def search(self, query: str, k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for similar documents.

        Tombstoned (soft-deleted) IDs are filtered out so callers get
        the actual number of live results, up to k.

        Args:
            query: Search query
            k: Number of results to return

        Returns:
            List of results with id, text, metadata, and distance
        """
        if k <= 0 or len(self.texts) == 0:
            return []

        query_embedding = self.model.encode(query).astype(np.float32)

        # Over-fetch by the tombstone count so live results aren't shadowed
        # by deleted-but-still-indexed vectors.
        fetch_k = min(k + len(self._deleted), self.index.ntotal)
        if fetch_k <= 0:
            return []
        distances, indices = self.index.search(query_embedding.reshape(1, -1), fetch_k)

        results = []
        for i, idx in enumerate(indices[0]):
            if idx == -1:
                continue
            doc_id = int(idx)
            if doc_id in self._deleted or doc_id not in self.texts:
                continue
            results.append({
                'id': doc_id,
                'text': self.texts[doc_id],
                'metadata': self.metadata.get(doc_id, {}),
                'distance': float(distances[0][i])
            })
            if len(results) >= k:
                break
        return results

    def search_with_filter(self, query: str, filter_criteria: Dict[str, Any], k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for documents similar to the query with metadata filtering.

        Args:
            query: Search query
            filter_criteria: Dictionary of filter conditions
                Supported operations:
                - exact match: {'field': 'value'}
                - in list: {'field': {'$in': ['value1', 'value2']}}
                - range: {'field': {'$gte': min_val, '$lte': max_val}}
                - custom function: {'field': lambda x: x > 5}
            k: Number of results to return

        Returns:
            List of filtered results with id, text, metadata, and distance

        Examples:
            # Exact match
            db.search_with_filter("python", {'category': 'programming'})

            # In list
            db.search_with_filter("AI", {'difficulty': {'$in': ['beginner', 'intermediate']}})

            # Range
            db.search_with_filter("data", {'year': {'$gte': 2020, '$lte': 2024}})

            # Custom function
            db.search_with_filter("tech", {'rating': lambda x: x >= 4.0})
        """
        # NOTE: over-fetch is k*2 — for highly selective filters over a large
        # corpus this can return <k matches even when more exist past the
        # initial window. Future work: grow fetch_k exponentially until k
        # matches are found or the corpus is exhausted.
        all_results = self.search(query, k * 2)

        filtered_results = []
        for result in all_results:
            if self._matches_filter(result['metadata'], filter_criteria):
                filtered_results.append(result)
                if len(filtered_results) >= k:
                    break

        return filtered_results

    def _matches_filter(self, metadata: Dict[str, Any], filter_criteria: Dict[str, Any]) -> bool:
        """
        Check if metadata matches the filter criteria.

        Args:
            metadata: Document metadata
            filter_criteria: Filter conditions

        Returns:
            True if matches, False otherwise
        """
        for field, condition in filter_criteria.items():
            if field not in metadata:
                return False

            value = metadata[field]

            if isinstance(condition, dict):
                # Handle special operators
                if '$in' in condition:
                    if value not in condition['$in']:
                        return False
                elif '$gte' in condition or '$lte' in condition:
                    if not isinstance(value, (int, float)):
                        return False
                    if '$gte' in condition and value < condition['$gte']:
                        return False
                    if '$lte' in condition and value > condition['$lte']:
                        return False
                else:
                    # Unknown operator
                    return False
            elif callable(condition):
                # Custom function
                if not condition(value):
                    return False
            else:
                # Exact match
                if value != condition:
                    return False

        return True

    def save(self, path: str):
        """
        Save the database to disk.

        Non-JSON-serializable metadata values (numpy scalars, datetimes, etc.)
        are coerced to strings via json's ``default=str`` so a single odd
        metadata field can't poison a long ingest. Store JSON primitives if
        you want exact round-trips.

        Args:
            path: Directory path to save to
        """
        os.makedirs(path, exist_ok=True)

        faiss.write_index(self.index, os.path.join(path, 'index.faiss'))

        with open(os.path.join(path, 'metadata.json'), 'w') as f:
            json.dump({
                'metadata': self.metadata,
                'texts': self.texts,
                'next_id': self.next_id,
                'dimension': self.dimension,
                'model_name': self.model_name,
                'index_type': self.index_type,
                'trained': self._trained,
                'deleted': sorted(self._deleted),
            }, f, default=str)

    @classmethod
    def load(cls, path: str, model_name: Optional[str] = None) -> 'TextSearchDB':
        """
        Load database from disk.

        Args:
            path: Directory path to load from
            model_name: Model name (uses saved model if None)

        Returns:
            TextSearchDB instance
        """
        # Load metadata
        with open(os.path.join(path, 'metadata.json'), 'r') as f:
            data = json.load(f)

        # Use saved model_name if not provided
        if model_name is None:
            model_name = data.get('model_name', 'all-MiniLM-L6-v2')

        # Get index type and training status
        index_type = data.get('index_type', 'flat')
        trained = data.get('trained', True)

        # Create instance
        db = cls(model_name=model_name, dimension=data['dimension'], index_type=index_type)
        db._trained = trained

        # Load FAISS index
        db.index = faiss.read_index(os.path.join(path, 'index.faiss'))

        # Load data (convert string keys back to ints)
        db.metadata = {int(k): v for k, v in data['metadata'].items()}
        db.texts = {int(k): v for k, v in data['texts'].items()}
        db.next_id = data['next_id']
        db._deleted = set(int(x) for x in data.get('deleted', []))

        return db

    def get_document(self, doc_id: int) -> Optional[Dict[str, Any]]:
        """
        Get a document by ID.

        Args:
            doc_id: Document ID

        Returns:
            Document dict or None if not found
        """
        if doc_id in self.texts:
            return {
                'id': doc_id,
                'text': self.texts[doc_id],
                'metadata': self.metadata[doc_id]
            }
        return None

    def delete_document(self, doc_id: int) -> bool:
        """
        Tombstone a document. The vector stays in the FAISS index, but
        the id is added to ``self._deleted`` so search() filters it out
        and the text/metadata are removed.

        For physical compaction, rebuild the index from the remaining
        texts.

        Args:
            doc_id: Document ID

        Returns:
            True if tombstoned, False if not found
        """
        if doc_id in self.texts:
            del self.texts[doc_id]
            del self.metadata[doc_id]
            self._deleted.add(doc_id)
            return True
        return False

    def __len__(self) -> int:
        """Return number of documents."""
        return len(self.texts)