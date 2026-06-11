# Custom FAISS Text Search Database

A Python library for semantic text search built on FAISS (Facebook AI Similarity Search) and sentence embeddings. It provides exact (flat) and approximate (IVF) similarity search over collections of text documents, with metadata filtering, persistence, and a LangChain integration layer for hybrid retrieval and RAG.

## ✨ Key Features

- 🚀 **Two Index Types**: Exact search (`flat`, 100% recall) and approximate search (`ivf`) — see [Index Types](#index-types) for the IVF training floor
- 🧠 **Sentence Embeddings**: Powered by SentenceTransformers (`all-MiniLM-L6-v2` by default, 384-dim)
- 🎯 **Metadata Filtering**: MongoDB-style DSL — exact match, `$in`, `$gte`/`$lte` ranges, and custom callables
- 💾 **Persistence**: Save/load to disk, including soft-delete tombstones
- ⚡ **Batch Processing**: Efficient bulk document insertion
- 🗑️ **Soft Deletes**: Tombstone-based deletion that survives save/load (see [delete_document](#delete_documentdoc_id))
- 🔗 **LangChain Integration**: `VectorStore` adapter, hybrid semantic+BM25 retrieval with cross-encoder rerank, and a Cerebras-backed RAG chain (see [LangChain Integration](#langchain-integration))
- 🧪 **Tested**: 52 tests across the core DB and LangChain suites, run in CI on every push

## Installation

### Prerequisites
- Python 3.13+ (pinned via `requires-python = ">=3.13"` in `pyproject.toml`)
- [uv](https://docs.astral.sh/uv/) package manager (recommended)

### Install with uv
```bash
# Clone the repository
git clone <repository-url>
cd custom-faiss

# Install all dependencies (core + LangChain integration)
uv sync
```

### Manual Installation
```bash
# Core text-search engine
pip install faiss-cpu numpy pandas sentence-transformers matplotlib

# Additional dependencies for the LangChain integration layer
pip install langchain langchain-core langchain-community \
            langchain-text-splitters langchain-cerebras rank-bm25
```

## Quick Start

### Basic Usage
```python
from faiss_db import TextSearchDB

# Initialize database
db = TextSearchDB()

# Add documents
db.add_document("Python is a programming language", {'category': 'tech'})
db.add_document("Machine learning is AI", {'category': 'AI'})

# Search
results = db.search("artificial intelligence", k=3)
print(results[0]['text'])  # "Machine learning is AI"
```

### Advanced Usage with Filtering
```python
# Add documents with rich metadata
db.add_documents_batch([
    "Web development tutorial",
    "Data science guide",
    "Mobile app development"
], [
    {'category': 'web', 'difficulty': 'beginner', 'year': 2023},
    {'category': 'data', 'difficulty': 'intermediate', 'year': 2023},
    {'category': 'mobile', 'difficulty': 'advanced', 'year': 2024}
])

# Search with metadata filtering
results = db.search_with_filter(
    "development tutorial",
    {'difficulty': {'$in': ['beginner', 'intermediate']}}
)

# Save and load
db.save('./my_search_db')
db = TextSearchDB.load('./my_search_db')
```

### Performance-Optimized Search
```python
# For speed (approximate search)
fast_db = TextSearchDB(index_type='ivf')

# For accuracy (exact search)
accurate_db = TextSearchDB(index_type='flat')
```

## API Documentation

### TextSearchDB Class

#### Initialization
```python
TextSearchDB(model_name='all-MiniLM-L6-v2', dimension=None, index_type='flat')
```

**Parameters:**
- `model_name` (str): Sentence transformer model name (default: `'all-MiniLM-L6-v2'`)
- `dimension` (int, optional): Embedding dimension (auto-detected from the model if `None`)
- `index_type` (str): `'flat'` (exact, default) or `'ivf'` (approximate). Note: an `'ivf'` index
  automatically downgrades to `'flat'` (with a `RuntimeWarning`) until the corpus reaches the
  training floor — see [Index Types](#index-types).

#### Methods

##### add_document(text, metadata=None)
Add a single document to the database.

**Parameters:**
- `text` (str): The document text
- `metadata` (dict, optional): Custom metadata dictionary

**Returns:** Document ID (int)

**Example:**
```python
doc_id = db.add_document(
    "Machine learning is fascinating.",
    metadata={'topic': 'AI', 'difficulty': 'intermediate'}
)
```

##### add_documents_batch(texts, metadata_list=None)
Add multiple documents efficiently in batch.

**Parameters:**
- `texts` (List[str]): List of document texts
- `metadata_list` (List[dict], optional): List of metadata dictionaries

**Returns:** List of document IDs

**Example:**
```python
texts = ["Document 1", "Document 2", "Document 3"]
metadata = [
    {'category': 'A'},
    {'category': 'B'},
    {'category': 'C'}
]
ids = db.add_documents_batch(texts, metadata)
```

##### search(query, k=5)
Search for documents similar to the query.

**Parameters:**
- `query` (str): Search query
- `k` (int): Number of results to return (default: 5)

**Returns:** List of result dictionaries with keys:
- `id`: Document ID
- `text`: Document text
- `metadata`: Document metadata
- `distance`: Similarity distance (lower is more similar)

**Example:**
```python
results = db.search("artificial intelligence", k=3)
for result in results:
    print(f"ID: {result['id']}, Distance: {result['distance']:.3f}")
```

##### search_with_filter(query, filter_criteria, k=5)
Search for documents similar to the query with metadata filtering.

**Parameters:**
- `query` (str): Search query
- `filter_criteria` (dict): Filter conditions supporting:
  - Exact match: `{'field': 'value'}`
  - In list: `{'field': {'$in': ['value1', 'value2']}}`
  - Range: `{'field': {'$gte': min_val, '$lte': max_val}}`
  - Custom function: `{'field': lambda x: x > 5}`
- `k` (int): Number of results to return (default: 5)

**Returns:** List of filtered result dictionaries

**Examples:**
```python
# Exact match
results = db.search_with_filter("python", {'category': 'programming'})

# In list
results = db.search_with_filter("AI", {'difficulty': {'$in': ['beginner', 'intermediate']}})

# Range
results = db.search_with_filter("data", {'year': {'$gte': 2020, '$lte': 2024}})

# Custom function
results = db.search_with_filter("tech", {'rating': lambda x: x >= 4.0})

# Multiple criteria
results = db.search_with_filter("tutorial", {
    'category': 'programming',
    'difficulty': 'beginner'
})
```

##### get_document(doc_id)
Retrieve a document by ID.

**Parameters:**
- `doc_id` (int): Document ID

**Returns:** Document dictionary or None if not found

**Example:**
```python
doc = db.get_document(0)
if doc:
    print(f"Text: {doc['text']}")
    print(f"Metadata: {doc['metadata']}")
```

##### delete_document(doc_id)
Delete a document by ID.

**Parameters:**
- `doc_id` (int): Document ID

**Returns:** `True` if tombstoned, `False` if the id was not found

**Note:** FAISS indexes are append-only, so deletion is implemented as a **tombstone**. The
text and metadata are removed and the id is added to an internal `_deleted` set; the underlying
vector stays in the index but is filtered out of results. `search()` over-fetches by the number
of tombstones so callers still receive `k` live results. Tombstones are persisted by `save()`
and restored by `load()`, so deletes survive a round-trip to disk. (Space is only reclaimed by
rebuilding the index from the surviving documents.)

##### save(path)
Save the database to disk.

**Parameters:**
- `path` (str): Directory path to save to

**Example:**
```python
db.save('./my_database')
```

##### load(path, model_name=None)
Load database from disk (class method).

**Parameters:**
- `path` (str): Directory path to load from
- `model_name` (str, optional): Model name override

**Returns:** TextSearchDB instance

**Example:**
```python
db = TextSearchDB.load('./my_database')
```

##### __len__()
Get number of documents in database.

**Returns:** Number of documents (int)

**Example:**
```python
print(f"Database contains {len(db)} documents")
```

## Advanced Usage

### Custom Sentence Transformer Models

```python
# Use a different model
db = TextSearchDB(model_name='all-mpnet-base-v2')  # 768 dimensions

# Or use a local model
db = TextSearchDB(model_name='./path/to/model')
```

### Working with Large Datasets

```python
# Process documents in chunks
chunk_size = 1000
for i in range(0, len(all_texts), chunk_size):
    chunk_texts = all_texts[i:i+chunk_size]
    chunk_metadata = all_metadata[i:i+chunk_size]
    db.add_documents_batch(chunk_texts, chunk_metadata)
```

### Metadata Filtering

```python
# Add documents with rich metadata
db.add_document(
    "Web development tutorial",
    metadata={
        'category': 'programming',
        'topic': 'web',
        'difficulty': 'beginner',
        'tags': ['html', 'css', 'javascript'],
        'date': '2024-01-15'
    }
)

# Search and filter results
results = db.search("web development")
filtered = [r for r in results if r['metadata']['difficulty'] == 'beginner']
```

### Persistence Best Practices

```python
# Save regularly during bulk operations
for batch in batches:
    db.add_documents_batch(batch['texts'], batch['metadata'])
    if len(db) % 10000 == 0:  # Save every 10k documents
        db.save('./backup')

# Final save
db.save('./final_database')
```

## LangChain Integration

The `langchain_integration` package wraps `TextSearchDB` so it plugs into LangChain chains,
retrievers, and agents. The core DB (`faiss_db.py`) is unchanged — these are thin adapters.
Runnable end-to-end demos live in `examples/langchain_hybrid.py` and `examples/langchain_rag.py`.

### VectorStore adapter

Wrap a `TextSearchDB` as a LangChain [`VectorStore`](https://python.langchain.com/docs/concepts/vectorstores/):

```python
from faiss_db import TextSearchDB
from langchain_integration import TextSearchDBVectorStore

db = TextSearchDB()
vs = TextSearchDBVectorStore(db)            # or: TextSearchDBVectorStore.from_db(db)
vs.add_texts(["Python is a programming language.", "FAISS does similarity search."])

docs = vs.similarity_search("vector search", k=2)
scored = vs.similarity_search_with_score("vector search", k=2)  # score = 1 / (1 + L2 distance), in (0, 1]
```

`TextSearchDBVectorStore.from_texts(texts, ...)` builds a fresh store in one call, and a
`TextSearchDBEmbeddings` shim is exported for retrievers that re-embed queries (MMR, MultiQuery).

### Hybrid retrieval (semantic + BM25, with optional rerank)

Combine dense semantic search with lexical BM25, then optionally re-rank with a cross-encoder
for precision — this is what recovers a rare keyword (e.g. a proper noun) that the bi-encoder
alone would miss:

```python
from langchain_integration.hybrid import build_hybrid_retriever, build_reranked_retriever

hybrid = build_hybrid_retriever(vs, weights=(0.6, 0.4), k=4)   # 0.6 semantic + 0.4 BM25
docs = hybrid.invoke("What is Quibblesort?")

reranked = build_reranked_retriever(hybrid, top_n=4)           # cross-encoder/ms-marco-MiniLM-L-6-v2
docs = reranked.invoke("What is Quibblesort?")
```

> **Caveat:** the BM25 half is built from a one-shot snapshot of the store's documents at
> `build_hybrid_retriever` time. Documents added afterward won't appear in BM25 until you rebuild
> the retriever (tombstoned documents are correctly excluded from the snapshot).

### RAG over documents (Cerebras)

Build a knowledge base from files/URLs and answer questions with a Cerebras-backed LLM:

```python
from langchain_integration import TextSearchDBVectorStore
from langchain_integration.rag import build_kb_from_files, build_rag_chain

# Requires CEREBRAS_API_KEY in the environment (https://cloud.cerebras.ai)
vs = build_kb_from_files(["docs/intro.md", "https://example.com/page"])  # chunks + indexes
chain = build_rag_chain(vs, k=4)                                          # ChatCerebras + retrieval chain

result = chain.invoke({"input": "What does FAISS do?"})
print(result["answer"])      # grounded answer
print(result["context"])     # retrieved source Documents
```

> 🔒 **Security:** `build_kb_from_files` (and the underlying `_load_one`) treat `paths` as
> **trusted input**. Passing user-controlled paths/URLs enables SSRF (e.g. reaching cloud
> metadata endpoints via `WebBaseLoader`) and arbitrary local file reads. If you expose this
> behind a service, validate and sandbox inputs at that boundary.

## Index Types

The database supports two FAISS index types for different performance requirements:

### Flat Index (Exact Search)
- **Type**: `'flat'` (default)
- **Accuracy**: 100% (exact nearest neighbors)
- **Speed**: Slower for large datasets
- **Use Case**: Maximum accuracy, smaller datasets (< 100K documents)

### IVF Index (Approximate Search)
- **Type**: `'ivf'`
- **Accuracy**: approximate nearest neighbors (recall < 100%, tunable via `nprobe`)
- **Speed**: faster than flat at scale, because it searches only a subset of cells
- **Use Case**: large datasets where exact search is too slow

> ⚠️ **IVF training floor.** An IVF index must train its cell centroids on real embeddings
> before it is meaningful. This library refuses to train on synthetic noise: until the corpus
> holds at least **`max(39 * nlist, 256)` embeddings — 3,900 with the default `nlist=100`** — an
> `'ivf'` index **automatically downgrades to a flat index** and emits a `RuntimeWarning`. In
> other words, for corpora under ~3.9k documents you get exact (flat) behavior regardless of the
> `index_type` you request. IVF only diverges from flat once you cross that floor.

```python
# Exact search (default)
db = TextSearchDB(index_type='flat')

# Approximate search — behaves as flat until the corpus passes the ~3,900-embedding
# training floor, then trains IVF centroids and switches to approximate search.
db = TextSearchDB(index_type='ivf')
```

## Model Recommendations

| Model | Dimensions | Use Case | Speed | Quality |
|-------|------------|----------|-------|---------|
| all-MiniLM-L6-v2 | 384 | General purpose | Fast | Good |
| all-MiniLM-L12-v2 | 384 | General purpose | Medium | Better |
| all-mpnet-base-v2 | 768 | High quality | Slow | Best |
| paraphrase-MiniLM-L6-v2 | 384 | Paraphrase detection | Fast | Good |

## Performance

Actual numbers depend heavily on your hardware, embedding model, corpus size, and `nlist`/
`nprobe` settings, so this README does not ship fixed benchmark figures — measure on your own
data. The general FAISS trade-off holds: a **flat** index gives exact results at a cost that
grows linearly with corpus size, while an **IVF** index trades a small amount of recall for
sub-linear search once it is trained on enough real embeddings.

### Benchmarking your setup

> **Heads up:** `benchmark.py` ships with dataset sizes (100–2,000 documents) that are *below*
> the ~3,900-embedding IVF [training floor](#index-types). At those sizes the `'ivf'` path
> downgrades to flat, so the script effectively compares flat against flat. To see a real
> flat-vs-IVF difference, raise the corpus sizes well above 3,900 before drawing conclusions.

```bash
# Run the benchmark script (see the note above about corpus sizes)
uv run python benchmark.py

# Run the full test suite
uv run pytest test_faiss_db.py tests/ -v
```

## Performance Tips

1. **Batch Operations**: Use `add_documents_batch()` for bulk insertions
2. **Model Selection**: Choose model based on speed vs quality trade-off
3. **Index Optimization**: For very large datasets (>1M), consider IVF indexing
4. **Memory Management**: Monitor memory usage with large models
5. **Persistence**: Save periodically during long operations

## Testing

The suite has **52 tests** — 21 for the core DB plus 31 for the LangChain layer
(20 adapter, 8 RAG loader, 3 hybrid). This is the same command CI runs on every push:

```bash
uv run pytest test_faiss_db.py tests/ -v
```

Run just the core DB tests, or with coverage:
```bash
uv run pytest test_faiss_db.py -v
uv run pytest test_faiss_db.py --cov=faiss_db --cov-report=html
```

## Examples

See `example.py` for a complete working example including:
- Database initialization
- Document addition
- Search operations
- Persistence
- Batch processing

## Requirements

**Core:**
- Python 3.13+
- faiss-cpu
- NumPy
- Pandas
- sentence-transformers
- Matplotlib (for the benchmark plots)

**LangChain integration layer:**
- langchain, langchain-core, langchain-community, langchain-text-splitters
- langchain-cerebras (RAG)
- rank-bm25 (hybrid retrieval)

See `pyproject.toml` for exact pinned versions; `uv sync` installs everything.

## License

MIT License - see LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## Use Cases & Applications

### Perfect For:
- **Document Search**: Find similar documents in large collections
- **Content Recommendation**: Semantic content discovery
- **Question Answering**: Find relevant passages for queries
- **Duplicate Detection**: Identify similar or duplicate content
- **Semantic Search**: Beyond keyword matching to meaning-based search
- **Research Databases**: Academic paper and research document search
- **Customer Support**: Find relevant help articles and documentation
- **E-commerce**: Product search and recommendation systems

### Example Applications:
```python
# Research Paper Search
papers_db = TextSearchDB(index_type='ivf')
papers_db.add_document(
    "Deep Learning for Natural Language Processing",
    metadata={'authors': ['Smith', 'Johnson'], 'year': 2023, 'field': 'NLP'}
)

# Search with filtering
results = papers_db.search_with_filter(
    "machine learning",
    {'year': {'$gte': 2020}, 'field': 'NLP'}
)

# E-commerce Product Search
products_db = TextSearchDB()
products_db.add_document(
    "Wireless Bluetooth Headphones with Noise Cancellation",
    metadata={'category': 'electronics', 'price': 199.99, 'rating': 4.5}
)

# Find products by category and price range
results = products_db.search_with_filter(
    "wireless headphones",
    {'category': 'electronics', 'price': {'$lte': 250}}
)
```

## Support

For issues and questions:
- Check the test suite for usage examples
- Review the API documentation above
- Run the benchmark script to test performance
- Open an issue on GitHub

## Changelog

### v0.3.0 (Latest)
- ✅ **LangChain Integration**: `VectorStore`/`Embeddings` adapters, hybrid semantic+BM25
  retrieval with cross-encoder rerank, and a Cerebras-backed RAG chain with a document loader pipeline
- ✅ **Tombstone Deletes**: soft deletion that keeps live result counts correct and survives save/load
- ✅ **Safer IVF Training**: refuses to train centroids on synthetic noise; auto-downgrades to
  flat (with a `RuntimeWarning`) below `max(39 * nlist, 256)` real embeddings
- ✅ **Robust Persistence**: `save()` tolerates non-JSON metadata values via `default=str`
- ✅ **Continuous Integration**: GitHub Actions runs the full 52-test suite on every push and PR
- ✅ **Documentation**: README brought in line with the shipped code (Python 3.13, accurate
  deletion/IVF semantics, LangChain layer documented)

### v0.2.0
- IVF index type selection (exact `flat` vs approximate `ivf`)
- Advanced metadata filtering: exact match, `$in`, `$gte`/`$lte` ranges, and custom callables
- Performance benchmarking script with visualization
- Test suite expanded to 21 core unit tests

### v0.1.0
- Initial release
- Basic text search functionality with Flat index
- Metadata support and storage
- Persistence layer with save/load
- Batch processing for efficiency
- Example scripts and documentation