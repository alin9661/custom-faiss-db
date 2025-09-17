# Custom FAISS Text Search Database

A Python library for efficient text search using FAISS (Facebook AI Similarity Search) and sentence embeddings. This database enables fast similarity search across large collections of text documents using state-of-the-art sentence transformers.

## Features

- 🚀 **Fast Similarity Search**: Powered by FAISS for sub-millisecond search on large datasets
- 🧠 **Sentence Embeddings**: Uses SentenceTransformers for high-quality text representations
- 📊 **Metadata Support**: Store and retrieve custom metadata with each document
- 💾 **Persistence**: Save and load databases to/from disk
- ⚡ **Batch Processing**: Efficient bulk document addition
- 🧪 **Well Tested**: Comprehensive unit test suite
- 📚 **Easy to Use**: Simple API with sensible defaults

## Installation

### Prerequisites
- Python 3.8+
- UV package manager (recommended)

### Install with UV
```bash
# Clone the repository
git clone <repository-url>
cd custom-faiss

# Install dependencies
uv sync
```

### Manual Installation
```bash
# Install dependencies
pip install faiss-cpu numpy pandas sentence-transformers matplotlib
```

## Quick Start

```python
from faiss_db import TextSearchDB

# Initialize database
db = TextSearchDB(model_name='all-MiniLM-L6-v2')

# Add documents
doc_id = db.add_document(
    "Python is a high-level programming language.",
    metadata={'category': 'programming', 'language': 'python'}
)

# Search for similar content
results = db.search("programming languages", k=5)

for result in results:
    print(f"Text: {result['text']}")
    print(f"Distance: {result['distance']:.3f}")
    print(f"Category: {result['metadata']['category']}")
```

## API Documentation

### TextSearchDB Class

#### Initialization
```python
TextSearchDB(model_name='all-MiniLM-L6-v2', dimension=None)
```

**Parameters:**
- `model_name` (str): Sentence transformer model name (default: 'all-MiniLM-L6-v2')
- `dimension` (int, optional): Embedding dimension (auto-detected if None)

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

**Returns:** True if deleted, False if not found

**Note:** FAISS doesn't support true deletion; this removes from metadata only.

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

## Model Recommendations

| Model | Dimensions | Use Case | Speed | Quality |
|-------|------------|----------|-------|---------|
| all-MiniLM-L6-v2 | 384 | General purpose | Fast | Good |
| all-MiniLM-L12-v2 | 384 | General purpose | Medium | Better |
| all-mpnet-base-v2 | 768 | High quality | Slow | Best |
| paraphrase-MiniLM-L6-v2 | 384 | Paraphrase detection | Fast | Good |

## Performance Tips

1. **Batch Operations**: Use `add_documents_batch()` for bulk insertions
2. **Model Selection**: Choose model based on speed vs quality trade-off
3. **Index Optimization**: For very large datasets (>1M), consider IVF indexing
4. **Memory Management**: Monitor memory usage with large models
5. **Persistence**: Save periodically during long operations

## Testing

Run the test suite:
```bash
uv run pytest test_faiss_db.py -v
```

Run with coverage:
```bash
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

- Python 3.8+
- FAISS
- NumPy
- Pandas
- SentenceTransformers
- Matplotlib (for visualization)

## License

MIT License - see LICENSE file for details.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Ensure all tests pass
5. Submit a pull request

## Support

For issues and questions:
- Check the test suite for usage examples
- Review the API documentation above
- Open an issue on GitHub

## Changelog

### v0.1.0
- Initial release
- Basic text search functionality
- Metadata support
- Persistence layer
- Batch processing
- Comprehensive test suite