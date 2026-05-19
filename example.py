#!/usr/bin/env python3
"""
Example usage of the TextSearchDB for text search with sentence embeddings.
"""

from faiss_db import TextSearchDB
import time

def main():
    print("=== FAISS Text Search Database Example ===\n")

    # Initialize database
    print("Initializing database with sentence-transformers model...")
    db = TextSearchDB(model_name='all-MiniLM-L6-v2')
    print(f"Model dimension: {db.dimension}")

    # Sample documents
    documents = [
        {
            'text': "Python is a high-level programming language known for its simplicity and readability.",
            'metadata': {'category': 'programming', 'language': 'python', 'difficulty': 'beginner'}
        },
        {
            'text': "Machine learning is a subset of artificial intelligence that enables computers to learn without being explicitly programmed.",
            'metadata': {'category': 'AI', 'topic': 'machine learning', 'difficulty': 'intermediate'}
        },
        {
            'text': "FAISS is a library for efficient similarity search and clustering of dense vectors.",
            'metadata': {'category': 'tools', 'library': 'faiss', 'difficulty': 'advanced'}
        },
        {
            'text': "Natural language processing combines computational linguistics with statistical modeling.",
            'metadata': {'category': 'AI', 'topic': 'NLP', 'difficulty': 'intermediate'}
        },
        {
            'text': "Data science involves extracting insights from structured and unstructured data.",
            'metadata': {'category': 'data', 'topic': 'data science', 'difficulty': 'intermediate'}
        }
    ]

    # Add documents individually
    print("\nAdding documents individually...")
    for doc in documents:
        doc_id = db.add_document(doc['text'], doc['metadata'])
        print(f"Added document {doc_id}: {doc['text'][:50]}...")

    print(f"\nDatabase now contains {len(db)} documents.")

    # Test search
    queries = [
        "programming languages",
        "artificial intelligence",
        "vector search",
        "data analysis"
    ]

    print("\n=== Search Results ===")
    for query in queries:
        print(f"\nQuery: '{query}'")
        start_time = time.time()
        results = db.search(query, k=3)
        search_time = time.time() - start_time

        for i, result in enumerate(results, 1):
            print(f"{i}. (Distance: {result['distance']:.3f}) {result['text'][:60]}...")
            print(f"   Category: {result['metadata'].get('category', 'N/A')}")

        print(".3f")

    # Demonstrate batch processing
    print("\n=== Batch Processing Example ===")
    batch_texts = [
        "Web development uses HTML, CSS, and JavaScript to create websites.",
        "Database management systems store and retrieve data efficiently.",
        "Cloud computing provides on-demand computing resources over the internet."
    ]
    batch_metadata = [
        {'category': 'web', 'topic': 'web development'},
        {'category': 'database', 'topic': 'DBMS'},
        {'category': 'cloud', 'topic': 'cloud computing'}
    ]

    print("Adding documents in batch...")
    batch_ids = db.add_documents_batch(batch_texts, batch_metadata)
    print(f"Added documents with IDs: {batch_ids}")
    print(f"Total documents: {len(db)}")

    # Save database
    print("\nSaving database...")
    db.save('./db_storage')
    print("Database saved to './db_storage'")

    # Load database
    print("\nLoading database from disk...")
    loaded_db = TextSearchDB.load('./db_storage')
    print(f"Loaded database with {len(loaded_db)} documents")

    # Test loaded database
    test_query = "internet technologies"
    results = loaded_db.search(test_query, k=2)
    print(f"\nSearch in loaded DB for '{test_query}':")
    for result in results:
        print(f"- {result['text'][:50]}... (dist: {result['distance']:.3f})")

    # Demonstrate metadata filtering
    print("\n=== Metadata Filtering Examples ===")

    # Filter by category
    print("\nFiltering by category 'programming':")
    filtered_results = db.search_with_filter("language", {'category': 'programming'}, k=3)
    for result in filtered_results:
        print(f"- {result['text'][:40]}... | Category: {result['metadata']['category']}")

    # Filter by difficulty level
    print("\nFiltering by difficulty 'beginner':")
    filtered_results = db.search_with_filter("tutorial", {'difficulty': 'beginner'}, k=3)
    for result in filtered_results:
        print(f"- {result['text'][:40]}... | Difficulty: {result['metadata']['difficulty']}")

    # Filter by multiple criteria
    print("\nFiltering by category 'AI' AND difficulty 'intermediate':")
    filtered_results = db.search_with_filter("learning", {
        'category': 'AI',
        'difficulty': 'intermediate'
    }, k=3)
    for result in filtered_results:
        print(f"- {result['text'][:40]}... | Category: {result['metadata']['category']}, Difficulty: {result['metadata']['difficulty']}")

    # Filter using range (if we had numeric metadata)
    print("\n=== Advanced Filtering Examples ===")

    # Add documents with numeric metadata for range filtering
    db.add_document(
        "Modern web development guide",
        metadata={'category': 'web', 'year': 2023, 'rating': 4.5}
    )
    db.add_document(
        "Legacy system documentation",
        metadata={'category': 'web', 'year': 2018, 'rating': 3.2}
    )

    # Filter by year range
    print("\nFiltering by year range (2020-2024):")
    filtered_results = db.search_with_filter("web", {'year': {'$gte': 2020, '$lte': 2024}}, k=3)
    for result in filtered_results:
        print(f"- {result['text'][:40]}... | Year: {result['metadata']['year']}")

    # Filter by rating using custom function
    print("\nFiltering by high rating (>= 4.0):")
    filtered_results = db.search_with_filter("guide", {'rating': lambda x: x >= 4.0}, k=3)
    for result in filtered_results:
        print(f"- {result['text'][:40]}... | Rating: {result['metadata']['rating']}")

    print("\n=== Example completed successfully! ===")

if __name__ == "__main__":
    main()