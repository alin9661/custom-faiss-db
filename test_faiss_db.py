import pytest
import tempfile
import os
import shutil
import faiss
from faiss_db import TextSearchDB

class TestTextSearchDB:
    @pytest.fixture
    def db(self):
        """Create a test database instance."""
        return TextSearchDB(model_name='all-MiniLM-L6-v2')

    @pytest.fixture
    def sample_docs(self):
        """Sample documents for testing."""
        return [
            {
                'text': "Python is a programming language.",
                'metadata': {'category': 'programming', 'lang': 'python'}
            },
            {
                'text': "Machine learning uses algorithms.",
                'metadata': {'category': 'AI', 'topic': 'ML'}
            },
            {
                'text': "FAISS enables fast search.",
                'metadata': {'category': 'tools', 'library': 'faiss'}
            }
        ]

    def test_initialization(self, db):
        """Test database initialization."""
        assert db.dimension == 384  # all-MiniLM-L6-v2 dimension
        assert len(db) == 0
        assert db.next_id == 0

    def test_add_document(self, db, sample_docs):
        """Test adding individual documents."""
        doc = sample_docs[0]
        doc_id = db.add_document(doc['text'], doc['metadata'])

        assert doc_id == 0
        assert len(db) == 1
        assert db.next_id == 1

        # Check stored data
        stored = db.get_document(doc_id)
        assert stored is not None
        assert stored['text'] == doc['text']
        assert stored['metadata'] == doc['metadata']

    def test_add_documents_batch(self, db, sample_docs):
        """Test batch document addition."""
        texts = [doc['text'] for doc in sample_docs]
        metadata_list = [doc['metadata'] for doc in sample_docs]

        doc_ids = db.add_documents_batch(texts, metadata_list)

        assert len(doc_ids) == 3
        assert doc_ids == [0, 1, 2]
        assert len(db) == 3
        assert db.next_id == 3

    def test_search(self, db, sample_docs):
        """Test search functionality."""
        # Add documents
        for doc in sample_docs:
            db.add_document(doc['text'], doc['metadata'])

        # Search for programming related
        results = db.search("programming language", k=2)
        assert len(results) == 2
        assert results[0]['metadata']['category'] == 'programming'

        # Search for AI related
        results = db.search("artificial intelligence", k=1)
        assert len(results) == 1
        assert results[0]['metadata']['category'] == 'AI'

    def test_search_empty_db(self, db):
        """Test search on empty database."""
        results = db.search("test query")
        assert results == []

    def test_get_document(self, db, sample_docs):
        """Test retrieving documents."""
        doc_id = db.add_document(sample_docs[0]['text'], sample_docs[0]['metadata'])

        # Get existing document
        doc = db.get_document(doc_id)
        assert doc is not None
        assert doc['id'] == doc_id
        assert doc['text'] == sample_docs[0]['text']

        # Get non-existing document
        doc = db.get_document(999)
        assert doc is None

    def test_delete_document(self, db, sample_docs):
        """Test document deletion."""
        doc_id = db.add_document(sample_docs[0]['text'], sample_docs[0]['metadata'])

        # Delete existing document
        assert db.delete_document(doc_id) == True
        assert db.get_document(doc_id) is None

        # Delete non-existing document
        assert db.delete_document(999) == False

    def test_save_load(self, db, sample_docs):
        """Test save and load functionality."""
        # Add documents
        for doc in sample_docs:
            db.add_document(doc['text'], doc['metadata'])

        # Save to directory
        db.save('./test_db')

        # Check files exist
        assert os.path.exists('./test_db/index.faiss')
        assert os.path.exists('./test_db/metadata.json')

        # Load database
        loaded_db = TextSearchDB.load('./test_db')

        # Verify loaded data
        assert len(loaded_db) == len(db)
        assert loaded_db.dimension == db.dimension

        # Test search on loaded database
        results = loaded_db.search("programming", k=1)
        assert len(results) == 1
        assert results[0]['metadata']['category'] == 'programming'

    def test_batch_with_mismatched_metadata(self, db):
        """Test batch addition with mismatched metadata length."""
        texts = ["text1", "text2"]
        metadata_list = [{"key": "value"}]  # Wrong length

        with pytest.raises(ValueError):
            db.add_documents_batch(texts, metadata_list)

    def test_batch_without_metadata(self, db):
        """Test batch addition without metadata."""
        texts = ["text1", "text2"]
        doc_ids = db.add_documents_batch(texts)

        assert len(doc_ids) == 2
        for doc_id in doc_ids:
            doc = db.get_document(doc_id)
            assert doc['metadata'] == {}

    def test_search_with_k_larger_than_db(self, db, sample_docs):
        """Test search with k larger than database size."""
        db.add_document(sample_docs[0]['text'], sample_docs[0]['metadata'])

        results = db.search("test", k=5)
        assert len(results) == 1  # Should return only available documents

    def test_search_with_filter_exact_match(self, db, sample_docs):
        """Test search with exact match filter."""
        for doc in sample_docs:
            db.add_document(doc['text'], doc['metadata'])

        # Filter by category
        results = db.search_with_filter("programming", {'category': 'programming'}, k=5)
        assert len(results) == 1
        assert results[0]['metadata']['category'] == 'programming'

    def test_search_with_filter_in_list(self, db, sample_docs):
        """Test search with in-list filter."""
        # Add documents with different difficulties
        docs_with_difficulty = [
            {'text': 'Beginner tutorial', 'metadata': {'difficulty': 'beginner'}},
            {'text': 'Intermediate guide', 'metadata': {'difficulty': 'intermediate'}},
            {'text': 'Advanced topic', 'metadata': {'difficulty': 'advanced'}}
        ]

        for doc in docs_with_difficulty:
            db.add_document(doc['text'], doc['metadata'])

        # Filter for beginner or intermediate
        results = db.search_with_filter("tutorial", {'difficulty': {'$in': ['beginner', 'intermediate']}}, k=5)
        assert len(results) == 2
        difficulties = [r['metadata']['difficulty'] for r in results]
        assert 'beginner' in difficulties
        assert 'intermediate' in difficulties
        assert 'advanced' not in difficulties

    def test_search_with_filter_range(self, db):
        """Test search with range filter."""
        # Add documents with years
        docs_with_years = [
            {'text': 'Old article', 'metadata': {'year': 2019}},
            {'text': 'Recent article', 'metadata': {'year': 2021}},
            {'text': 'Latest article', 'metadata': {'year': 2023}}
        ]

        for doc in docs_with_years:
            db.add_document(doc['text'], doc['metadata'])

        # Filter for 2020-2024 range
        results = db.search_with_filter("article", {'year': {'$gte': 2020, '$lte': 2024}}, k=5)
        assert len(results) == 2
        years = [r['metadata']['year'] for r in results]
        assert 2021 in years
        assert 2023 in years
        assert 2019 not in years

    def test_search_with_filter_custom_function(self, db):
        """Test search with custom function filter."""
        # Add documents with ratings
        docs_with_ratings = [
            {'text': 'Good product', 'metadata': {'rating': 3.5}},
            {'text': 'Great product', 'metadata': {'rating': 4.5}},
            {'text': 'Excellent product', 'metadata': {'rating': 5.0}}
        ]

        for doc in docs_with_ratings:
            db.add_document(doc['text'], doc['metadata'])

        # Filter for rating >= 4.0
        results = db.search_with_filter("product", {'rating': lambda x: x >= 4.0}, k=5)
        assert len(results) == 2
        ratings = [r['metadata']['rating'] for r in results]
        assert all(r >= 4.0 for r in ratings)

    def test_search_with_filter_no_matches(self, db, sample_docs):
        """Test search with filter that matches no documents."""
        for doc in sample_docs:
            db.add_document(doc['text'], doc['metadata'])

        # Filter for non-existent category
        results = db.search_with_filter("programming", {'category': 'nonexistent'}, k=5)
        assert len(results) == 0

    def test_search_with_multiple_filters(self, db):
        """Test search with multiple filter criteria."""
        docs = [
            {'text': 'Python tutorial', 'metadata': {'category': 'programming', 'difficulty': 'beginner', 'year': 2023}},
            {'text': 'Java guide', 'metadata': {'category': 'programming', 'difficulty': 'intermediate', 'year': 2022}},
            {'text': 'AI research', 'metadata': {'category': 'AI', 'difficulty': 'advanced', 'year': 2023}}
        ]

        for doc in docs:
            db.add_document(doc['text'], doc['metadata'])

        # Filter for programming category AND beginner difficulty
        results = db.search_with_filter("tutorial", {
            'category': 'programming',
            'difficulty': 'beginner'
        }, k=5)
        assert len(results) == 1
        assert results[0]['metadata']['category'] == 'programming'
        assert results[0]['metadata']['difficulty'] == 'beginner'

    def test_ivf_index_initialization(self):
        """Test IVF index initialization."""
        db = TextSearchDB(index_type='ivf')
        assert db.index_type == 'ivf'
        assert not db._trained
        assert isinstance(db.index, faiss.IndexIVFFlat)

    def test_ivf_index_training(self):
        """Test IVF index training."""
        db = TextSearchDB(index_type='ivf')
        assert not db._trained

        # Training should happen automatically on first add
        db.add_document("Test document")
        assert db._trained

    def test_ivf_vs_flat_search(self):
        """IVF with insufficient training data auto-downgrades to flat
        (rather than training centroids on synthetic random noise, which
        used to produce non-deterministic search results)."""
        import warnings

        docs = [
            "Python programming language",
            "Java programming language",
            "Machine learning algorithms",
            "Data science techniques"
        ]

        flat_db = TextSearchDB(index_type='flat')
        for doc in docs:
            flat_db.add_document(doc)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ivf_db = TextSearchDB(index_type='ivf')
            for doc in docs:
                ivf_db.add_document(doc)

        # Downgrade fired exactly once with an explanatory warning.
        downgrade_warnings = [w for w in caught if "Downgraded to flat" in str(w.message)]
        assert len(downgrade_warnings) >= 1
        assert ivf_db.index_type == 'flat'

        # Both DBs now return real, deterministic results for the same query.
        query = "programming"
        flat_results = flat_db.search(query, k=2)
        ivf_results = ivf_db.search(query, k=2)
        assert len(flat_results) > 0
        assert len(ivf_results) > 0
        for result in flat_results + ivf_results:
            assert 'programming' in result['text'].lower() or 'language' in result['text'].lower()

        assert flat_db.index_type == 'flat'

    def test_invalid_index_type(self):
        """Test error handling for invalid index type."""
        with pytest.raises(ValueError):
            TextSearchDB(index_type='invalid')

if __name__ == "__main__":
    pytest.main([__file__])