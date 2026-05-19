#!/usr/bin/env python3
"""
Benchmarking script for FAISS Text Search Database.
Compares performance between exact (Flat) and approximate (IVF) search indexes.
"""

import time
import numpy as np
import matplotlib.pyplot as plt
from faiss_db import TextSearchDB
from typing import List, Dict, Any
import os

def generate_test_data(num_docs: int) -> List[Dict[str, Any]]:
    """Generate test documents with metadata."""
    categories = ['programming', 'AI', 'web', 'data', 'science']
    difficulties = ['beginner', 'intermediate', 'advanced']

    docs = []
    for i in range(num_docs):
        category = np.random.choice(categories)
        difficulty = np.random.choice(difficulties)
        year = np.random.randint(2018, 2024)

        # Generate realistic text based on category
        if category == 'programming':
            text = f"Learn {difficulty} programming concepts in Python"
        elif category == 'AI':
            text = f"Understanding {difficulty} machine learning algorithms"
        elif category == 'web':
            text = f"Modern {difficulty} web development techniques"
        elif category == 'data':
            text = f"{difficulty} data analysis and visualization methods"
        else:
            text = f"Advanced {difficulty} scientific computing approaches"

        docs.append({
            'text': text,
            'metadata': {
                'category': category,
                'difficulty': difficulty,
                'year': year,
                'id': i
            }
        })

    return docs

def benchmark_index(db: TextSearchDB, test_docs: List[Dict[str, Any]], queries: List[str], k: int = 5) -> Dict[str, Any]:
    """Benchmark search performance for an index."""
    print(f"Benchmarking {db.index_type.upper()} index with {len(test_docs)} documents...")

    # Measure indexing time
    start_time = time.time()
    for doc in test_docs:
        db.add_document(doc['text'], doc['metadata'])
    indexing_time = time.time() - start_time

    # Measure search time
    search_times = []
    results_counts = []

    for query in queries:
        start_time = time.time()
        results = db.search(query, k=k)
        search_time = time.time() - start_time
        search_times.append(search_time)
        results_counts.append(len(results))

    avg_search_time = np.mean(search_times)
    std_search_time = np.std(search_times)

    return {
        'indexing_time': indexing_time,
        'avg_search_time': avg_search_time,
        'std_search_time': std_search_time,
        'total_search_time': sum(search_times),
        'num_queries': len(queries),
        'index_type': db.index_type,
        'num_docs': len(test_docs)
    }

def benchmark_accuracy(flat_db: TextSearchDB, ivf_db: TextSearchDB, queries: List[str], k: int = 5) -> Dict[str, Any]:
    """Compare accuracy between flat and IVF indexes."""
    print("Comparing search accuracy...")

    accuracy_scores = []

    for query in queries:
        # Get results from both indexes
        flat_results = flat_db.search(query, k=k)
        ivf_results = ivf_db.search(query, k=k)

        # Calculate overlap (Jaccard similarity of top-k results)
        flat_texts = set(r['text'] for r in flat_results)
        ivf_texts = set(r['text'] for r in ivf_results)

        intersection = len(flat_texts & ivf_texts)
        union = len(flat_texts | ivf_texts)

        if union > 0:
            jaccard = intersection / union
        else:
            jaccard = 1.0  # Both empty

        accuracy_scores.append(jaccard)

    return {
        'avg_accuracy': np.mean(accuracy_scores),
        'std_accuracy': np.std(accuracy_scores),
        'min_accuracy': np.min(accuracy_scores),
        'max_accuracy': np.max(accuracy_scores)
    }

def run_benchmarks():
    """Run comprehensive benchmarks."""
    print("=== FAISS Text Search Database Benchmarks ===\n")

    # Test configurations
    dataset_sizes = [100, 500, 1000, 2000]
    queries = [
        "programming tutorial",
        "machine learning",
        "web development",
        "data science",
        "artificial intelligence",
        "python programming",
        "database design",
        "algorithm complexity"
    ]

    results = []

    for num_docs in dataset_sizes:
        print(f"\n--- Testing with {num_docs} documents ---")

        # Generate test data
        test_docs = generate_test_data(num_docs)

        # Benchmark Flat index
        flat_db = TextSearchDB(index_type='flat')
        flat_results = benchmark_index(flat_db, test_docs, queries)

        # Benchmark IVF index
        ivf_db = TextSearchDB(index_type='ivf')
        ivf_results = benchmark_index(ivf_db, test_docs, queries)

        # Compare accuracy
        accuracy_results = benchmark_accuracy(flat_db, ivf_db, queries)

        # Combine results
        combined = {
            'num_docs': num_docs,
            'flat': flat_results,
            'ivf': ivf_results,
            'accuracy': accuracy_results
        }
        results.append(combined)

        # Print summary
        print(".4f")
        print(".4f")
        print(".3f")
        print(".3f")

    # Create performance plots
    create_plots(results)

    return results

def create_plots(results):
    """Create performance comparison plots."""
    if not results:
        return

    # Extract data
    sizes = [r['num_docs'] for r in results]
    flat_indexing = [r['flat']['indexing_time'] for r in results]
    ivf_indexing = [r['ivf']['indexing_time'] for r in results]
    flat_search = [r['flat']['avg_search_time'] * 1000 for r in results]  # Convert to ms
    ivf_search = [r['ivf']['avg_search_time'] * 1000 for r in results]
    accuracies = [r['accuracy']['avg_accuracy'] for r in results]

    # Create subplots
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))

    # Indexing time comparison
    ax1.plot(sizes, flat_indexing, 'b-o', label='Flat (Exact)', linewidth=2)
    ax1.plot(sizes, ivf_indexing, 'r-s', label='IVF (Approximate)', linewidth=2)
    ax1.set_xlabel('Number of Documents')
    ax1.set_ylabel('Indexing Time (seconds)')
    ax1.set_title('Indexing Performance Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Search time comparison
    ax2.plot(sizes, flat_search, 'b-o', label='Flat (Exact)', linewidth=2)
    ax2.plot(sizes, ivf_search, 'r-s', label='IVF (Approximate)', linewidth=2)
    ax2.set_xlabel('Number of Documents')
    ax2.set_ylabel('Average Search Time (ms)')
    ax2.set_title('Search Performance Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Search time ratio
    ratios = [f / i if i > 0 else 0 for f, i in zip(flat_search, ivf_search)]
    ax3.plot(sizes, ratios, 'g-d', linewidth=2)
    ax3.set_xlabel('Number of Documents')
    ax3.set_ylabel('Speedup Ratio (Flat/IVF)')
    ax3.set_title('Search Speedup with IVF')
    ax3.grid(True, alpha=0.3)
    ax3.axhline(y=1, color='r', linestyle='--', alpha=0.5, label='No speedup')
    ax3.legend()

    # Accuracy
    ax4.plot(sizes, accuracies, 'o-', color='purple', linewidth=2)
    ax4.set_xlabel('Number of Documents')
    ax4.set_ylabel('Average Accuracy (Jaccard Similarity)')
    ax4.set_title('Search Accuracy Comparison')
    ax4.grid(True, alpha=0.3)
    ax4.set_ylim(0, 1.1)

    plt.tight_layout()
    plt.savefig('benchmark_results.png', dpi=300, bbox_inches='tight')
    print("\n📊 Performance plots saved to 'benchmark_results.png'")
    plt.show()

def print_summary_table(results):
    """Print a summary table of results."""
    print("\n" + "="*80)
    print("BENCHMARK SUMMARY TABLE")
    print("="*80)
    print(f"{'Docs':<8} {'Flat(ms)':<10} {'IVF(ms)':<10} {'Speedup':<8} {'Accuracy':<8}")
    print("-" * 80)

    for result in results:
        num_docs = result['num_docs']
        flat_time = result['flat']['avg_search_time'] * 1000
        ivf_time = result['ivf']['avg_search_time'] * 1000
        speedup = flat_time / ivf_time if ivf_time > 0 else 0
        accuracy = result['accuracy']['avg_accuracy']

        print(f"{num_docs:<8} {flat_time:<10.2f} {ivf_time:<10.2f} {speedup:<8.1f} {accuracy:<8.3f}")

    print("="*80)

if __name__ == "__main__":
    # Run benchmarks
    results = run_benchmarks()

    # Print summary table
    print_summary_table(results)

    print("\n🎯 Benchmarking completed!")
    print("📈 IVF index provides faster search with minor accuracy trade-offs")
    print("🔧 Use Flat for maximum accuracy, IVF for large-scale performance")