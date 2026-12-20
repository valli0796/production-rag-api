
import sys
import time
import json
import statistics
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.retrieval_service import (  # noqa: E402
    retrieve_documents
)


DOCUMENT_ID = "e8e60bbb-d6a0-4762-a19e-05b2dc85e997"

TOP_K = 5
WARMUP_RUNS = 2
BENCHMARK_RUNS = 20

QUESTIONS = [
    "What is Retrieval Augmented Generation?",
    "Explain supervised, unsupervised and reinforcement learning.",
    "Which vector databases are mentioned in the document?",
    "Why is text chunking important in RAG?",
    "What are embeddings in machine learning?",
    "Explain RAG evaluation metrics.",
    "What tools are used in production RAG systems?",
    "What should a RAG system do when evidence is insufficient?",
    "How are embeddings stored in a vector database?",
    "Explain the complete RAG workflow."
]


def percentile(values, percent):
    sorted_values = sorted(values)
    index = round((percent / 100) * (len(sorted_values) - 1))
    return sorted_values[index]


def benchmark_retrieval():
    latencies = []

    print("\n========== RETRIEVAL LATENCY BENCHMARK ==========")

    print("\nRunning warm-up requests...")

    for question in QUESTIONS[:WARMUP_RUNS]:
        retrieve_documents(
            question=question,
            top_k=TOP_K,
            document_id=DOCUMENT_ID
        )

    print("Warm-up completed.")

    print(f"\nRunning {BENCHMARK_RUNS} benchmark requests...")

    for run in range(BENCHMARK_RUNS):
        question = QUESTIONS[run % len(QUESTIONS)]

        start_time = time.perf_counter()

        results = retrieve_documents(
            question=question,
            top_k=TOP_K,
            document_id=DOCUMENT_ID
        )

        elapsed = (time.perf_counter() - start_time) * 1000

        latencies.append(elapsed)

        print(
            f"Run {run + 1:02d}: "
            f"{elapsed:.2f} ms | "
            f"Chunks: {len(results)}"
        )

    summary = {
        "total_requests": BENCHMARK_RUNS,
        "average_latency_ms": round(statistics.mean(latencies), 2),
        "median_latency_ms": round(statistics.median(latencies), 2),
        "p50_latency_ms": round(percentile(latencies, 50), 2),
        "p95_latency_ms": round(percentile(latencies, 95), 2),
        "maximum_latency_ms": round(max(latencies), 2),
        "minimum_latency_ms": round(min(latencies), 2)
    }

    report = {
        "benchmark": "retrieval_and_reranking",
        "top_k": TOP_K,
        "summary": summary,
        "individual_latencies_ms": [
            round(value, 2) for value in latencies
        ]
    }

    report_path = (
        Path(__file__).resolve().parent
        / "retrieval_benchmark_report.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== BENCHMARK SUMMARY ==========")

    for metric, value in summary.items():
        print(f"{metric}: {value}")

    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    benchmark_retrieval()
