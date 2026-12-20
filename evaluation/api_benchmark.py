
import time
import json
import math
import statistics
import httpx
from pathlib import Path


API_URL = "http://127.0.0.1:8000/ask"

DOCUMENT_ID = "e8e60bbb-d6a0-4762-a19e-05b2dc85e997"

WARMUP_RUNS = 1
BENCHMARK_RUNS = 10
TIMEOUT = 240.0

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

    if not sorted_values:
        return 0.0

    index = math.ceil((percent / 100) * len(sorted_values)) - 1

    return sorted_values[max(0, index)]


def send_request(client, question):
    payload = {
        "question": question,
        "document_id": DOCUMENT_ID
    }

    start_time = time.perf_counter()

    response = client.post(API_URL, json=payload)

    elapsed = (time.perf_counter() - start_time) * 1000

    response.raise_for_status()

    result = response.json()

    if result.get("status") != "success":
        raise ValueError(
            f"API returned status: {result.get('status')}"
        )

    return elapsed, result


def benchmark_api():
    latencies = []
    failures = []

    print("\n========== COMPLETE API PERFORMANCE BENCHMARK ==========")

    with httpx.Client(timeout=TIMEOUT) as client:

        print("\nRunning warm-up request...")

        try:
            _, warmup_result = send_request(
                client,
                QUESTIONS[0]
            )

            print("Warm-up completed.")

        except Exception as error:
            print(f"Warm-up failed: {error}")
            return

        print(f"\nRunning {BENCHMARK_RUNS} benchmark requests...")

        for run in range(BENCHMARK_RUNS):
            question = QUESTIONS[run % len(QUESTIONS)]

            try:
                elapsed, result = send_request(
                    client,
                    question
                )

                latencies.append(elapsed)

                print(
                    f"Run {run + 1:02d}: "
                    f"{elapsed / 1000:.2f} seconds | "
                    f"Status: {result.get('status')}"
                )

            except Exception as error:
                failures.append({
                    "run": run + 1,
                    "error": str(error)
                })

                print(
                    f"Run {run + 1:02d}: FAILED | {error}"
                )

    total_success = len(latencies)
    total_failed = len(failures)

    if not latencies:
        print("\nNo successful requests. Benchmark report not generated.")
        return

    summary = {
        "total_requests": BENCHMARK_RUNS,
        "successful_requests": total_success,
        "failed_requests": total_failed,
        "success_rate_percent": round(
            total_success / BENCHMARK_RUNS * 100, 2
        ),
        "average_latency_seconds": round(
            statistics.mean(latencies) / 1000, 2
        ),
        "p50_latency_seconds": round(
            percentile(latencies, 50) / 1000, 2
        ),
        "p95_latency_seconds": round(
            percentile(latencies, 95) / 1000, 2
        ),
        "minimum_latency_seconds": round(
            min(latencies) / 1000, 2
        ),
        "maximum_latency_seconds": round(
            max(latencies) / 1000, 2
        )
    }

    report = {
        "benchmark": "complete_rag_api",
        "endpoint": API_URL,
        "summary": summary,
        "individual_latencies_seconds": [
            round(value / 1000, 2)
            for value in latencies
        ],
        "failures": failures
    }

    report_path = (
        Path(__file__).resolve().parent
        / "api_benchmark_report.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== API BENCHMARK SUMMARY ==========")

    for metric, value in summary.items():
        print(f"{metric}: {value}")

    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    benchmark_api()
