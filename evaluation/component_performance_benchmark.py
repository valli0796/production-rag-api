
import json
import math
import statistics
import httpx
from pathlib import Path


API_URL = "http://127.0.0.1:8000/ask"

DOCUMENT_ID = "e8e60bbb-d6a0-4762-a19e-05b2dc85e997"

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

    index = math.ceil(percent / 100 * len(sorted_values)) - 1

    return sorted_values[max(0, index)]


def benchmark():
    results = []
    failures = []

    print("\n========== COMPONENT PERFORMANCE BENCHMARK ==========")

    with httpx.Client(timeout=TIMEOUT) as client:

        for run in range(BENCHMARK_RUNS):
            question = QUESTIONS[run % len(QUESTIONS)]

            payload = {
                "question": question,
                "document_id": DOCUMENT_ID
            }

            try:
                response = client.post(
                    API_URL,
                    json=payload
                )

                response.raise_for_status()

                data = response.json()

                if data.get("status") != "success":
                    raise ValueError(
                        f"API status: {data.get('status')}"
                    )

                performance = data.get("performance", {})

                required_metrics = [
                    "embedding_time_ms",
                    "vector_search_time_ms",
                    "reranking_time_ms",
                    "llm_generation_time_ms",
                    "total_api_processing_time_ms"
                ]

                missing = [
                    metric for metric in required_metrics
                    if metric not in performance
                ]

                if missing:
                    raise ValueError(
                        f"Missing performance metrics: {missing}"
                    )

                result = {
                    "run": run + 1,
                    "question": question,
                    "performance": performance
                }

                results.append(result)

                total_seconds = (
                    performance["total_api_processing_time_ms"] / 1000
                )

                llm_seconds = (
                    performance["llm_generation_time_ms"] / 1000
                )

                print(
                    f"Run {run + 1:02d}: "
                    f"Total {total_seconds:.2f}s | "
                    f"LLM {llm_seconds:.2f}s"
                )

            except Exception as error:
                failures.append({
                    "run": run + 1,
                    "error": str(error)
                })

                print(f"Run {run + 1:02d}: FAILED | {error}")

    if not results:
        print("\nNo successful requests. Report not generated.")
        return

    metric_names = [
        "embedding_time_ms",
        "vector_search_time_ms",
        "reranking_time_ms",
        "llm_generation_time_ms",
        "total_retrieval_time_ms",
        "total_api_processing_time_ms"
    ]

    summary = {}

    for metric in metric_names:
        values = [
            item["performance"][metric]
            for item in results
            if metric in item["performance"]
        ]

        if values:
            summary[metric] = {
                "average": round(statistics.mean(values), 2),
                "p50": round(percentile(values, 50), 2),
                "p95": round(percentile(values, 95), 2),
                "minimum": round(min(values), 2),
                "maximum": round(max(values), 2)
            }

    average_total = statistics.mean([
        item["performance"]["total_api_processing_time_ms"]
        for item in results
    ])

    average_llm = statistics.mean([
        item["performance"]["llm_generation_time_ms"]
        for item in results
    ])

    llm_percentage = (
        average_llm / average_total * 100
        if average_total else 0
    )

    report = {
        "benchmark": "component_level_rag_performance",
        "total_requests": BENCHMARK_RUNS,
        "successful_requests": len(results),
        "failed_requests": len(failures),
        "success_rate_percent": round(
            len(results) / BENCHMARK_RUNS * 100, 2
        ),
        "average_llm_percentage": round(llm_percentage, 2),
        "summary": summary,
        "results": results,
        "failures": failures
    }

    report_path = (
        Path(__file__).resolve().parent
        / "component_performance_report.json"
    )

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== COMPONENT BENCHMARK SUMMARY ==========")
    print(f"Successful requests: {len(results)}")
    print(f"Failed requests: {len(failures)}")
    print(f"Success rate: {report['success_rate_percent']}%")
    print(f"Average LLM contribution: {llm_percentage:.2f}%")

    for metric, values in summary.items():
        print(f"\n{metric}")
        for name, value in values.items():
            print(f"  {name}: {value}")

    print(f"\nReport saved to: {report_path}")


if __name__ == "__main__":
    benchmark()
