
import json
import time
from pathlib import Path

import httpx

from metrics import RAGEvaluator


BASE_DIR = Path(__file__).resolve().parent
TEST_CASES_FILE = BASE_DIR / "test_cases.json"
REPORT_FILE = BASE_DIR / "evaluation_report.json"
API_URL = "http://127.0.0.1:8000/ask"

DOCUMENT_ID = "e8e60bbb-d6a0-4762-a19e-05b2dc85e997"


def load_test_cases():
    with open(TEST_CASES_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def evaluate_keywords(answer, expected_keywords):
    normalized_answer = answer.lower()

    matched = [
        keyword
        for keyword in expected_keywords
        if keyword.lower() in normalized_answer
    ]

    missing = [
        keyword
        for keyword in expected_keywords
        if keyword.lower() not in normalized_answer
    ]

    score = (
        len(matched) / len(expected_keywords)
    ) * 100 if expected_keywords else 100.0

    return round(score, 2), matched, missing


def run_evaluation():
    test_cases = load_test_cases()
    evaluator = RAGEvaluator()

    results = []

    print("\n========== ADVANCED RAG EVALUATION ==========\n")

    with httpx.Client(timeout=180.0) as client:

        for test in test_cases:
            print(f"Running test: {test['test_id']}")

            start_time = time.perf_counter()

            try:
                response = client.post(
                    API_URL,
                    json={
                        "question": test["question"],
                        "document_id": test.get(
                            "document_id",
                            DOCUMENT_ID
                        )
                    }
                )

                response.raise_for_status()
                data = response.json()

                latency = time.perf_counter() - start_time
                answer = data.get("answer", "")

                keyword_score, matched, missing = (
                    evaluate_keywords(
                        answer,
                        test["expected_keywords"]
                    )
                )

                expected_answer = test.get(
                    "expected_answer",
                    ""
                )

                semantic_score = None

                if expected_answer:
                    semantic_score = (
                        evaluator.semantic_similarity(
                            answer,
                            expected_answer
                        )
                    )

                passed = (
                    data.get("status") == "success"
                    and keyword_score == 100.0
                )

                if semantic_score is not None:
                    passed = (
                        passed and semantic_score >= 0.60
                    )

                result = {
                    "test_id": test["test_id"],
                    "question": test["question"],
                    "answer": answer,
                    "keyword_score": keyword_score,
                    "matched_keywords": matched,
                    "missing_keywords": missing,
                    "semantic_similarity": semantic_score,
                    "latency_seconds": round(latency, 2),
                    "status": "PASS" if passed else "FAIL"
                }

            except Exception as error:
                result = {
                    "test_id": test["test_id"],
                    "question": test["question"],
                    "status": "ERROR",
                    "error": str(error)
                }

            results.append(result)

            print(f"Status: {result['status']}")

            if "keyword_score" in result:
                print(
                    f"Keyword score: "
                    f"{result['keyword_score']}%"
                )

                if result["semantic_similarity"] is not None:
                    print(
                        f"Semantic similarity: "
                        f"{result['semantic_similarity']:.4f}"
                    )

                print(
                    f"Latency: "
                    f"{result['latency_seconds']} seconds"
                )

            print("-" * 45)

    total = len(results)
    passed = sum(r["status"] == "PASS" for r in results)
    failed = sum(r["status"] == "FAIL" for r in results)
    errors = sum(r["status"] == "ERROR" for r in results)

    pass_rate = (
        passed / total
    ) * 100 if total else 0

    valid_results = [
        r for r in results
        if "latency_seconds" in r
    ]

    average_latency = (
        sum(r["latency_seconds"] for r in valid_results)
        / len(valid_results)
        if valid_results else 0
    )

    semantic_results = [
        r["semantic_similarity"]
        for r in results
        if r.get("semantic_similarity") is not None
    ]

    average_semantic = (
        sum(semantic_results) / len(semantic_results)
        if semantic_results else None
    )

    summary = {
        "total_tests": total,
        "passed": passed,
        "failed": failed,
        "errors": errors,
        "pass_rate": round(pass_rate, 2),
        "average_latency_seconds": round(average_latency, 2),
        "average_semantic_similarity": (
            round(average_semantic, 4)
            if average_semantic is not None else None
        )
    }

    report = {
        "summary": summary,
        "results": results
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== EVALUATION SUMMARY ==========")
    print(f"Total tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Errors: {errors}")
    print(f"Pass rate: {pass_rate:.2f}%")
    print(f"Average latency: {average_latency:.2f} seconds")

    if average_semantic is not None:
        print(
            f"Average semantic similarity: "
            f"{average_semantic:.4f}"
        )

    print(f"\nReport saved to: {REPORT_FILE}")


if __name__ == "__main__":
    run_evaluation()
