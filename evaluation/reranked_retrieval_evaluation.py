
import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.retrieval_service import (  # noqa: E402
    retrieve_documents,
    vector_store
)


BASE_DIR = Path(__file__).resolve().parent
TEST_CASES_FILE = BASE_DIR / "test_cases.json"
REPORT_FILE = BASE_DIR / "reranked_retrieval_report.json"

DOCUMENT_ID = "e8e60bbb-d6a0-4762-a19e-05b2dc85e997"
TOP_K = 5


def load_test_cases():
    with open(TEST_CASES_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


def calculate_recall(retrieved_ids, relevant_ids):
    if not relevant_ids:
        return 0.0

    return len(
        set(retrieved_ids) & set(relevant_ids)
    ) / len(relevant_ids)


def calculate_mrr(retrieved_ids, relevant_ids):
    relevant_set = set(relevant_ids)

    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id in relevant_set:
            return 1 / rank

    return 0.0


def calculate_hit_rate(retrieved_ids, relevant_ids):
    return float(
        bool(set(retrieved_ids) & set(relevant_ids))
    )


def evaluate():
    test_cases = load_test_cases()

    collection_data = vector_store.collection.get(
        where={"document_id": DOCUMENT_ID},
        include=["metadatas"]
    )

    existing_ids = set(collection_data.get("ids", []))

    results = []

    print("\n========== OPTIMIZED RERANKED EVALUATION ==========\n")

    for test in test_cases:
        relevant_ids = test.get("relevant_chunk_ids", [])

        missing_ids = [
            chunk_id for chunk_id in relevant_ids
            if chunk_id not in existing_ids
        ]

        if missing_ids:
            raise ValueError(
                f"Invalid chunk IDs in {test['test_id']}: {missing_ids}"
            )

        retrieved_chunks = retrieve_documents(
            question=test["question"],
            top_k=TOP_K,
            document_id=DOCUMENT_ID
        )

        retrieved_ids = [
            f"{DOCUMENT_ID}_{chunk['chunk_index']}"
            for chunk in retrieved_chunks
        ]

        recall = calculate_recall(
            retrieved_ids, relevant_ids
        )

        mrr = calculate_mrr(
            retrieved_ids, relevant_ids
        )

        hit_rate = calculate_hit_rate(
            retrieved_ids, relevant_ids
        )

        result = {
            "test_id": test["test_id"],
            "question": test["question"],
            "retrieved_chunk_ids": retrieved_ids,
            "relevant_chunk_ids": relevant_ids,
            "recall_at_5": round(recall, 4),
            "mrr": round(mrr, 4),
            "hit_rate_at_5": hit_rate
        }

        results.append(result)

        print(f"Test: {test['test_id']}")
        print(f"Recall@5: {recall:.4f}")
        print(f"MRR: {mrr:.4f}")
        print(f"Hit Rate@5: {hit_rate:.0f}")
        print("-" * 45)

    total = len(results)

    summary = {
        "total_tests": total,
        "average_recall_at_5": round(
            sum(r["recall_at_5"] for r in results) / total, 4
        ) if total else 0,
        "mean_reciprocal_rank": round(
            sum(r["mrr"] for r in results) / total, 4
        ) if total else 0,
        "average_hit_rate_at_5": round(
            sum(r["hit_rate_at_5"] for r in results) / total, 4
        ) if total else 0
    }

    report = {
        "evaluation_method": "optimized_cross_encoder_reranking",
        "top_k": TOP_K,
        "summary": summary,
        "results": results
    }

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\n========== OPTIMIZED EVALUATION SUMMARY ==========")
    print(f"Total tests: {total}")
    print(f"Average Recall@5: {summary['average_recall_at_5']:.4f}")
    print(f"Mean Reciprocal Rank: {summary['mean_reciprocal_rank']:.4f}")
    print(f"Average Hit Rate@5: {summary['average_hit_rate_at_5']:.4f}")
    print(f"\nReport saved to: {REPORT_FILE}")


if __name__ == "__main__":
    evaluate()
