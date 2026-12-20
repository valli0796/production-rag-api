
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from app.retrieval.retrieval_service import (  # noqa: E402
    retrieve_documents
)


DOCUMENT_ID = "e8e60bbb-d6a0-4762-a19e-05b2dc85e997"


def test_reranker():
    question = "What is Retrieval Augmented Generation?"

    results = retrieve_documents(
        question=question,
        top_k=5,
        document_id=DOCUMENT_ID
    )

    print("\n========== CROSS-ENCODER RERANKING TEST ==========")
    print(f"Question: {question}")
    print(f"Retrieved chunks: {len(results)}")

    assert len(results) > 0, "No chunks retrieved"
    assert len(results) <= 5, "More than 5 chunks returned"

    scores = [
        item["relevance_score"]
        for item in results
    ]

    assert scores == sorted(scores, reverse=True), (
        "Chunks are not sorted by relevance score"
    )

    for rank, item in enumerate(results, start=1):
        print("\n" + "-" * 50)
        print(f"Rank: {rank}")
        print(f"Chunk Index: {item['chunk_index']}")
        print(f"Relevance Score: {item['relevance_score']}")
        print(f"Content: {item['content'][:250]}")

    print("\nRERANKER TEST PASSED!")


if __name__ == "__main__":
    test_reranker()
