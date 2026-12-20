
import time
from sentence_transformers import CrossEncoder


MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_reranker = None


def get_reranker():
    global _reranker

    if _reranker is None:
        _reranker = CrossEncoder(MODEL_NAME)

    return _reranker


def rerank_documents(
    question: str,
    documents: list,
    top_n: int = 3
):
    if not question.strip():
        raise ValueError("Question cannot be empty")

    if not documents:
        return [], {
            "reranking_time_ms": 0.0
        }

    reranker = get_reranker()

    pairs = [
        (question, document["content"])
        for document in documents
    ]

    start_time = time.perf_counter()

    scores = reranker.predict(pairs)

    reranking_time = (
        time.perf_counter() - start_time
    ) * 1000

    ranked_documents = []

    for document, score in zip(documents, scores):
        ranked_document = document.copy()

        ranked_document["relevance_score"] = round(
            float(score), 4
        )

        ranked_documents.append(ranked_document)

    ranked_documents.sort(
        key=lambda item: item["relevance_score"],
        reverse=True
    )

    timings = {
        "reranking_time_ms": round(
            reranking_time, 2
        )
    }

    return ranked_documents[:top_n], timings
