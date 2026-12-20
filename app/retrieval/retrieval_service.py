
from app.retrieval.vector_store import VectorStore
from app.retrieval.reranker import rerank_documents


vector_store = VectorStore()


def retrieve_documents_with_metrics(
    question: str,
    top_k: int = 3,
    document_id: str = None
):
    candidate_k = max(top_k * 2, 10)

    results, timings = vector_store.search_with_metrics(
        query=question,
        top_k=candidate_k,
        document_id=document_id
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    retrieved_chunks = []

    for document, metadata, distance in zip(
        documents,
        metadatas,
        distances
    ):
        retrieved_chunks.append({
            "content": document,
            "document_id": metadata.get("document_id"),
            "chunk_index": metadata.get("chunk_index"),
            "distance": distance
        })

    reranked_chunks, reranking_timings = rerank_documents(
        question=question,
        documents=retrieved_chunks,
        top_n=top_k
    )

    timings.update(reranking_timings)

    timings["total_retrieval_time_ms"] = round(
        sum(timings.values()), 2
    )

    return reranked_chunks, timings


def retrieve_documents(
    question: str,
    top_k: int = 3,
    document_id: str = None
):
    chunks, _ = retrieve_documents_with_metrics(
        question=question,
        top_k=top_k,
        document_id=document_id
    )

    return chunks
