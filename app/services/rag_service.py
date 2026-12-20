
import time
import hashlib

from app.retrieval.retrieval_service import (
    retrieve_documents_with_metrics
)

from app.services.llm_service import (
    generate_response_with_metrics
)

from app.services.cache_service import (
    get_cached_answer,
    cache_answer
)


async def answer_question(question: str, document_id: str):
    total_start = time.perf_counter()

    normalized_question = question.strip().lower()

    cache_input = f"{document_id}:{normalized_question}"

    cache_key = "rag:answer:" + hashlib.sha256(
        cache_input.encode("utf-8")
    ).hexdigest()

    cache_start = time.perf_counter()

    cached_result = await get_cached_answer(cache_key)

    cache_lookup_time = (
        time.perf_counter() - cache_start
    ) * 1000

    if cached_result is not None:
        return {
            **cached_result,
            "cache_hit": True,
            "performance": {
                "cache_lookup_time_ms": round(
                    cache_lookup_time, 2
                ),
                "total_api_processing_time_ms": round(
                    (time.perf_counter() - total_start) * 1000,
                    2
                )
            }
        }

    retrieved_chunks, timings = retrieve_documents_with_metrics(
        question=question,
        top_k=5,
        document_id=document_id
    )

    if not retrieved_chunks:
        timings["llm_generation_time_ms"] = 0.0

        timings["cache_lookup_time_ms"] = round(
            cache_lookup_time, 2
        )

        timings["total_api_processing_time_ms"] = round(
            (time.perf_counter() - total_start) * 1000,
            2
        )

        return {
            "question": question,
            "document_id": document_id,
            "answer": (
                "I could not find relevant information "
                "in the selected document."
            ),
            "sources": [],
            "performance": timings,
            "cache_hit": False,
            "status": "no_context"
        }

    context_parts = []

    for i, chunk in enumerate(retrieved_chunks, start=1):
        context_parts.append(f"""
SOURCE {i}
Page Content:
{chunk['content']}
""")

    context = "\n".join(context_parts)

    prompt = f"""
You are an expert document question-answering assistant.

Your task is to explain information from the supplied document accurately.

STRICT RULES:
1. Answer using only the supplied document context.
2. Understand the context before writing the answer.
3. Explain concepts in clear, natural language.
4. Do not simply copy a sentence from the source unless the user
   requests an exact quotation.
5. Never mention source numbers, chunk indexes, or internal
   retrieval details in the answer.
6. Do not invent facts or use outside knowledge.
7. Preserve the original order of numbered steps and lists.
8. If the user asks for a specific number of items, provide
   exactly that number when supported.
9. If information is unavailable, clearly state that the
   document does not specify it.
10. Keep the answer focused on the user's question.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

Write a clear, accurate and complete answer:
"""

    answer, llm_timings = await generate_response_with_metrics(
        prompt
    )

    timings.update(llm_timings)

    timings["cache_lookup_time_ms"] = round(
        cache_lookup_time, 2
    )

    timings["total_api_processing_time_ms"] = round(
        (time.perf_counter() - total_start) * 1000,
        2
    )

    sources = [
        {
            "document_id": chunk["document_id"],
            "chunk_index": chunk["chunk_index"],
            "distance": chunk["distance"]
        }
        for chunk in retrieved_chunks
    ]

    result = {
        "question": question,
        "document_id": document_id,
        "answer": answer,
        "sources": sources,
        "model": "llama3.2:3b",
        "performance": timings,
        "cache_hit": False,
        "status": "success"
    }

    await cache_answer(
        cache_key=cache_key,
        answer_data=result,
        expiration=3600
    )

    return result
