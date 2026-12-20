
import asyncio
import hashlib
import statistics
import time
import httpx
import redis.asyncio as redis

from app.core.config import settings


API_URL = "http://127.0.0.1:8000/ask"

DOCUMENT_ID = "e8e60bbb-d6a0-4762-a19e-05b2dc85e997"

QUESTIONS = [
    "What is Retrieval Augmented Generation?",
    "What are the different types of machine learning?"
]


def create_cache_key(question):
    normalized_question = question.strip().lower()
    cache_input = f"{DOCUMENT_ID}:{normalized_question}"

    return "rag:answer:" + hashlib.sha256(
        cache_input.encode("utf-8")
    ).hexdigest()


async def send_request(client, question):
    payload = {
        "question": question,
        "document_id": DOCUMENT_ID
    }

    start = time.perf_counter()

    response = await client.post(
        API_URL,
        json=payload
    )

    elapsed = (
        time.perf_counter() - start
    ) * 1000

    response.raise_for_status()

    result = response.json()

    return {
        "latency_ms": round(elapsed, 2),
        "cache_hit": result.get("cache_hit"),
        "status": result.get("status")
    }


async def main():
    redis_client = redis.from_url(
        settings.REDIS_URL,
        decode_responses=True
    )

    try:
        async with httpx.AsyncClient(
            timeout=300.0
        ) as client:

            miss_latencies = []
            hit_latencies = []

            print("\n========== REDIS CACHE BENCHMARK ==========\n")

            for question in QUESTIONS:

                print("Question:", question)

                cache_key = create_cache_key(question)

                await redis_client.delete(cache_key)

                miss_result = await send_request(
                    client,
                    question
                )

                hit_result = await send_request(
                    client,
                    question
                )

                print(
                    f"Cache MISS: {miss_result['latency_ms']} ms"
                )

                print(
                    f"Cache HIT: {hit_result['latency_ms']} ms"
                )

                if miss_result["cache_hit"] is not False:
                    raise RuntimeError(
                        "Expected cache miss"
                    )

                if hit_result["cache_hit"] is not True:
                    raise RuntimeError(
                        "Expected cache hit"
                    )

                miss_latencies.append(
                    miss_result["latency_ms"]
                )

                hit_latencies.append(
                    hit_result["latency_ms"]
                )

                improvement = (
                    (
                        miss_result["latency_ms"]
                        - hit_result["latency_ms"]
                    )
                    / miss_result["latency_ms"]
                ) * 100

                print(
                    f"Latency reduction: {improvement:.2f}%"
                )

                print("------------------------------------------")

            print("\n========== FINAL SUMMARY ==========")

            print(
                "Average cache MISS:",
                round(statistics.mean(miss_latencies), 2),
                "ms"
            )

            print(
                "Average cache HIT:",
                round(statistics.mean(hit_latencies), 2),
                "ms"
            )

            print("\nREDIS CACHE BENCHMARK PASSED")

    finally:
        await redis_client.aclose()


if __name__ == "__main__":
    asyncio.run(main())
