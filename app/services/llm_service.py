
import time
import httpx

from app.core.config import settings


async def generate_response_with_metrics(prompt: str):
    url = f"{settings.OLLAMA_BASE_URL}/api/generate"

    payload = {
        "model": settings.OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": 0.0,
            "num_predict": 800
        }
    }

    start_time = time.perf_counter()

    async with httpx.AsyncClient(timeout=300.0) as client:
        response = await client.post(
            url,
            json=payload
        )
        response.raise_for_status()

    elapsed = (
        time.perf_counter() - start_time
    ) * 1000

    result = response.json()

    answer = result.get("response", "").strip()

    timings = {
        "llm_generation_time_ms": round(elapsed, 2)
    }

    return answer, timings


async def generate_response(prompt: str) -> str:
    answer, _ = await generate_response_with_metrics(prompt)
    return answer
