
import time
import httpx

from app.core.config import settings


async def generate_response_with_metrics(prompt: str):
    start_time = time.perf_counter()

    if settings.LLM_PROVIDER.lower() == "groq":

        if not settings.GROQ_API_KEY:
            raise RuntimeError("Groq API key is not configured")

        url = "https://api.groq.com/openai/v1/chat/completions"

        headers = {
            "Authorization": f"Bearer {settings.GROQ_API_KEY}",
            "Content-Type": "application/json"
        }

        payload = {
            "model": settings.GROQ_MODEL,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "temperature": 0.0,
            "max_tokens": 800,
            "stream": False
        }

        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                url,
                headers=headers,
                json=payload
            )
            response.raise_for_status()

        result = response.json()

        answer = (
            result["choices"][0]["message"]["content"].strip()
        )

    else:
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

        async with httpx.AsyncClient(timeout=300.0) as client:
            response = await client.post(
                url,
                json=payload
            )
            response.raise_for_status()

        result = response.json()
        answer = result.get("response", "").strip()

    elapsed = (
        time.perf_counter() - start_time
    ) * 1000

    timings = {
        "llm_generation_time_ms": round(elapsed, 2)
    }

    return answer, timings


async def generate_response(prompt: str) -> str:
    answer, _ = await generate_response_with_metrics(prompt)
    return answer
