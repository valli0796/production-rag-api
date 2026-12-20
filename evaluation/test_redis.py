
import asyncio
import redis.asyncio as redis

from app.core.config import settings


async def test_redis():
    client = redis.from_url(
        settings.REDIS_URL,
        decode_responses=True
    )

    try:
        await client.set("production_rag_test", "Redis Connected")

        result = await client.get("production_rag_test")

        print("Redis connection successful")
        print("Retrieved value:", result)

        assert result == "Redis Connected"

    finally:
        await client.aclose()


if __name__ == "__main__":
    asyncio.run(test_redis())
