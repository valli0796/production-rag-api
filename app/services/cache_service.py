
import json
import redis.asyncio as redis

from app.core.config import settings


redis_client = redis.from_url(
    settings.REDIS_URL,
    encoding="utf-8",
    decode_responses=True
)


async def get_cached_answer(cache_key: str):
    try:
        cached_data = await redis_client.get(cache_key)

        if cached_data:
            return json.loads(cached_data)

        return None

    except redis.RedisError:
        return None


async def cache_answer(
    cache_key: str,
    answer_data: dict,
    expiration: int = 3600
):
    try:
        await redis_client.set(
            cache_key,
            json.dumps(answer_data),
            ex=expiration
        )

        return True

    except redis.RedisError:
        return False


async def close_redis_connection():
    await redis_client.aclose()
