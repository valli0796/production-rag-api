
from fastapi import Request, HTTPException
from redis.exceptions import RedisError

from app.services.cache_service import redis_client


RATE_LIMIT = 10
RATE_WINDOW = 60


async def check_rate_limit(request: Request):
    client_ip = (
        request.client.host
        if request.client
        else "unknown"
    )

    redis_key = f"rate_limit:{client_ip}"

    script = """
    local count = redis.call('INCR', KEYS[1])

    if count == 1 then
        redis.call('EXPIRE', KEYS[1], ARGV[1])
    end

    return count
    """

    try:
        request_count = await redis_client.eval(
            script,
            1,
            redis_key,
            RATE_WINDOW
        )

        if request_count > RATE_LIMIT:
            raise HTTPException(
                status_code=429,
                detail=(
                    "Rate limit exceeded. "
                    "Please try again after one minute."
                )
            )

    except RedisError:
        # Allow requests if Redis is temporarily unavailable.
        return
