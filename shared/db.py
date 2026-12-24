"""Lazy PostgreSQL, Redis, and heartbeat helpers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from shared.config import Settings
from shared.redis_keys import heartbeat_key


def connect_postgres(settings: Settings) -> Any:
    """Open a psycopg v3 connection using settings.postgres_dsn."""
    import psycopg

    return psycopg.connect(settings.postgres_dsn)


def connect_redis(settings: Settings) -> Any:
    """Create a Redis client with string decoding enabled."""
    import redis

    return redis.Redis(
        host=settings.redis_host,
        port=settings.redis_port,
        db=settings.redis_db,
        decode_responses=True,
    )


def beat_heartbeat(redis_client: Any, service: str, ttl_sec: int) -> None:
    """Write ISO-8601 UTC timestamp heartbeat with expiration."""
    now_iso = datetime.now(timezone.utc).isoformat()
    redis_client.set(heartbeat_key(service), now_iso, ex=ttl_sec)
