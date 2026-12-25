"""Redis Streams helpers with consumer groups (durable, ack/replay)."""

from __future__ import annotations

import json
from typing import Any

DEFAULT_STREAM_MAXLEN = 5000


def ensure_consumer_group(
    redis_client: Any,
    stream_key: str,
    group_name: str,
    *,
    start_id: str = "0",
) -> None:
    """Idempotently create a Redis Stream consumer group (creates stream if missing)."""
    try:
        redis_client.xgroup_create(
            name=stream_key,
            groupname=group_name,
            id=start_id,
            mkstream=True,
        )
    except Exception as exc:
        if "BUSYGROUP" not in str(exc):
            raise


def publish_event(
    redis_client: Any,
    stream_key: str,
    payload: dict[str, Any],
    *,
    maxlen: int = DEFAULT_STREAM_MAXLEN,
) -> str:
    """Append a JSON-encoded event to a Redis Stream with approximate maxlen trimming."""
    return str(
        redis_client.xadd(
            stream_key,
            {"payload": json.dumps(payload)},
            maxlen=maxlen,
            approximate=True,
        )
    )


def read_group_events(
    redis_client: Any,
    stream_key: str,
    group_name: str,
    consumer_name: str,
    *,
    count: int = 10,
    block_ms: int = 5000,
) -> list[tuple[str, dict[str, Any]]]:
    """Read undelivered messages from a consumer group as [(msg_id, payload_dict), ...]."""
    response = redis_client.xreadgroup(
        groupname=group_name,
        consumername=consumer_name,
        streams={stream_key: ">"},
        count=count,
        block=block_ms,
    )
    events: list[tuple[str, dict[str, Any]]] = []
    if not response:
        return events
    for _stream, entries in response:
        for msg_id, fields in entries:
            raw = fields.get("payload") if isinstance(fields, dict) else None
            if raw is None:
                continue
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError:
                continue
            events.append((str(msg_id), parsed))
    return events


def ack_event(redis_client: Any, stream_key: str, group_name: str, msg_id: str) -> None:
    """Acknowledge a processed message in a consumer group."""
    redis_client.xack(stream_key, group_name, msg_id)
