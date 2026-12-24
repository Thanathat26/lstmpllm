"""Content hashing and Redis deduplication helpers for scraped news items."""

from __future__ import annotations

import enum
import hashlib
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

# Python <3.11 stdlib compatibility shim before importing shared.redis_keys
if not hasattr(enum, "StrEnum"):

    class _StrEnum(str, enum.Enum):
        pass

    enum.StrEnum = _StrEnum  # type: ignore[attr-defined]

from shared.redis_keys import seen_news_key

DEFAULT_SEEN_TTL_SEC = 604800  # 7 days
TRACKING_QUERY_KEYS = frozenset(
    {
        "ref",
        "ref_src",
        "ref_url",
        "fbclid",
        "gclid",
        "mc_cid",
        "mc_eid",
    }
)


def normalize_title(title: str) -> str:
    """Normalize title by collapsing whitespace and lowercasing."""
    return " ".join((title or "").strip().lower().split())


def _is_tracking_param(key: str) -> bool:
    lowered = key.strip().lower()
    return lowered.startswith("utm_") or lowered in TRACKING_QUERY_KEYS


def normalize_url(url: str) -> str:
    """Normalize URL by lowercasing host/scheme, removing tracking params, and stripping trailing slash."""
    raw = (url or "").strip()
    if not raw:
        return ""

    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    netloc = parts.netloc.lower()
    path = parts.path.rstrip("/")

    filtered_query_pairs = [
        (k, v)
        for k, v in parse_qsl(parts.query, keep_blank_values=True)
        if not _is_tracking_param(k)
    ]
    filtered_query_pairs.sort()
    query = urlencode(filtered_query_pairs, doseq=True)

    # Drop fragment and reconstruct normalized URL
    return urlunsplit((scheme, netloc, path, query, ""))


def compute_content_hash(title: str, url: str) -> str:
    """Compute deterministic 64-char SHA-256 hex digest from normalized title and URL."""
    payload = f"{normalize_title(title)}|{normalize_url(url)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def is_duplicate_in_cache(redis_client: Any, content_hash: str) -> bool:
    """Check whether content_hash is already recorded in Redis seen-news cache."""
    if redis_client is None:
        return False
    return bool(redis_client.exists(seen_news_key(content_hash)))


def mark_seen_in_cache(
    redis_client: Any,
    content_hash: str,
    ttl_sec: int = DEFAULT_SEEN_TTL_SEC,
) -> None:
    """Record content_hash in Redis seen-news cache with TTL (default 7 days)."""
    if redis_client is None:
        return
    redis_client.set(seen_news_key(content_hash), "1", ex=ttl_sec)
