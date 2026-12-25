"""Gemini API structured JSON sentiment worker and historical batch processor."""

from __future__ import annotations

import argparse
import enum
import json
import logging
import math
import re
import signal
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Sequence

# Python <3.11 stdlib compatibility shim before importing shared.redis_keys / shared.db
if not hasattr(enum, "StrEnum"):

    class _StrEnum(str, enum.Enum):
        pass

    enum.StrEnum = _StrEnum  # type: ignore[attr-defined]

from shared.config import Settings
from shared.db import beat_heartbeat, connect_postgres, connect_redis
from shared.redis_keys import CHANNEL_NEWS_ALERT, KEY_HIGH_IMPACT_PAUSE

logger = logging.getLogger("sentiment_worker")

SERVICE_NAME = "sentiment_worker"
VALID_IMPACT_LEVELS = ("LOW", "MEDIUM", "HIGH")
VALID_EVENT_TYPES = (
    "war",
    "pandemic",
    "macro",
    "regulation",
    "exchange_risk",
    "general",
)
MAX_SUMMARY_LEN = 280
MAX_BODY_CHARS_IN_PROMPT = 900
HIGH_IMPACT_MIN_CONFIDENCE = 0.7

MAX_NEWS_ATTEMPTS = 5
CLAIM_TIMEOUT_MINUTES = 10

# Short transaction: claim rows (attempts+1, claimed_at) and commit BEFORE calling the LLM,
# so row locks are never held during slow API calls. Poison rows stop after MAX_NEWS_ATTEMPTS.
CLAIM_UNPROCESSED_NEWS_SQL = (
    "UPDATE news_raw n SET attempts = n.attempts + 1, claimed_at = NOW() "
    "FROM ("
    "  SELECT id FROM news_raw "
    "  WHERE processed = FALSE "
    f"    AND attempts < {MAX_NEWS_ATTEMPTS} "
    f"    AND (claimed_at IS NULL OR claimed_at < NOW() - INTERVAL '{CLAIM_TIMEOUT_MINUTES} minutes') "
    "  ORDER BY published_at ASC "
    "  LIMIT %s "
    "  FOR UPDATE SKIP LOCKED"
    ") c "
    "WHERE n.id = c.id "
    "RETURNING n.id, n.title, n.body, n.source, n.published_at"
)

RELEASE_FAILED_NEWS_SQL = (
    "UPDATE news_raw SET claimed_at = NULL, last_error = %s WHERE id = ANY(%s)"
)

INSERT_NEWS_SENTIMENT_SQL = (
    "INSERT INTO news_sentiment ("
    "news_id, symbol, sentiment_score, confidence, impact_level, "
    "event_type, summary, raw_json, published_at"
    ") "
    "VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s) "
    "ON CONFLICT (news_id) DO NOTHING"
)

MARK_NEWS_PROCESSED_SQL = (
    "UPDATE news_raw SET processed = TRUE, claimed_at = NULL, last_error = NULL "
    "WHERE id = ANY(%s)"
)

_SENTIMENT_ITEM_PROPERTIES: dict[str, Any] = {
    "sentiment_score": {
        "type": "NUMBER",
        "description": "Directional crypto sentiment score from -1.0 (very bearish) to 1.0 (very bullish).",
    },
    "confidence": {
        "type": "NUMBER",
        "description": "Model confidence in the assessment from 0.0 to 1.0.",
    },
    "impact_level": {
        "type": "STRING",
        "enum": list(VALID_IMPACT_LEVELS),
        "description": "Market impact severity: LOW, MEDIUM, or HIGH.",
    },
    "event_type": {
        "type": "STRING",
        "enum": list(VALID_EVENT_TYPES),
        "description": "Primary event category.",
    },
    "summary": {
        "type": "STRING",
        "description": "Concise one-sentence summary (max 280 characters).",
    },
}

SINGLE_SENTIMENT_SCHEMA: dict[str, Any] = {
    "type": "OBJECT",
    "properties": dict(_SENTIMENT_ITEM_PROPERTIES),
    "required": [
        "sentiment_score",
        "confidence",
        "impact_level",
        "event_type",
        "summary",
    ],
}

BATCH_SENTIMENT_SCHEMA: dict[str, Any] = {
    "type": "ARRAY",
    "items": {
        "type": "OBJECT",
        "properties": {
            "news_id": {
                "type": "INTEGER",
                "description": "Exact news_id integer copied from the input item.",
            },
            **_SENTIMENT_ITEM_PROPERTIES,
        },
        "required": [
            "news_id",
            "sentiment_score",
            "confidence",
            "impact_level",
            "event_type",
            "summary",
        ],
    },
}


class SentimentValidationError(ValueError):
    """Raised when Gemini JSON output cannot be parsed or lacks required numeric fields."""


@dataclass(frozen=True)
class NewsItem:
    id: int
    title: str
    body: str = ""
    source: str = ""
    published_at: datetime | None = None


@dataclass(frozen=True)
class SentimentResult:
    sentiment_score: float
    confidence: float
    impact_level: str
    event_type: str
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "sentiment_score": self.sentiment_score,
            "confidence": self.confidence,
            "impact_level": self.impact_level,
            "event_type": self.event_type,
            "summary": self.summary,
        }


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _coerce_finite_float(raw_value: Any, field_name: str) -> float:
    if isinstance(raw_value, bool) or raw_value is None:
        raise SentimentValidationError(f"Invalid or missing {field_name}: {raw_value!r}")
    try:
        num = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise SentimentValidationError(
            f"Non-numeric {field_name}: {raw_value!r}"
        ) from exc
    if math.isnan(num) or math.isinf(num):
        raise SentimentValidationError(f"Non-finite {field_name}: {raw_value!r}")
    return num


def validate_sentiment_payload(payload: Any) -> SentimentResult:
    """Validate and clamp a single sentiment dictionary without external schema deps."""
    if not isinstance(payload, dict):
        raise SentimentValidationError(
            f"Expected JSON object for sentiment item, got {type(payload).__name__}"
        )

    if "sentiment_score" not in payload:
        raise SentimentValidationError("Missing required field 'sentiment_score'")
    if "confidence" not in payload:
        raise SentimentValidationError("Missing required field 'confidence'")

    raw_score = _coerce_finite_float(payload.get("sentiment_score"), "sentiment_score")
    raw_conf = _coerce_finite_float(payload.get("confidence"), "confidence")

    sentiment_score = round(_clamp(raw_score, -1.0, 1.0), 6)
    confidence = round(_clamp(raw_conf, 0.0, 1.0), 6)

    raw_impact = str(payload.get("impact_level") or "").strip().upper()
    impact_level = raw_impact if raw_impact in VALID_IMPACT_LEVELS else "LOW"

    raw_event = str(payload.get("event_type") or "").strip().lower()
    event_type = raw_event if raw_event in VALID_EVENT_TYPES else "general"

    raw_summary = payload.get("summary")
    summary_text = "" if raw_summary is None else " ".join(str(raw_summary).strip().split())
    summary = summary_text[:MAX_SUMMARY_LEN]

    return SentimentResult(
        sentiment_score=sentiment_score,
        confidence=confidence,
        impact_level=impact_level,
        event_type=event_type,
        summary=summary,
    )


_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


def _loads_json_payload(raw_response: Any) -> Any:
    if isinstance(raw_response, (dict, list)):
        return raw_response
    if not isinstance(raw_response, str):
        raise SentimentValidationError(
            f"Unsupported LLM response type: {type(raw_response).__name__}"
        )
    cleaned = raw_response.strip()
    fence_match = _CODE_FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    if not cleaned:
        raise SentimentValidationError("Empty JSON response from Gemini")
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise SentimentValidationError(f"Malformed JSON from Gemini: {exc}") from exc


def parse_single_response(raw_response: Any) -> SentimentResult:
    """Parse and validate a single-item Gemini structured JSON response."""
    decoded = _loads_json_payload(raw_response)
    if isinstance(decoded, list):
        if len(decoded) != 1:
            raise SentimentValidationError(
                f"Expected single JSON object, got array of length {len(decoded)}"
            )
        decoded = decoded[0]
    return validate_sentiment_payload(decoded)


def parse_batch_response(
    raw_response: Any,
    expected_ids: Sequence[int],
    *,
    strict: bool = False,
) -> dict[int, SentimentResult]:
    """Parse and validate a multi-item Gemini JSON array response keyed by news_id."""
    decoded = _loads_json_payload(raw_response)
    if isinstance(decoded, dict):
        # Support optional wrapper keys like {"items": [...]} or {"results": [...]}
        for key in ("items", "results", "data"):
            if isinstance(decoded.get(key), list):
                decoded = decoded[key]
                break
        else:
            if len(expected_ids) == 1:
                decoded = [decoded]
            else:
                raise SentimentValidationError(
                    "Expected JSON array for batch sentiment response"
                )

    if not isinstance(decoded, list):
        raise SentimentValidationError(
            f"Expected JSON array for batch response, got {type(decoded).__name__}"
        )

    expected_set = set(expected_ids)
    results_by_id: dict[int, SentimentResult] = {}

    all_lack_id = all(
        isinstance(entry, dict) and "news_id" not in entry for entry in decoded
    )
    use_positional = all_lack_id and len(decoded) == len(expected_ids)

    for idx, entry in enumerate(decoded):
        if not isinstance(entry, dict):
            if strict:
                raise SentimentValidationError(
                    f"Batch element at index {idx} is not an object"
                )
            logger.warning("Skipping non-object batch element at index %d", idx)
            continue

        target_id: int | None = None
        if use_positional:
            target_id = expected_ids[idx]
        elif "news_id" in entry:
            try:
                candidate_id = int(entry["news_id"])
            except (TypeError, ValueError):
                candidate_id = None
            if candidate_id in expected_set:
                target_id = candidate_id

        if target_id is None and idx < len(expected_ids) and expected_ids[idx] not in results_by_id:
            # Positional fallback when news_id was mangled but slot is unclaimed
            if "news_id" not in entry:
                target_id = expected_ids[idx]

        if target_id is None:
            if strict:
                raise SentimentValidationError(
                    f"Unrecognized or missing news_id in batch element at index {idx}"
                )
            logger.warning("Skipping batch element at index %d with unmatched news_id", idx)
            continue

        try:
            results_by_id[target_id] = validate_sentiment_payload(entry)
        except SentimentValidationError:
            if strict:
                raise
            logger.warning("Invalid sentiment fields for news_id=%s in batch", target_id)

    return results_by_id


def _coerce_news_item(item: NewsItem | dict[str, Any], fallback_id: int = 0) -> NewsItem:
    if isinstance(item, NewsItem):
        return item
    if isinstance(item, dict):
        raw_id = item.get("id", item.get("news_id", fallback_id))
        return NewsItem(
            id=int(raw_id),
            title=str(item.get("title") or ""),
            body=str(item.get("body") or ""),
            source=str(item.get("source") or ""),
            published_at=_ensure_utc_datetime(item.get("published_at")),
        )
    raise TypeError(f"Unsupported news item type: {type(item).__name__}")


def _is_retryable_error(exc: BaseException) -> bool:
    for attr in ("code", "status_code", "http_status"):
        val = getattr(exc, attr, None)
        if isinstance(val, int) and (val == 429 or 500 <= val <= 599):
            return True
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    msg = f"{type(exc).__name__}: {exc}".lower()
    retry_markers = (
        "429",
        "rate limit",
        "rate_limit",
        "resource_exhausted",
        "quota",
        "500",
        "502",
        "503",
        "504",
        "unavailable",
        "overloaded",
        "deadline",
        "timed out",
        "timeout",
    )
    return any(marker in msg for marker in retry_markers)


def build_single_prompt(item: NewsItem, symbol: str) -> str:
    body_snippet = (item.body or "").strip()[:MAX_BODY_CHARS_IN_PROMPT]
    return (
        f"Analyze the following crypto/macro news item for trading impact on {symbol}.\n"
        "Return strict JSON matching the schema. Use impact_level='HIGH' ONLY for major "
        "market-moving shocks (e.g., ETF approvals/bans, major exchange insolvency/hack, "
        "central bank shock, war/pandemic escalation, sweeping regulation).\n\n"
        f"Source: {item.source or 'unknown'}\n"
        f"Title: {item.title}\n"
        f"Body: {body_snippet}\n"
    )


def build_batch_prompt(items: Sequence[NewsItem], symbol: str) -> str:
    serialized_items = [
        {
            "news_id": item.id,
            "source": item.source or "unknown",
            "title": item.title,
            "body": (item.body or "").strip()[:MAX_BODY_CHARS_IN_PROMPT],
        }
        for item in items
    ]
    return (
        f"Analyze each news item below for trading sentiment and market impact on {symbol}.\n"
        "Return a JSON array with one object per input item, copying each exact `news_id`.\n"
        "Reserve impact_level='HIGH' ONLY for major market-moving shocks (e.g., ETF ruling, "
        "exchange hack/insolvency, sovereign/central-bank shock, war/pandemic escalation, "
        "major regulatory ban).\n\n"
        f"Input items JSON:\n{json.dumps(serialized_items, ensure_ascii=False)}"
    )


class GeminiSentimentExtractor:
    """External Gemini API structured JSON extractor with batching, retries, and DI."""

    def __init__(
        self,
        api_key: str = "",
        model: str = "gemini-2.5-flash",
        symbol: str = "BTC/USDT",
        *,
        client: Any = None,
        generate_fn: Callable[[str, dict[str, Any]], Any] | None = None,
        max_retries: int = 3,
        base_backoff_sec: float = 1.0,
        max_batch_size: int = 20,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.symbol = symbol
        self._client = client
        self._generate_fn = generate_fn
        self.max_retries = max(0, int(max_retries))
        self.base_backoff_sec = max(0.0, float(base_backoff_sec))
        self.max_batch_size = max(1, int(max_batch_size))
        self._sleep_fn = sleep_fn

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if not self.api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is empty and no custom Gemini client/generate_fn was provided."
            )
        # Lazy import so unit tests run on 8GB host without google-genai installed
        from google import genai

        self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _call_model_once(self, prompt: str, schema: dict[str, Any]) -> Any:
        if self._generate_fn is not None:
            return self._generate_fn(prompt, schema)

        client = self._get_client()
        response = client.models.generate_content(
            model=self.model,
            contents=prompt,
            config={
                "response_mime_type": "application/json",
                "response_schema": schema,
                "temperature": 0.1,
            },
        )
        text = getattr(response, "text", None)
        if text is not None:
            return text
        return response

    def _invoke_with_retry(self, prompt: str, schema: dict[str, Any]) -> Any:
        attempt = 0
        while True:
            try:
                return self._call_model_once(prompt, schema)
            except Exception as exc:
                if attempt >= self.max_retries or not _is_retryable_error(exc):
                    raise
                delay = self.base_backoff_sec * (2 ** attempt)
                logger.warning(
                    "Gemini rate-limit/transient error (attempt %d/%d): %s; sleeping %.2fs",
                    attempt + 1,
                    self.max_retries,
                    exc,
                    delay,
                )
                self._sleep_fn(delay)
                attempt += 1

    def extract_one(self, item: NewsItem | dict[str, Any]) -> SentimentResult:
        """Extract validated sentiment for a single news item."""
        coerced = _coerce_news_item(item)
        prompt = build_single_prompt(coerced, self.symbol)
        raw = self._invoke_with_retry(prompt, SINGLE_SENTIMENT_SCHEMA)
        return parse_single_response(raw)

    def _extract_chunk(self, chunk: Sequence[NewsItem]) -> list[SentimentResult]:
        expected_ids = [item.id for item in chunk]
        prompt = build_batch_prompt(chunk, self.symbol)

        parsed_by_id: dict[int, SentimentResult] = {}
        try:
            raw = self._invoke_with_retry(prompt, BATCH_SENTIMENT_SCHEMA)
            parsed_by_id = parse_batch_response(raw, expected_ids, strict=False)
        except SentimentValidationError as exc:
            if len(chunk) == 1:
                raise
            logger.warning(
                "Batch JSON parse failed for %d items (%s); falling back to single-item calls",
                len(chunk),
                exc,
            )

        ordered_results: list[SentimentResult] = []
        for item in chunk:
            res = parsed_by_id.get(item.id)
            if res is None:
                res = self.extract_one(item)
            ordered_results.append(res)
        return ordered_results

    def extract_batch(
        self, items: Sequence[NewsItem | dict[str, Any]]
    ) -> list[SentimentResult]:
        """Extract sentiments for multiple items using batched structured JSON prompts."""
        if not items:
            return []

        normalized = [
            _coerce_news_item(item, fallback_id=idx + 1)
            for idx, item in enumerate(items)
        ]

        all_results: list[SentimentResult] = []
        for start in range(0, len(normalized), self.max_batch_size):
            chunk = normalized[start : start + self.max_batch_size]
            all_results.extend(self._extract_chunk(chunk))
        return all_results


def _ensure_utc_datetime(value: datetime | str | None) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.endswith("Z") or text.endswith("z"):
            text = text[:-1] + "+00:00"
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    raise TypeError(f"Unsupported timestamp type: {type(value).__name__}")


def is_news_fresh(
    published_at: datetime | str | None,
    max_age_minutes: int,
    now_utc: datetime | None = None,
) -> bool:
    """Return True only when published_at is at most max_age_minutes old relative to now_utc."""
    pub_utc = _ensure_utc_datetime(published_at)
    if pub_utc is None:
        return False
    ref_utc = _ensure_utc_datetime(now_utc) or datetime.now(timezone.utc)
    age = ref_utc - pub_utc
    return age <= timedelta(minutes=max_age_minutes)


def should_trigger_high_impact_pause(
    result: SentimentResult,
    published_at: datetime | str | None,
    *,
    backfill_mode: bool,
    high_impact_pause_minutes: int,
    min_confidence: float = HIGH_IMPACT_MIN_CONFIDENCE,
    now_utc: datetime | None = None,
) -> bool:
    """Guard live trading pause flag against historical backfill and stale news."""
    if backfill_mode:
        return False
    if result.impact_level != "HIGH" or result.confidence < min_confidence:
        return False
    return is_news_fresh(
        published_at=published_at,
        max_age_minutes=high_impact_pause_minutes,
        now_utc=now_utc,
    )


def _row_to_news_item(row: Any) -> NewsItem:
    if isinstance(row, dict):
        return _coerce_news_item(row)
    news_id, title, body, source, published_at = row
    return NewsItem(
        id=int(news_id),
        title=str(title or ""),
        body=str(body or ""),
        source=str(source or ""),
        published_at=_ensure_utc_datetime(published_at),
    )


def _emit_high_impact_alert(
    redis_client: Any,
    item: NewsItem,
    result: SentimentResult,
    settings: Settings,
    now_utc: datetime,
) -> None:
    pub_utc = _ensure_utc_datetime(item.published_at)
    window_sec = int(settings.high_impact_pause_minutes) * 60
    age_sec = int((now_utc - pub_utc).total_seconds()) if pub_utc else 0
    # Pause window is anchored to publish time, not detection time.
    ttl_sec = max(60, window_sec - max(0, age_sec))
    payload = json.dumps(
        {
            "news_id": item.id,
            "symbol": settings.symbol,
            "title": item.title,
            "source": item.source,
            "sentiment_score": result.sentiment_score,
            "confidence": result.confidence,
            "impact_level": result.impact_level,
            "event_type": result.event_type,
            "summary": result.summary,
            "published_at": pub_utc.isoformat() if pub_utc else None,
            "triggered_at": now_utc.isoformat(),
        }
    )
    redis_client.set(KEY_HIGH_IMPACT_PAUSE, payload, ex=ttl_sec)
    redis_client.publish(CHANNEL_NEWS_ALERT, payload)
    logger.warning(
        "HIGH IMPACT NEWS PAUSE set for %ds (news_id=%d, event_type=%s, conf=%.2f): %s",
        ttl_sec,
        item.id,
        result.event_type,
        result.confidence,
        item.title,
    )


def process_pending_batch(
    conn: Any,
    extractor: GeminiSentimentExtractor,
    settings: Settings,
    *,
    redis_client: Any = None,
    batch_size: int = 15,
    backfill_mode: bool = False,
    now_utc: datetime | None = None,
) -> int:
    """Atomically fetch, score, insert sentiments, mark processed, and trigger live alerts."""
    effective_batch_size = max(1, int(batch_size))
    items: list[NewsItem] = []
    results: list[SentimentResult] = []
    ref_now = _ensure_utc_datetime(now_utc) or datetime.now(timezone.utc)

    # 1) Claim (short tx)
    try:
        with conn.cursor() as cur:
            cur.execute(CLAIM_UNPROCESSED_NEWS_SQL, (effective_batch_size,))
            rows = cur.fetchall()
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    if not rows:
        return 0

    items = [_row_to_news_item(row) for row in rows]
    claimed_ids = [item.id for item in items]

    # 2) LLM call outside any transaction
    try:
        results = extractor.extract_batch(items)
        if len(results) != len(items):
            raise SentimentValidationError(
                f"Extractor returned {len(results)} results for {len(items)} items"
            )
    except Exception as exc:
        try:
            with conn.cursor() as cur:
                cur.execute(RELEASE_FAILED_NEWS_SQL, (str(exc)[:500], claimed_ids))
            conn.commit()
        except Exception:
            conn.rollback()
        raise

    # 3) Persist results (short tx)
    try:
        with conn.cursor() as cur:
            for item, res in zip(items, results):
                pub_at = _ensure_utc_datetime(item.published_at) or ref_now
                raw_json = json.dumps(res.to_dict())
                cur.execute(
                    INSERT_NEWS_SENTIMENT_SQL,
                    (
                        item.id,
                        settings.symbol,
                        res.sentiment_score,
                        res.confidence,
                        res.impact_level,
                        res.event_type,
                        res.summary,
                        raw_json,
                        pub_at,
                    ),
                )

            processed_ids = [item.id for item in items]
            cur.execute(MARK_NEWS_PROCESSED_SQL, (processed_ids,))

        conn.commit()
    except Exception:
        conn.rollback()
        raise

    if redis_client is not None and not backfill_mode:
        for item, res in zip(items, results):
            if should_trigger_high_impact_pause(
                res,
                item.published_at,
                backfill_mode=backfill_mode,
                high_impact_pause_minutes=settings.high_impact_pause_minutes,
                now_utc=ref_now,
            ):
                try:
                    _emit_high_impact_alert(redis_client, item, res, settings, ref_now)
                except Exception:
                    logger.critical(
                        "FAILED to set HIGH IMPACT pause in Redis (news_id=%d): %s",
                        item.id,
                        item.title,
                        exc_info=True,
                    )

    return len(items)


def run_backfill(
    conn: Any,
    extractor: GeminiSentimentExtractor,
    settings: Settings,
    *,
    batch_size: int = 15,
    max_items: int = 0,
    rpm_delay: float = 2.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Process historical unprocessed news_raw rows in batches without setting Redis pause flags."""
    total_processed = 0
    cap = max(0, int(max_items))
    base_batch = max(1, int(batch_size))
    delay_sec = max(0.0, float(rpm_delay))

    while True:
        if cap > 0:
            remaining = cap - total_processed
            if remaining <= 0:
                break
            step_size = min(base_batch, remaining)
        else:
            step_size = base_batch

        count = process_pending_batch(
            conn,
            extractor,
            settings,
            redis_client=None,
            batch_size=step_size,
            backfill_mode=True,
        )
        if count == 0:
            break

        total_processed += count
        logger.info(
            "Backfill batch processed %d items (total=%d)", count, total_processed
        )

        if cap > 0 and total_processed >= cap:
            break
        if delay_sec > 0:
            sleep_fn(delay_sec)

    return total_processed


def run_live_worker(
    conn: Any,
    redis_client: Any,
    extractor: GeminiSentimentExtractor,
    settings: Settings,
    *,
    batch_size: int = 15,
    once: bool = False,
    stop_requested: Callable[[], bool] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> int:
    """Run live sentiment daemon loop (or single pass when once=True)."""
    total_processed = 0
    should_stop = stop_requested or (lambda: False)

    while not should_stop():
        beat_heartbeat(redis_client, SERVICE_NAME, settings.heartbeat_ttl_sec)
        try:
            count = process_pending_batch(
                conn,
                extractor,
                settings,
                redis_client=redis_client,
                batch_size=batch_size,
                backfill_mode=False,
            )
            total_processed += count
            if count > 0:
                logger.info("Processed %d live news items", count)
        except Exception:
            if once:
                raise
            logger.exception("Error processing live sentiment batch; retrying next poll")
            if getattr(conn, "closed", False):
                try:
                    conn = connect_postgres(settings)
                    logger.info("Reconnected to PostgreSQL")
                except Exception:
                    logger.exception("PostgreSQL reconnect failed")

        if once or should_stop():
            break
        sleep_fn(max(1, int(settings.sentiment_poll_sec)))

    return total_processed


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Gemini structured JSON sentiment worker and historical batch processor."
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single batch iteration and exit.",
    )
    parser.add_argument(
        "--backfill",
        action="store_true",
        help="Historical backfill mode: loop batches until empty/max-items, never triggering live Redis pause.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=15,
        help="Maximum number of news items per Gemini batch prompt (default: 15).",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=0,
        help="Maximum total items to process in --backfill mode (0 = unlimited).",
    )
    parser.add_argument(
        "--rpm-delay",
        type=float,
        default=2.0,
        help="Delay in seconds between batches in --backfill mode to respect API rate limits.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    args = build_arg_parser().parse_args(argv)
    settings = Settings.from_env()

    stop_flag = False

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_flag
        logger.info("Received signal %d; shutting down sentiment worker...", signum)
        stop_flag = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    extractor = GeminiSentimentExtractor(
        api_key=settings.gemini_api_key,
        model=settings.gemini_model,
        symbol=settings.symbol,
        max_batch_size=max(1, args.batch_size),
    )

    conn = connect_postgres(settings)
    redis_client = None
    try:
        if args.backfill:
            total = run_backfill(
                conn,
                extractor,
                settings,
                batch_size=args.batch_size,
                max_items=args.max_items,
                rpm_delay=args.rpm_delay,
            )
            logger.info("Backfill complete: total_processed=%d", total)
        else:
            redis_client = connect_redis(settings)
            run_live_worker(
                conn,
                redis_client,
                extractor,
                settings,
                batch_size=args.batch_size,
                once=args.once,
                stop_requested=lambda: stop_flag,
            )
    finally:
        try:
            conn.close()
        except Exception:
            pass
        if redis_client is not None and hasattr(redis_client, "close"):
            try:
                redis_client.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
