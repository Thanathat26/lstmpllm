"""Backfill historical OHLCV (Binance), Fear & Greed, and News (CryptoCompare) into Postgres."""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

import httpx

from collector.news_scraper import INSERT_NEWS_RAW_SQL, UPSERT_FEAR_GREED_SQL
from collector.price_ws import UPSERT_OHLCV_SQL
from sentiment_worker.dedup import compute_content_hash
from shared.config import Settings
from shared.db import connect_postgres

logger = logging.getLogger(__name__)

BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
FNG_HISTORY_URL = "https://api.alternative.me/fng/"
CRYPTOCOMPARE_NEWS_URL = "https://min-api.cryptocompare.com/data/v2/news/"


def backfill_fear_greed(pg_conn: Any, days: int = 1500) -> int:
    """Fetch up to `days` of daily Fear & Greed Index from alternative.me."""
    resp = httpx.get(FNG_HISTORY_URL, params={"limit": days}, timeout=20.0)
    resp.raise_for_status()
    rows = resp.json().get("data") or []
    inserted = 0
    with pg_conn.cursor() as cur:
        for item in rows:
            ts = datetime.fromtimestamp(int(item["timestamp"]), tz=timezone.utc)
            val = int(item["value"])
            cls = str(item.get("value_classification") or "")
            cur.execute(UPSERT_FEAR_GREED_SQL, (ts, val, cls))
            inserted += 1
    pg_conn.commit()
    logger.info("Backfilled %d fear_greed rows", inserted)
    return inserted


def backfill_ohlcv(
    pg_conn: Any,
    symbol: str,
    timeframe: str,
    *,
    start_utc: datetime,
    end_utc: datetime,
    delay_sec: float = 0.15,
) -> int:
    """Backfill OHLCV from Binance public klines API between start_utc and end_utc."""
    binance_symbol = symbol.replace("/", "").upper()
    cursor_ms = int(start_utc.timestamp() * 1000)
    end_ms = int(end_utc.timestamp() * 1000)
    total = 0

    with httpx.Client(timeout=20.0) as client:
        while cursor_ms < end_ms:
            resp = client.get(
                BINANCE_KLINES_URL,
                params={
                    "symbol": binance_symbol,
                    "interval": timeframe,
                    "startTime": cursor_ms,
                    "endTime": end_ms,
                    "limit": 1000,
                },
            )
            resp.raise_for_status()
            klines = resp.json()
            if not klines:
                break

            with pg_conn.cursor() as cur:
                for k in klines:
                    ts = datetime.fromtimestamp(int(k[0]) / 1000.0, tz=timezone.utc)
                    cur.execute(
                        UPSERT_OHLCV_SQL,
                        (
                            symbol,
                            timeframe,
                            ts,
                            float(k[1]),
                            float(k[2]),
                            float(k[3]),
                            float(k[4]),
                            float(k[5]),
                        ),
                    )
            pg_conn.commit()
            total += len(klines)
            last_open_ms = int(klines[-1][0])
            if last_open_ms <= cursor_ms:
                break
            cursor_ms = last_open_ms + 1
            if total % 10_000 < 1000:
                logger.info("OHLCV backfill progress: %d rows (up to %s)", total, datetime.fromtimestamp(last_open_ms / 1000.0, tz=timezone.utc).date())
            if delay_sec > 0:
                time.sleep(delay_sec)

    logger.info("Backfilled %d OHLCV rows for %s %s", total, symbol, timeframe)
    return total


def backfill_news_cryptocompare(
    pg_conn: Any,
    *,
    days: int = 180,
    max_items: int = 3000,
    api_key: str = "",
    delay_sec: float = 0.5,
) -> int:
    """Paginate backward through CryptoCompare News API using `lTs`."""
    cutoff_ts = int((datetime.now(timezone.utc) - timedelta(days=days)).timestamp())
    l_ts: int | None = None
    inserted = 0
    seen_pages = 0

    headers = {"authorization": f"Apikey {api_key}"} if api_key else {}
    with httpx.Client(timeout=20.0, headers=headers) as client:
        while inserted < max_items:
            params: dict[str, Any] = {"lang": "EN"}
            if l_ts is not None:
                params["lTs"] = l_ts
            resp = client.get(CRYPTOCOMPARE_NEWS_URL, params=params)
            resp.raise_for_status()
            payload = resp.json()
            articles = payload.get("Data") or []
            if not articles:
                break

            oldest_in_page: int | None = None
            page_inserted = 0
            with pg_conn.cursor() as cur:
                for art in articles:
                    pub_ts = int(art.get("published_on") or 0)
                    if pub_ts <= 0:
                        continue
                    if oldest_in_page is None or pub_ts < oldest_in_page:
                        oldest_in_page = pub_ts
                    if pub_ts < cutoff_ts:
                        continue

                    title = str(art.get("title") or "").strip()
                    url = str(art.get("url") or "").strip()
                    body = str(art.get("body") or "").strip()[:4000]
                    source = str(art.get("source") or "cryptocompare").strip()
                    if not title or not url:
                        continue

                    content_hash = compute_content_hash(title, url)
                    pub_dt = datetime.fromtimestamp(pub_ts, tz=timezone.utc)
                    cur.execute(
                        INSERT_NEWS_RAW_SQL,
                        (content_hash, source, url, title, body, pub_dt),
                    )
                    if cur.rowcount > 0:
                        page_inserted += 1
                        inserted += 1
                        if inserted >= max_items:
                            break
            pg_conn.commit()
            seen_pages += 1
            if oldest_in_page is None or oldest_in_page <= cutoff_ts:
                break
            next_lts = oldest_in_page - 1
            if l_ts is not None and next_lts >= l_ts:
                break
            l_ts = next_lts
            if seen_pages % 10 == 0:
                logger.info(
                    "News backfill progress: %d inserted (oldest=%s)",
                    inserted,
                    datetime.fromtimestamp(oldest_in_page, tz=timezone.utc).date(),
                )
            if delay_sec > 0:
                time.sleep(delay_sec)

    logger.info("Backfilled %d news_raw rows from CryptoCompare", inserted)
    return inserted


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Backfill historical market & news data")
    parser.add_argument("--fng-days", type=int, default=1500, help="Days of Fear & Greed to fetch")
    parser.add_argument("--ohlcv-start", type=str, default="2022-01-01", help="OHLCV start date (YYYY-MM-DD)")
    parser.add_argument("--ohlcv-end", type=str, default="", help="OHLCV end date (YYYY-MM-DD, default=earliest in DB or now)")
    parser.add_argument("--news-days", type=int, default=180, help="Days of CryptoCompare news to fetch")
    parser.add_argument("--news-max", type=int, default=3000, help="Max news articles to insert")
    parser.add_argument("--skip-ohlcv", action="store_true")
    parser.add_argument("--skip-fng", action="store_true")
    parser.add_argument("--skip-news", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    args = parse_args(argv)
    settings = Settings.from_env()
    pg_conn = connect_postgres(settings)

    try:
        if not args.skip_fng:
            backfill_fear_greed(pg_conn, days=args.fng_days)

        if not args.skip_ohlcv:
            start_utc = datetime.fromisoformat(args.ohlcv_start).replace(tzinfo=timezone.utc)
            if args.ohlcv_end:
                end_utc = datetime.fromisoformat(args.ohlcv_end).replace(tzinfo=timezone.utc)
            else:
                with pg_conn.cursor() as cur:
                    cur.execute(
                        "SELECT MIN(ts) FROM ohlcv WHERE symbol = %s AND timeframe = %s",
                        (settings.symbol, settings.timeframe),
                    )
                    row = cur.fetchone()
                end_utc = row[0] if (row and row[0]) else datetime.now(timezone.utc)
            if start_utc < end_utc:
                backfill_ohlcv(pg_conn, settings.symbol, settings.timeframe, start_utc=start_utc, end_utc=end_utc)
            else:
                logger.info("OHLCV already covers from %s; skipping", start_utc.date())

        if not args.skip_news:
            backfill_news_cryptocompare(
                pg_conn,
                days=args.news_days,
                max_items=args.news_max,
                api_key=settings.cryptocompare_api_key,
            )
    finally:
        pg_conn.close()


if __name__ == "__main__":
    main()
