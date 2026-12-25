"""Real-time OHLCV price feed and top-of-book spread collector (Binance/Bybit via ccxt)."""

from __future__ import annotations

import argparse
import enum
import json
import logging
import time
from datetime import datetime, timezone
from typing import Any, Sequence

if not hasattr(enum, "StrEnum"):

    class _StrEnum(str, enum.Enum):
        pass

    enum.StrEnum = _StrEnum  # type: ignore[attr-defined]

from shared.config import Settings
from shared.db import beat_heartbeat, connect_postgres, connect_redis
from shared.redis_keys import candle_stream_key, spread_key
from shared.streams import publish_event

logger = logging.getLogger(__name__)

HEARTBEAT_SERVICE = "collector_price"
SPREAD_TTL_SEC = 120
SUPPORTED_EXCHANGES = ("binance", "bybit")

UPSERT_OHLCV_SQL = """
INSERT INTO ohlcv (symbol, timeframe, ts, open, high, low, close, volume)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
ON CONFLICT (symbol, timeframe, ts) DO UPDATE SET
    open = EXCLUDED.open,
    high = EXCLUDED.high,
    low = EXCLUDED.low,
    close = EXCLUDED.close,
    volume = EXCLUDED.volume
"""


def create_exchange(settings: Settings) -> Any:
    """Lazily instantiate a ccxt exchange client honoring exchange & testnet settings."""
    import ccxt

    exchange_id = settings.exchange.strip().lower()
    if exchange_id not in SUPPORTED_EXCHANGES:
        raise ValueError(
            f"Unsupported exchange '{settings.exchange}'. Expected one of {SUPPORTED_EXCHANGES}."
        )

    exchange_cls = getattr(ccxt, exchange_id)
    config: dict[str, Any] = {"enableRateLimit": True}
    if settings.exchange_api_key and settings.exchange_api_secret:
        config["apiKey"] = settings.exchange_api_key
        config["secret"] = settings.exchange_api_secret

    exchange = exchange_cls(config)
    if settings.exchange_testnet:
        exchange.set_sandbox_mode(True)
    return exchange


def compute_spread_bps(bid: float | None, ask: float | None) -> float | None:
    """Compute top-of-book bid-ask spread in basis points: ((ask - bid) / mid) * 10_000."""
    if bid is None or ask is None:
        return None
    bid_f = float(bid)
    ask_f = float(ask)
    if bid_f <= 0.0 or ask_f <= 0.0 or ask_f < bid_f:
        return None
    mid = (ask_f + bid_f) / 2.0
    if mid <= 0.0:
        return None
    return ((ask_f - bid_f) / mid) * 10_000.0


def extract_bid_ask(exchange: Any, symbol: str) -> tuple[float | None, float | None]:
    """Fetch top-of-book bid/ask via fetch_ticker with fetch_order_book fallback."""
    ticker = exchange.fetch_ticker(symbol) or {}
    bid = ticker.get("bid")
    ask = ticker.get("ask")

    if (bid is None or ask is None) and hasattr(exchange, "fetch_order_book"):
        orderbook = exchange.fetch_order_book(symbol, limit=5) or {}
        bids = orderbook.get("bids") or []
        asks = orderbook.get("asks") or []
        if bid is None and bids and bids[0]:
            bid = bids[0][0]
        if ask is None and asks and asks[0]:
            ask = asks[0][0]

    return (
        float(bid) if bid is not None else None,
        float(ask) if ask is not None else None,
    )


def upsert_ohlcv_candles(
    pg_conn: Any,
    symbol: str,
    timeframe: str,
    candles: Sequence[Sequence[float | int]],
) -> int:
    """Upsert ccxt OHLCV rows [ts_ms, open, high, low, close, volume] into PostgreSQL."""
    if not candles:
        return 0

    rows = [
        (
            symbol,
            timeframe,
            datetime.fromtimestamp(float(c[0]) / 1000.0, tz=timezone.utc),
            float(c[1]),
            float(c[2]),
            float(c[3]),
            float(c[4]),
            float(c[5]),
        )
        for c in candles
    ]
    with pg_conn.cursor() as cur:
        cur.executemany(UPSERT_OHLCV_SQL, rows)
    pg_conn.commit()
    return len(rows)


class PriceCollector:
    """Stateful poller tracking closed candles, OHLCV upserts, spread bps, and heartbeats."""

    def __init__(
        self,
        settings: Settings,
        exchange: Any,
        pg_conn: Any,
        redis_client: Any,
        last_closed_ts_ms: int | None = None,
    ) -> None:
        self.settings = settings
        self.exchange = exchange
        self.pg_conn = pg_conn
        self.redis_client = redis_client
        self.last_closed_ts_ms = last_closed_ts_ms

    def poll_once(self) -> dict[str, Any]:
        symbol = self.settings.symbol
        timeframe = self.settings.timeframe

        raw_candles = self.exchange.fetch_ohlcv(symbol, timeframe, limit=5) or []
        candles = sorted(raw_candles, key=lambda row: row[0])
        upserted = upsert_ohlcv_candles(self.pg_conn, symbol, timeframe, candles)

        published_new_candle = False
        if len(candles) >= 2:
            # All candles except the last (still-forming) candle are closed
            closed_candles = candles[:-1]
            if self.last_closed_ts_ms is None:
                to_publish = [closed_candles[-1]]
            else:
                to_publish = [c for c in closed_candles if int(c[0]) > self.last_closed_ts_ms]

            stream = candle_stream_key(symbol, timeframe)
            for closed_candle in to_publish:
                closed_ts_ms = int(closed_candle[0])
                closed_close = float(closed_candle[4])
                self.last_closed_ts_ms = closed_ts_ms
                closed_dt = datetime.fromtimestamp(closed_ts_ms / 1000.0, tz=timezone.utc)
                payload = {
                    "symbol": symbol,
                    "timeframe": timeframe,
                    "ts": closed_dt.isoformat(),
                    "close": closed_close,
                }
                publish_event(self.redis_client, stream, payload)
                published_new_candle = True
                logger.info(
                    "Published closed candle to %s: %s %s ts=%s close=%s",
                    stream,
                    symbol,
                    timeframe,
                    closed_dt.isoformat(),
                    closed_close,
                )

        bid, ask = extract_bid_ask(self.exchange, symbol)
        spread_bps = compute_spread_bps(bid, ask)
        if spread_bps is not None:
            self.redis_client.set(
                spread_key(symbol),
                f"{spread_bps:.4f}",
                ex=SPREAD_TTL_SEC,
            )

        beat_heartbeat(
            self.redis_client,
            HEARTBEAT_SERVICE,
            self.settings.heartbeat_ttl_sec,
        )

        return {
            "upserted": upserted,
            "spread_bps": spread_bps,
            "published_new_candle": published_new_candle,
            "closed_ts_ms": self.last_closed_ts_ms,
        }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time OHLCV and spread collector")
    parser.add_argument(
        "--once",
        action="store_true",
        help="Run a single poll iteration and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    args = parse_args(argv)
    settings = Settings.from_env()

    exchange = create_exchange(settings)
    pg_conn = connect_postgres(settings)
    redis_client = connect_redis(settings)
    collector = PriceCollector(
        settings=settings,
        exchange=exchange,
        pg_conn=pg_conn,
        redis_client=redis_client,
    )

    try:
        if args.once:
            result = collector.poll_once()
            logger.info("Single poll completed: %s", result)
            return

        logger.info(
            "Starting price collector for %s (%s) on %s (testnet=%s, poll=%ss)",
            settings.symbol,
            settings.timeframe,
            settings.exchange,
            settings.exchange_testnet,
            settings.price_poll_sec,
        )
        while True:
            try:
                if getattr(pg_conn, "closed", False):
                    pg_conn = connect_postgres(settings)
                    collector.pg_conn = pg_conn
                collector.poll_once()
            except Exception:
                logger.exception("Error during price collection cycle")
                try:
                    if not getattr(pg_conn, "closed", True):
                        pg_conn.rollback()
                except Exception:
                    logger.debug("Rollback failed after price collector error", exc_info=True)
            time.sleep(max(1, settings.price_poll_sec))
    finally:
        try:
            pg_conn.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
