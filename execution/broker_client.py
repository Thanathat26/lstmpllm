"""Idempotent broker client (local Paper mode default) consuming Redis Streams signals."""

from __future__ import annotations

import json
import logging
import signal
from datetime import datetime, timedelta, timezone
from typing import Any

from execution.risk_engine import calculate_position_size, compute_sl_tp, is_spread_acceptable
from execution.state_machine import can_execute_live_order, read_execution_gate
from shared.config import Settings
from shared.db import beat_heartbeat, connect_postgres, connect_redis
from shared.redis_keys import BotState, signal_stream_key, spread_key
from shared.streams import ack_event, ensure_consumer_group, read_group_events

logger = logging.getLogger(__name__)

SERVICE_NAME = "execution"
CONSUMER_GROUP = "execution_group"
CONSUMER_NAME = "execution_1"

DEFAULT_PAPER_EQUITY = 10_000.0
DEFAULT_RISK_PCT = 1.0
DEFAULT_SL_MULT = 1.5
DEFAULT_TP_MULT = 2.5
DEFAULT_MIN_PROB = 0.55
DEFAULT_MAX_SPREAD_BPS = 15.0
DEFAULT_MAX_SIGNAL_AGE_SEC = 900  # 1 candle (15m)

INSERT_ORDER_SQL = (
    "INSERT INTO orders ("
    "client_order_id, mode, exchange, symbol, side, qty, "
    "entry_price, stop_loss, take_profit, status, exchange_order_id, meta"
    ") VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb) "
    "ON CONFLICT (client_order_id) DO NOTHING"
)


def _parse_utc(ts_str: str) -> datetime | None:
    if not ts_str:
        return None
    dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def decide_side(prob_long: float, prob_short: float, min_prob: float = DEFAULT_MIN_PROB) -> str | None:
    if prob_long >= min_prob and prob_long > prob_short:
        return "BUY"
    if prob_short >= min_prob and prob_short > prob_long:
        return "SELL"
    return None


def process_signal_event(
    pg_conn: Any,
    redis_client: Any,
    settings: Settings,
    event: dict[str, Any],
    *,
    now_utc: datetime | None = None,
    paper_equity: float = DEFAULT_PAPER_EQUITY,
) -> dict[str, Any] | None:
    """Evaluate a signal event against safety gates and record an idempotent paper order."""
    ref_now = now_utc or datetime.now(timezone.utc)
    symbol = str(event.get("symbol") or settings.symbol)
    candle_ts = str(event.get("candle_ts") or "")
    model_version = str(event.get("model_version") or "unknown")
    prob_long = float(event.get("prob_long", 0.0))
    prob_short = float(event.get("prob_short", 0.0))
    close = float(event.get("close", 0.0))
    atr_14 = float(event.get("atr_14", 0.0))

    # 1) Stale signal check
    emitted_dt = _parse_utc(str(event.get("emitted_at") or candle_ts))
    if emitted_dt is None or (ref_now - emitted_dt) > timedelta(seconds=DEFAULT_MAX_SIGNAL_AGE_SEC):
        logger.warning("Discarding stale signal %s ts=%s", symbol, candle_ts)
        return None

    # 2) Direction check
    side = decide_side(prob_long, prob_short)
    if side is None:
        logger.info("Signal below threshold (p_long=%.3f p_short=%.3f); flat", prob_long, prob_short)
        return None

    # 3) State machine & high-impact pause gate (fail-safe)
    state, paused = read_execution_gate(redis_client)
    if not can_execute_live_order(state, paused):
        logger.warning("Execution blocked by gate (state=%s, paused=%s)", state.value, paused)
        return None

    # 4) Spread filter
    raw_spread = redis_client.get(spread_key(symbol))
    spread_bps = float(raw_spread) if raw_spread is not None else None
    if not is_spread_acceptable(spread_bps, DEFAULT_MAX_SPREAD_BPS):
        logger.warning("Execution blocked by spread filter (spread_bps=%s)", spread_bps)
        return None

    # 5) Position sizing & SL/TP
    qty = calculate_position_size(
        equity=paper_equity,
        risk_pct=DEFAULT_RISK_PCT,
        atr=atr_14,
        sl_multiplier=DEFAULT_SL_MULT,
        entry_price=close,
    )
    if qty <= 0:
        logger.warning("Computed qty=0 for %s; skipping order", symbol)
        return None

    stop_loss, take_profit = compute_sl_tp(
        side, close, atr_14, sl_multiplier=DEFAULT_SL_MULT, tp_multiplier=DEFAULT_TP_MULT
    )

    # 6) Mode guard: phase 1 defaults to local paper simulator
    mode = "paper" if settings.trading_mode != "live" or settings.exchange_testnet else "live"
    if mode == "live":
        logger.warning("Live mode requested but not yet enabled; falling back to shadow order")
        mode = "shadow"

    client_order_id = f"{symbol}:{candle_ts}:{model_version}:{side}"
    meta = {
        "prob_long": prob_long,
        "prob_short": prob_short,
        "spread_bps": spread_bps,
        "atr_14": atr_14,
        "state": state.value,
    }

    with pg_conn.cursor() as cur:
        cur.execute(
            INSERT_ORDER_SQL,
            (
                client_order_id,
                mode,
                settings.exchange,
                symbol,
                side,
                qty,
                close,
                stop_loss,
                take_profit,
                "FILLED_PAPER" if mode == "paper" else "SHADOW",
                None,
                json.dumps(meta),
            ),
        )
    pg_conn.commit()

    logger.info(
        "Recorded %s order %s side=%s qty=%s entry=%.2f sl=%.2f tp=%.2f",
        mode,
        client_order_id,
        side,
        qty,
        close,
        stop_loss,
        take_profit,
    )
    return {
        "client_order_id": client_order_id,
        "mode": mode,
        "side": side,
        "qty": qty,
        "entry_price": close,
        "stop_loss": stop_loss,
        "take_profit": take_profit,
    }


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    settings = Settings.from_env()
    stop_flag = False

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_flag
        logger.info("Received signal %d; shutting down %s...", signum, SERVICE_NAME)
        stop_flag = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    pg_conn = connect_postgres(settings)
    redis_client = connect_redis(settings)
    stream_key = signal_stream_key(settings.symbol)
    ensure_consumer_group(redis_client, stream_key, CONSUMER_GROUP)

    try:
        while not stop_flag:
            beat_heartbeat(redis_client, SERVICE_NAME, settings.heartbeat_ttl_sec)
            events = read_group_events(
                redis_client, stream_key, CONSUMER_GROUP, CONSUMER_NAME, count=10, block_ms=5000
            )
            for msg_id, event in events:
                try:
                    if getattr(pg_conn, "closed", False):
                        pg_conn = connect_postgres(settings)
                    process_signal_event(pg_conn, redis_client, settings, event)
                    ack_event(redis_client, stream_key, CONSUMER_GROUP, msg_id)
                except Exception:
                    logger.exception("Error processing signal event %s", msg_id)
                    try:
                        if not getattr(pg_conn, "closed", True):
                            pg_conn.rollback()
                    except Exception:
                        pass
    finally:
        for obj in (pg_conn, redis_client):
            try:
                obj.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
