"""Champion PyTorch LSTM inference worker consuming Redis Streams candles.

Behavior:
- Consumes closed candles from `stream:candle:{symbol}:{timeframe}` via a consumer group.
- Loads the active Champion model from `model_registry` (role='champion').
- If no Champion model is registered or the artifact file is missing: logs and acks
  the candle without emitting any trading signal (no crash-loop).
- Otherwise builds causal features via `feature_pipeline.build_features`, runs 3-class
  inference (0=short, 1=long, 2=flat), persists to `predictions`, and publishes to
  `stream:signal:{symbol}`.
"""

from __future__ import annotations

import json
import logging
import signal
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from ml_engine.feature_pipeline import (
    CLASS_FLAT,
    CLASS_LONG,
    CLASS_SHORT,
    FEATURE_COLUMNS,
    build_features,
)
from shared.config import Settings
from shared.db import beat_heartbeat, connect_postgres, connect_redis
from shared.redis_keys import candle_stream_key, latest_signal_key, signal_stream_key
from shared.streams import ack_event, ensure_consumer_group, publish_event, read_group_events

logger = logging.getLogger(__name__)

SERVICE_NAME = "ml_inference"
CONSUMER_GROUP = "ml_inference_group"
CONSUMER_NAME = "ml_inference_1"
DEFAULT_WINDOW = 48
DEFAULT_LOOKBACK_CANDLES = 200
SIGNAL_TTL_SEC = 1800

SELECT_CHAMPION_SQL = (
    "SELECT version, artifact_path, metrics "
    "FROM model_registry "
    "WHERE role = 'champion' "
    "ORDER BY trained_at DESC "
    "LIMIT 1"
)

SELECT_RECENT_OHLCV_SQL = (
    "SELECT ts, open, high, low, close, volume "
    "FROM ("
    "  SELECT ts, open, high, low, close, volume "
    "  FROM ohlcv "
    "  WHERE symbol = %s AND timeframe = %s AND ts <= %s "
    "  ORDER BY ts DESC LIMIT %s"
    ") sub ORDER BY ts ASC"
)

SELECT_RECENT_FNG_SQL = (
    "SELECT ts, value FROM fear_greed WHERE ts <= %s ORDER BY ts DESC LIMIT 50"
)

SELECT_RECENT_SENTIMENT_SQL = (
    "SELECT published_at, sentiment_score, confidence "
    "FROM news_sentiment "
    "WHERE symbol = %s AND published_at <= %s "
    "ORDER BY published_at DESC LIMIT 50"
)

INSERT_PREDICTION_SQL = (
    "INSERT INTO predictions ("
    "symbol, timeframe, candle_ts, model_version, "
    "prob_long, prob_short, prob_flat, regime"
    ") VALUES (%s, %s, %s, %s, %s, %s, %s, %s) "
    "ON CONFLICT (symbol, timeframe, candle_ts, model_version) DO NOTHING"
)


@dataclass(frozen=True)
class PredictionOutput:
    symbol: str
    timeframe: str
    candle_ts: str
    model_version: str
    prob_long: float
    prob_short: float
    prob_flat: float
    close: float
    atr_14: float
    regime: str = "normal"

    def to_payload(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "candle_ts": self.candle_ts,
            "model_version": self.model_version,
            "prob_long": self.prob_long,
            "prob_short": self.prob_short,
            "prob_flat": self.prob_flat,
            "close": self.close,
            "atr_14": self.atr_14,
            "regime": self.regime,
            "emitted_at": datetime.now(timezone.utc).isoformat(),
        }


class ChampionModelLoader:
    """Loads and caches the Champion PyTorch checkpoint (state_dict + scaler stats)."""

    def __init__(self) -> None:
        self.version: str | None = None
        self.artifact_path: Path | None = None
        self.model: Any = None
        self.x_mean: list[float] | None = None
        self.x_std: list[float] | None = None
        self.window: int = DEFAULT_WINDOW
        self.feature_count: int = len(FEATURE_COLUMNS)

    def refresh(self, pg_conn: Any) -> bool:
        with pg_conn.cursor() as cur:
            cur.execute(SELECT_CHAMPION_SQL)
            row = cur.fetchone()
        if not row:
            return False

        version, artifact_path_str, _metrics = row
        artifact_path = Path(str(artifact_path_str))
        if not artifact_path.exists():
            logger.warning("Champion %s artifact not found at %s", version, artifact_path)
            return False

        if self.version == version and self.model is not None:
            return True

        import torch
        import torch.nn as nn

        ckpt = torch.load(artifact_path, map_location="cpu", weights_only=False)
        input_size = int(ckpt.get("input_size", len(FEATURE_COLUMNS)))
        hidden_size = int(ckpt.get("hidden_size", 64))

        class _LSTM(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.lstm = nn.LSTM(
                    input_size, hidden_size, num_layers=2, batch_first=True, dropout=0.2
                )
                self.head = nn.Sequential(
                    nn.Linear(hidden_size, 32),
                    nn.ReLU(),
                    nn.Dropout(0.2),
                    nn.Linear(32, 3),
                )

            def forward(self, x: Any) -> Any:
                _, (h_n, _) = self.lstm(x)
                return self.head(h_n[-1])

        model = _LSTM()
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
        model.eval()

        self.version = str(version)
        self.artifact_path = artifact_path
        self.model = model
        self.x_mean = ckpt.get("x_mean") if isinstance(ckpt, dict) else None
        self.x_std = ckpt.get("x_std") if isinstance(ckpt, dict) else None
        self.window = int(ckpt.get("window", DEFAULT_WINDOW)) if isinstance(ckpt, dict) else DEFAULT_WINDOW
        self.feature_count = input_size
        logger.info("Loaded Champion model version=%s from %s", self.version, artifact_path)
        return True

    def predict(self, feature_matrix: list[tuple[float, ...]]) -> tuple[float, float, float]:
        """Return (prob_short, prob_long, prob_flat) from the last `window` feature rows."""
        import torch

        window_rows = feature_matrix[-self.window :]
        trimmed = [list(r[: self.feature_count]) for r in window_rows]
        if self.x_mean is not None and self.x_std is not None:
            trimmed = [
                [(v - m) / (s if s > 0 else 1e-9) for v, m, s in zip(row, self.x_mean, self.x_std)]
                for row in trimmed
            ]

        tensor = torch.tensor([trimmed], dtype=torch.float32)
        with torch.no_grad():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=-1)[0].tolist()
        return float(probs[CLASS_SHORT]), float(probs[CLASS_LONG]), float(probs[CLASS_FLAT])


def process_candle_event(
    pg_conn: Any,
    redis_client: Any,
    loader: ChampionModelLoader,
    settings: Settings,
    event: dict[str, Any],
) -> PredictionOutput | None:
    """Run inference for a single closed candle event. Returns None if no model or insufficient data."""
    symbol = str(event.get("symbol") or settings.symbol)
    timeframe = str(event.get("timeframe") or settings.timeframe)
    candle_ts = str(event.get("ts") or "")
    if not candle_ts:
        logger.warning("Skipping candle event missing ts: %s", event)
        return None

    if not loader.refresh(pg_conn):
        logger.info("No Champion model available; skipping signal for %s %s %s", symbol, timeframe, candle_ts)
        return None

    with pg_conn.cursor() as cur:
        cur.execute(SELECT_RECENT_OHLCV_SQL, (symbol, timeframe, candle_ts, DEFAULT_LOOKBACK_CANDLES))
        ohlcv_rows = [
            {"ts": r[0], "open": r[1], "high": r[2], "low": r[3], "close": r[4], "volume": r[5]}
            for r in cur.fetchall()
        ]
        cur.execute(SELECT_RECENT_FNG_SQL, (candle_ts,))
        fng_rows = [{"ts": r[0], "value": r[1]} for r in cur.fetchall()]
        cur.execute(SELECT_RECENT_SENTIMENT_SQL, (symbol, candle_ts))
        sent_rows = [
            {"published_at": r[0], "sentiment_score": r[1], "confidence": r[2]}
            for r in cur.fetchall()
        ]

    feat_rows = build_features(ohlcv_rows, fear_greed_rows=fng_rows, sentiment_rows=sent_rows)
    if len(feat_rows) < loader.window:
        logger.info(
            "Insufficient feature rows (%d < %d) for %s %s %s",
            len(feat_rows),
            loader.window,
            symbol,
            timeframe,
            candle_ts,
        )
        return None

    prob_short, prob_long, prob_flat = loader.predict([r.features for r in feat_rows])
    latest = feat_rows[-1]
    out = PredictionOutput(
        symbol=symbol,
        timeframe=timeframe,
        candle_ts=latest.ts.isoformat(),
        model_version=loader.version or "unknown",
        prob_long=prob_long,
        prob_short=prob_short,
        prob_flat=prob_flat,
        close=latest.close,
        atr_14=latest.atr_14,
    )

    with pg_conn.cursor() as cur:
        cur.execute(
            INSERT_PREDICTION_SQL,
            (
                out.symbol,
                out.timeframe,
                out.candle_ts,
                out.model_version,
                out.prob_long,
                out.prob_short,
                out.prob_flat,
                out.regime,
            ),
        )
    pg_conn.commit()

    payload = out.to_payload()
    redis_client.set(latest_signal_key(symbol), json.dumps(payload), ex=SIGNAL_TTL_SEC)
    publish_event(redis_client, signal_stream_key(symbol), payload)
    logger.info(
        "Emitted signal %s %s ts=%s p_long=%.3f p_short=%.3f p_flat=%.3f ver=%s",
        symbol,
        timeframe,
        out.candle_ts,
        out.prob_long,
        out.prob_short,
        out.prob_flat,
        out.model_version,
    )
    return out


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
    stream_key = candle_stream_key(settings.symbol, settings.timeframe)
    ensure_consumer_group(redis_client, stream_key, CONSUMER_GROUP)
    loader = ChampionModelLoader()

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
                    process_candle_event(pg_conn, redis_client, loader, settings, event)
                    ack_event(redis_client, stream_key, CONSUMER_GROUP, msg_id)
                except Exception:
                    logger.exception("Error processing candle event %s", msg_id)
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
