"""Centralized Redis keys, channels, and state enums shared across services."""

from enum import StrEnum


class BotState(StrEnum):
    NORMAL = "NORMAL"
    COOLDOWN = "COOLDOWN"
    SHADOW_MODE = "SHADOW_MODE"


# Real-time state & risk flags
KEY_BOT_STATE = "bot:state"
KEY_HIGH_IMPACT_PAUSE = "news:high_impact_pause"  # Value: JSON reason, TTL: pause window
KEY_LATEST_SIGNAL = "signal:latest:{symbol}"
KEY_MARKET_SPREAD_BPS = "market:spread_bps:{symbol}"
KEY_FEAR_GREED = "market:fear_greed"  # Value: JSON {"value": int, "classification": str, "ts": iso}
KEY_SEEN_NEWS_HASH = "news:seen:{content_hash}"

# Watchdog heartbeats (TTL-based)
KEY_HEARTBEAT = "heartbeat:{service}"

# Pub/Sub channels (legacy) & Redis Streams (durable with ack/replay)
CHANNEL_NEW_CANDLE = "ch:candle:{symbol}:{timeframe}"
CHANNEL_NEW_SIGNAL = "ch:signal:{symbol}"
CHANNEL_NEWS_ALERT = "ch:news:high_impact"

STREAM_NEW_CANDLE = "stream:candle:{symbol}:{timeframe}"
STREAM_NEW_SIGNAL = "stream:signal:{symbol}"
STREAM_NEWS_ALERT = "stream:news:high_impact"


def heartbeat_key(service: str) -> str:
    return KEY_HEARTBEAT.format(service=service)


def latest_signal_key(symbol: str) -> str:
    return KEY_LATEST_SIGNAL.format(symbol=symbol)


def spread_key(symbol: str) -> str:
    return KEY_MARKET_SPREAD_BPS.format(symbol=symbol)


def seen_news_key(content_hash: str) -> str:
    return KEY_SEEN_NEWS_HASH.format(content_hash=content_hash)


def new_candle_channel(symbol: str, timeframe: str) -> str:
    return CHANNEL_NEW_CANDLE.format(symbol=symbol, timeframe=timeframe)


def new_signal_channel(symbol: str) -> str:
    return CHANNEL_NEW_SIGNAL.format(symbol=symbol)


def candle_stream_key(symbol: str, timeframe: str) -> str:
    return STREAM_NEW_CANDLE.format(symbol=symbol, timeframe=timeframe)


def signal_stream_key(symbol: str) -> str:
    return STREAM_NEW_SIGNAL.format(symbol=symbol)

