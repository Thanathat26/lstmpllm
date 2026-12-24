"""Environment-driven settings shared across microservices."""

from __future__ import annotations

import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


DEFAULT_RSS_FEEDS = (
    "https://www.coindesk.com/arc/outboundfeeds/rss/",
    "https://cointelegraph.com/rss",
    "https://decrypt.co/feed",
)


@dataclass(frozen=True)
class Settings:
    trading_mode: str = "paper"
    exchange: str = "binance"
    symbol: str = "BTC/USDT"
    timeframe: str = "15m"

    exchange_api_key: str = ""
    exchange_api_secret: str = ""
    exchange_testnet: bool = True

    price_poll_sec: int = 10
    news_poll_sec: int = 180
    sentiment_poll_sec: int = 15
    rss_feeds: tuple[str, ...] = DEFAULT_RSS_FEEDS
    enable_selenium_fallback: bool = False
    cryptocompare_api_key: str = ""

    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"

    postgres_host: str = "postgres"
    postgres_port: int = 5432
    postgres_db: str = "trading_bot"
    postgres_user: str = "trader"
    postgres_password: str = "change_me_strong_password"

    redis_host: str = "redis"
    redis_port: int = 6379
    redis_db: int = 0

    high_impact_pause_minutes: int = 60
    heartbeat_interval_sec: int = 30
    heartbeat_ttl_sec: int = 90

    @property
    def postgres_dsn(self) -> str:
        return (
            f"host={self.postgres_host} port={self.postgres_port} "
            f"dbname={self.postgres_db} user={self.postgres_user} "
            f"password={self.postgres_password}"
        )

    @classmethod
    def from_env(cls) -> Settings:
        raw_feeds = os.getenv("RSS_FEEDS", "").strip()
        feeds = (
            tuple(f.strip() for f in raw_feeds.split(",") if f.strip())
            if raw_feeds
            else DEFAULT_RSS_FEEDS
        )
        return cls(
            trading_mode=os.getenv("TRADING_MODE", "paper").strip().lower(),
            exchange=os.getenv("EXCHANGE", "binance").strip().lower(),
            symbol=os.getenv("SYMBOL", "BTC/USDT").strip(),
            timeframe=os.getenv("TIMEFRAME", "15m").strip(),
            exchange_api_key=os.getenv("EXCHANGE_API_KEY", "").strip(),
            exchange_api_secret=os.getenv("EXCHANGE_API_SECRET", "").strip(),
            exchange_testnet=os.getenv("EXCHANGE_TESTNET", "true").lower() == "true",
            price_poll_sec=int(os.getenv("PRICE_POLL_SEC", "10")),
            news_poll_sec=int(os.getenv("NEWS_POLL_SEC", "180")),
            sentiment_poll_sec=int(os.getenv("SENTIMENT_POLL_SEC", "15")),
            rss_feeds=feeds,
            enable_selenium_fallback=os.getenv("ENABLE_SELENIUM_FALLBACK", "false").lower()
            == "true",
            cryptocompare_api_key=os.getenv("CRYPTOCOMPARE_API_KEY", "").strip(),
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip(),
            postgres_host=os.getenv("POSTGRES_HOST", "postgres").strip(),
            postgres_port=int(os.getenv("POSTGRES_PORT", "5432")),
            postgres_db=os.getenv("POSTGRES_DB", "trading_bot").strip(),
            postgres_user=os.getenv("POSTGRES_USER", "trader").strip(),
            postgres_password=os.getenv("POSTGRES_PASSWORD", "change_me_strong_password"),
            redis_host=os.getenv("REDIS_HOST", "redis").strip(),
            redis_port=int(os.getenv("REDIS_PORT", "6379")),
            redis_db=int(os.getenv("REDIS_DB", "0")),
            high_impact_pause_minutes=int(os.getenv("HIGH_IMPACT_PAUSE_MINUTES", "60")),
            heartbeat_interval_sec=int(os.getenv("HEARTBEAT_INTERVAL_SEC", "30")),
            heartbeat_ttl_sec=int(os.getenv("HEARTBEAT_TTL_SEC", "90")),
        )
