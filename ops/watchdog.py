"""Service heartbeat monitor and Telegram alerting watchdog."""

from __future__ import annotations

import logging
import os
import signal
import time
from typing import Any

import httpx

from shared.config import Settings
from shared.db import beat_heartbeat, connect_redis
from shared.redis_keys import heartbeat_key

logger = logging.getLogger(__name__)

SERVICE_NAME = "watchdog"
WATCHED_SERVICES: tuple[str, ...] = (
    "collector_price",
    "collector_news",
    "sentiment_worker",
    "ml_inference",
    "execution",
)


def send_telegram_alert(bot_token: str, chat_id: str, message: str) -> bool:
    if not bot_token or not chat_id:
        logger.warning("Telegram not configured; alert=%s", message)
        return False
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    try:
        resp = httpx.post(url, json={"chat_id": chat_id, "text": message}, timeout=10.0)
        resp.raise_for_status()
        return True
    except Exception:
        logger.exception("Failed to send Telegram alert")
        return False


def check_heartbeats_once(
    redis_client: Any,
    services: tuple[str, ...] = WATCHED_SERVICES,
) -> list[str]:
    """Return list of service names whose heartbeat key is missing/expired."""
    missing: list[str] = []
    for svc in services:
        if not redis_client.exists(heartbeat_key(svc)):
            missing.append(svc)
    return missing


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )
    settings = Settings.from_env()
    tg_token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    tg_chat = os.getenv("TELEGRAM_CHAT_ID", "").strip()

    stop_flag = False

    def _handle_signal(signum: int, _frame: Any) -> None:
        nonlocal stop_flag
        logger.info("Received signal %d; shutting down %s...", signum, SERVICE_NAME)
        stop_flag = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    redis_client = connect_redis(settings)
    alerted: set[str] = set()
    try:
        while not stop_flag:
            beat_heartbeat(redis_client, SERVICE_NAME, settings.heartbeat_ttl_sec)
            missing = set(check_heartbeats_once(redis_client))
            newly_down = sorted(missing - alerted)
            recovered = sorted(alerted - missing)

            if newly_down:
                msg = f"[ALERT] Trading-bot services missing heartbeat: {', '.join(newly_down)}"
                logger.error(msg)
                send_telegram_alert(tg_token, tg_chat, msg)
                alerted.update(newly_down)

            if recovered:
                msg = f"[RECOVERED] Trading-bot services back online: {', '.join(recovered)}"
                logger.info(msg)
                send_telegram_alert(tg_token, tg_chat, msg)
                alerted.difference_update(recovered)

            time.sleep(max(5, int(settings.heartbeat_interval_sec)))
    finally:
        try:
            redis_client.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
