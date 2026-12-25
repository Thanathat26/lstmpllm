"""Rule-based execution state machine: NORMAL / COOLDOWN / SHADOW_MODE (fail-safe)."""

from __future__ import annotations

import logging
from typing import Any

from shared.redis_keys import BotState, KEY_BOT_STATE, KEY_HIGH_IMPACT_PAUSE

logger = logging.getLogger(__name__)


def can_execute_live_order(state: BotState, high_impact_paused: bool) -> bool:
    return state == BotState.NORMAL and not high_impact_paused


def evaluate_circuit_breaker(
    *,
    daily_drawdown_pct: float,
    weekly_drawdown_pct: float,
    consecutive_losses: int,
    max_daily_dd_pct: float = 3.0,
    max_weekly_dd_pct: float = 7.0,
    max_consecutive_losses: int = 3,
) -> tuple[BotState, str]:
    """Deterministic, emotion-free circuit breaker based on drawdown & loss streaks."""
    if weekly_drawdown_pct >= max_weekly_dd_pct:
        return BotState.SHADOW_MODE, f"weekly_dd={weekly_drawdown_pct:.2f}%>={max_weekly_dd_pct:.2f}%"
    if daily_drawdown_pct >= max_daily_dd_pct:
        return BotState.COOLDOWN, f"daily_dd={daily_drawdown_pct:.2f}%>={max_daily_dd_pct:.2f}%"
    if consecutive_losses >= max_consecutive_losses:
        return BotState.COOLDOWN, f"consecutive_losses={consecutive_losses}>={max_consecutive_losses}"
    return BotState.NORMAL, "ok"


def read_execution_gate(redis_client: Any) -> tuple[BotState, bool]:
    """Read (bot_state, high_impact_paused) from Redis.

    Fail-safe: if Redis is unreachable, treat as SHADOW_MODE + paused=True so no
    live/paper order is placed blindly.
    """
    try:
        raw_state = redis_client.get(KEY_BOT_STATE)
        state = BotState(raw_state) if raw_state in {s.value for s in BotState} else BotState.NORMAL
        paused = bool(redis_client.exists(KEY_HIGH_IMPACT_PAUSE))
        return state, paused
    except Exception:
        logger.critical("Redis unreachable when checking execution gate; failing safe (PAUSED)", exc_info=True)
        return BotState.SHADOW_MODE, True
