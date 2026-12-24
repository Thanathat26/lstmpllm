"""Rule-based execution state machine: NORMAL / COOLDOWN / SHADOW_MODE."""

from shared.redis_keys import BotState


def can_execute_live_order(state: BotState, high_impact_paused: bool) -> bool:
    return state == BotState.NORMAL and not high_impact_paused
