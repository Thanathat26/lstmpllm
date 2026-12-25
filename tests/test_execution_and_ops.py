"""Unit tests for execution risk engine, fail-safe gate, and Champion/Challenger gate."""

from __future__ import annotations

import unittest

from execution.risk_engine import (
    calculate_position_size,
    compute_sl_tp,
    effective_risk_pct,
    is_spread_acceptable,
)
from execution.state_machine import (
    can_execute_live_order,
    evaluate_circuit_breaker,
    read_execution_gate,
)
from ops.retrain_job import should_promote_challenger
from shared.redis_keys import BotState


class _BrokenRedis:
    def get(self, _key: str):
        raise ConnectionError("redis down")

    def exists(self, _key: str):
        raise ConnectionError("redis down")


class PipelineSafetyTests(unittest.TestCase):
    def test_position_size_caps_notional_and_rounds_lot_step(self) -> None:
        qty = calculate_position_size(
            equity=10_000.0,
            risk_pct=1.0,
            atr=10.0,
            sl_multiplier=1.5,
            entry_price=50_000.0,
            max_notional_pct=0.25,
            lot_step=0.001,
        )
        # Max notional = 2500 / 50000 = 0.05; floored to 0.001
        self.assertEqual(qty, 0.05)

    def test_sl_tp_directions(self) -> None:
        sl, tp = compute_sl_tp("BUY", 100.0, 2.0, sl_multiplier=1.5, tp_multiplier=2.5)
        self.assertEqual((sl, tp), (97.0, 105.0))
        sl_s, tp_s = compute_sl_tp("SELL", 100.0, 2.0, sl_multiplier=1.5, tp_multiplier=2.5)
        self.assertEqual((sl_s, tp_s), (103.0, 95.0))

    def test_spread_filter(self) -> None:
        self.assertTrue(is_spread_acceptable(5.0, 15.0))
        self.assertFalse(is_spread_acceptable(20.0, 15.0))
        self.assertFalse(is_spread_acceptable(None, 15.0))

    def test_redis_unreachable_fails_safe(self) -> None:
        state, paused = read_execution_gate(_BrokenRedis())
        self.assertEqual(state, BotState.SHADOW_MODE)
        self.assertTrue(paused)
        self.assertFalse(can_execute_live_order(state, paused))

    def test_challenger_gatekeeper(self) -> None:
        self.assertTrue(should_promote_challenger({"macro_f1": 0.52}, None))
        self.assertFalse(should_promote_challenger({"macro_f1": 0.525}, {"macro_f1": 0.52}))
        self.assertTrue(should_promote_challenger({"macro_f1": 0.54}, {"macro_f1": 0.52}))

    def test_circuit_breaker_and_anti_martingale_step_down(self) -> None:
        state, _ = evaluate_circuit_breaker(daily_drawdown_pct=1.0, weekly_drawdown_pct=2.0, consecutive_losses=0)
        self.assertEqual(state, BotState.NORMAL)
        state, _ = evaluate_circuit_breaker(daily_drawdown_pct=3.5, weekly_drawdown_pct=3.5, consecutive_losses=1)
        self.assertEqual(state, BotState.COOLDOWN)
        state, _ = evaluate_circuit_breaker(daily_drawdown_pct=1.0, weekly_drawdown_pct=7.5, consecutive_losses=0)
        self.assertEqual(state, BotState.SHADOW_MODE)
        state, _ = evaluate_circuit_breaker(daily_drawdown_pct=1.0, weekly_drawdown_pct=2.0, consecutive_losses=3)
        self.assertEqual(state, BotState.COOLDOWN)

        self.assertEqual(effective_risk_pct(1.0, 0), 1.0)
        self.assertEqual(effective_risk_pct(1.0, 1), 0.5)
        self.assertEqual(effective_risk_pct(1.0, 2), 0.25)
        self.assertEqual(effective_risk_pct(1.0, 3), 0.0)


if __name__ == "__main__":
    unittest.main()
