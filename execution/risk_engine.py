"""ATR dynamic position sizing with notional caps, TP/SL calculation, and spread filters."""

from __future__ import annotations

import math


def calculate_position_size(
    equity: float,
    risk_pct: float,
    atr: float,
    sl_multiplier: float,
    *,
    entry_price: float | None = None,
    max_notional_pct: float = 0.25,
    lot_step: float = 0.0001,
) -> float:
    """Compute position qty capped by max notional and floored to exchange lot_step."""
    if equity <= 0 or risk_pct <= 0:
        raise ValueError("equity and risk_pct must be positive")
    stop_distance = atr * sl_multiplier
    if stop_distance <= 0:
        raise ValueError("stop_distance must be positive")

    risk_amount = equity * (risk_pct / 100.0)
    qty = risk_amount / stop_distance

    if entry_price is not None and entry_price > 0 and max_notional_pct > 0:
        max_qty = (equity * max_notional_pct) / entry_price
        qty = min(qty, max_qty)

    if lot_step > 0:
        qty = math.floor(qty / lot_step) * lot_step

    return max(0.0, round(qty, 8))


def compute_sl_tp(
    side: str,
    entry_price: float,
    atr: float,
    *,
    sl_multiplier: float = 1.5,
    tp_multiplier: float = 2.5,
) -> tuple[float, float]:
    """Return (stop_loss, take_profit) based on ATR multiples."""
    if entry_price <= 0 or atr <= 0:
        raise ValueError("entry_price and atr must be positive")
    sl_dist = atr * sl_multiplier
    tp_dist = atr * tp_multiplier
    if side.upper() == "BUY":
        return entry_price - sl_dist, entry_price + tp_dist
    if side.upper() == "SELL":
        return entry_price + sl_dist, entry_price - tp_dist
    raise ValueError(f"Unsupported side: {side}")


def effective_risk_pct(
    base_risk_pct: float,
    consecutive_losses: int,
    *,
    max_consecutive_losses: int = 3,
    min_risk_pct: float = 0.1,
) -> float:
    """Anti-Martingale risk step-down: halve risk after each consecutive loss, 0 at cap."""
    if base_risk_pct <= 0 or consecutive_losses >= max_consecutive_losses:
        return 0.0
    if consecutive_losses <= 0:
        return base_risk_pct
    scaled = base_risk_pct * (0.5 ** consecutive_losses)
    return max(min_risk_pct, round(scaled, 4))


def is_spread_acceptable(spread_bps: float | None, max_spread_bps: float = 15.0) -> bool:
    """Return True only when spread is known, non-negative, and within max_spread_bps."""
    if spread_bps is None or not math.isfinite(spread_bps):
        return False
    return 0.0 <= spread_bps <= max_spread_bps
