"""ATR dynamic position sizing, TP/SL calculation, and spread/session filters."""


def calculate_position_size(
    equity: float, risk_pct: float, atr: float, sl_multiplier: float
) -> float:
    stop_distance = atr * sl_multiplier
    if stop_distance <= 0:
        raise ValueError("stop_distance must be positive")
    risk_amount = equity * (risk_pct / 100.0)
    return risk_amount / stop_distance
