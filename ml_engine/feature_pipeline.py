"""Stationary feature engineering and strict as-of merge of news sentiment onto OHLCV.

All features are strictly causal (no look-ahead):
- Technical indicators use only current and past candles.
- Fear & Greed uses backward as-of join (ts <= candle_ts) with neutral 0.5 fallback.
- News sentiment uses backward as-of join (published_at <= candle_ts) within a max age
  window, with neutral 0.0 fallback.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

FEATURE_COLUMNS: tuple[str, ...] = (
    "return_1",
    "return_3",
    "return_12",
    "dist_ema_7",
    "dist_ema_20",
    "dist_ema_50",
    "atr_pct_14",
    "rsi_14_norm",
    "volume_z",
    "fear_greed_norm",
    "sentiment_score_asof",
    "sentiment_conf_asof",
)

# Class index contract shared with Colab training, predictions table, and inference
CLASS_SHORT = 0
CLASS_LONG = 1
CLASS_FLAT = 2


@dataclass(frozen=True)
class FeatureRow:
    ts: datetime
    close: float
    atr_14: float
    features: tuple[float, ...]

    def as_dict(self) -> dict[str, Any]:
        data: dict[str, Any] = {"ts": self.ts, "close": self.close}
        for name, val in zip(FEATURE_COLUMNS, self.features):
            data[name] = val
        return data


def _to_utc(value: datetime | str) -> datetime:
    if isinstance(value, datetime):
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
    dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)


def _get(row: Any, key: str, default: Any = None) -> Any:
    if isinstance(row, dict):
        return row.get(key, default)
    return getattr(row, key, default)


def build_feature_rows(
    ohlcv_rows: Sequence[Any],
    fear_greed_rows: Sequence[Any] | None = None,
    sentiment_rows: Sequence[Any] | None = None,
    *,
    sentiment_max_age_hours: float = 24.0,
    min_warmup: int = 50,
) -> list[FeatureRow]:
    """Build strictly causal stationary features from OHLCV, Fear & Greed, and news sentiment.

    Each item in `ohlcv_rows` must provide: ts, open, high, low, close, volume.
    Each item in `fear_greed_rows` must provide: ts, value (0..100).
    Each item in `sentiment_rows` must provide: published_at, sentiment_score, confidence.
    """
    if not ohlcv_rows:
        return []

    candles = sorted(
        (
            (
                _to_utc(_get(r, "ts")),
                float(_get(r, "open")),
                float(_get(r, "high")),
                float(_get(r, "low")),
                float(_get(r, "close")),
                float(_get(r, "volume")),
            )
            for r in ohlcv_rows
        ),
        key=lambda x: x[0],
    )

    fng = sorted(
        ((_to_utc(_get(r, "ts")), float(_get(r, "value"))) for r in (fear_greed_rows or [])),
        key=lambda x: x[0],
    )
    sentiments = sorted(
        (
            (
                _to_utc(_get(r, "published_at")),
                float(_get(r, "sentiment_score")),
                float(_get(r, "confidence")),
            )
            for r in (sentiment_rows or [])
        ),
        key=lambda x: x[0],
    )

    max_sent_age = timedelta(hours=max(0.0, float(sentiment_max_age_hours)))

    closes: list[float] = []
    volumes: list[float] = []
    true_ranges: list[float] = []
    gains: list[float] = []
    losses: list[float] = []
    ema_7: float | None = None
    ema_20: float | None = None
    ema_50: float | None = None
    a7, a20, a50 = 2.0 / 8.0, 2.0 / 21.0, 2.0 / 51.0

    fng_idx = -1
    sent_idx = -1
    out: list[FeatureRow] = []

    for i, (ts, _o, high, low, close, volume) in enumerate(candles):
        prev_close = closes[-1] if closes else close
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        delta = close - prev_close
        gains.append(max(delta, 0.0))
        losses.append(max(-delta, 0.0))
        closes.append(close)
        volumes.append(volume)
        true_ranges.append(tr)

        ema_7 = close if ema_7 is None else (a7 * close + (1.0 - a7) * ema_7)
        ema_20 = close if ema_20 is None else (a20 * close + (1.0 - a20) * ema_20)
        ema_50 = close if ema_50 is None else (a50 * close + (1.0 - a50) * ema_50)

        # Advance backward as-of pointers (strictly <= candle ts)
        while fng_idx + 1 < len(fng) and fng[fng_idx + 1][0] <= ts:
            fng_idx += 1
        while sent_idx + 1 < len(sentiments) and sentiments[sent_idx + 1][0] <= ts:
            sent_idx += 1

        if i < max(min_warmup - 1, 13):
            continue

        ret_1 = (close / closes[i - 1] - 1.0) if closes[i - 1] > 0 else 0.0
        ret_3 = (close / closes[i - 3] - 1.0) if closes[i - 3] > 0 else 0.0
        ret_12 = (close / closes[i - 12] - 1.0) if closes[i - 12] > 0 else 0.0

        dist_7 = (close / ema_7 - 1.0) if ema_7 > 0 else 0.0
        dist_20 = (close / ema_20 - 1.0) if ema_20 > 0 else 0.0
        dist_50 = (close / ema_50 - 1.0) if ema_50 > 0 else 0.0

        atr_14 = sum(true_ranges[i - 13 : i + 1]) / 14.0
        atr_pct_14 = (atr_14 / close) if close > 0 else 0.0
        avg_gain = sum(gains[i - 13 : i + 1]) / 14.0
        avg_loss = sum(losses[i - 13 : i + 1]) / 14.0
        rsi_14 = 100.0 - (100.0 / (1.0 + avg_gain / (avg_loss + 1e-9)))
        rsi_14_norm = (rsi_14 - 50.0) / 50.0

        vol_win = volumes[i - 49 : i + 1]
        vol_mean = sum(vol_win) / len(vol_win)
        vol_var = sum((v - vol_mean) ** 2 for v in vol_win) / len(vol_win)
        vol_z = (volume - vol_mean) / (math.sqrt(vol_var) + 1e-9)

        fng_norm = (fng[fng_idx][1] / 100.0) if fng_idx >= 0 else 0.5

        sent_score = 0.0
        sent_conf = 0.0
        if sent_idx >= 0:
            s_ts, s_score, s_conf = sentiments[sent_idx]
            if ts - s_ts <= max_sent_age:
                sent_score = s_score
                sent_conf = s_conf

        feats = (
            ret_1,
            ret_3,
            ret_12,
            dist_7,
            dist_20,
            dist_50,
            atr_pct_14,
            rsi_14_norm,
            vol_z,
            fng_norm,
            sent_score,
            sent_conf,
        )
        if any(not math.isfinite(x) for x in feats):
            continue

        out.append(FeatureRow(ts=ts, close=close, atr_14=atr_14, features=feats))

    return out


def make_3class_labels(
    feature_rows: Sequence[FeatureRow],
    *,
    horizon: int = 4,
    atr_k: float = 0.5,
    min_threshold: float = 0.0015,
) -> list[int | None]:
    """Generate 3-class labels (0=short, 1=long, 2=flat) over the next `horizon` candles.

    The last `horizon` rows receive `None` (no future close available).
    """
    n = len(feature_rows)
    labels: list[int | None] = [None] * n
    for i in range(n - horizon):
        cur_close = feature_rows[i].close
        fut_close = feature_rows[i + horizon].close
        if cur_close <= 0:
            continue
        fut_ret = fut_close / cur_close - 1.0
        atr_thresh = (atr_k * feature_rows[i].atr_14 / cur_close) if feature_rows[i].atr_14 > 0 else 0.0
        thresh = max(min_threshold, atr_thresh)
        if fut_ret > thresh:
            labels[i] = CLASS_LONG
        elif fut_ret < -thresh:
            labels[i] = CLASS_SHORT
        else:
            labels[i] = CLASS_FLAT
    return labels


def build_features(
    ohlcv_rows: Sequence[Any],
    fear_greed_rows: Sequence[Any] | None = None,
    sentiment_rows: Sequence[Any] | None = None,
    *,
    sentiment_max_age_hours: float = 24.0,
) -> list[FeatureRow]:
    """Public entrypoint returning causal FeatureRow sequence."""
    return build_feature_rows(
        ohlcv_rows=ohlcv_rows,
        fear_greed_rows=fear_greed_rows,
        sentiment_rows=sentiment_rows,
        sentiment_max_age_hours=sentiment_max_age_hours,
    )
