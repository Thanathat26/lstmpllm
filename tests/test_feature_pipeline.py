"""Unit tests for causal feature_pipeline (strictly no look-ahead)."""

from __future__ import annotations

import unittest
from datetime import datetime, timedelta, timezone

from ml_engine.feature_pipeline import (
    CLASS_FLAT,
    CLASS_LONG,
    CLASS_SHORT,
    FEATURE_COLUMNS,
    build_features,
    make_3class_labels,
)


def _make_candles(n: int, start: datetime, step_min: int = 15, base: float = 50000.0) -> list[dict]:
    rows = []
    price = base
    for i in range(n):
        price = price * (1.0 + (0.002 if i % 3 else -0.001))
        rows.append(
            {
                "ts": start + timedelta(minutes=step_min * i),
                "open": price * 0.999,
                "high": price * 1.002,
                "low": price * 0.998,
                "close": price,
                "volume": 100.0 + (i % 7) * 10.0,
            }
        )
    return rows


class FeaturePipelineTests(unittest.TestCase):
    def test_no_lookahead_when_future_candles_change(self) -> None:
        t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
        candles_a = _make_candles(80, t0)
        candles_b = [dict(c) for c in candles_a]
        # Mutate the last 10 candles drastically
        for c in candles_b[70:]:
            c["close"] *= 3.0
            c["high"] *= 3.0
            c["volume"] *= 10.0

        feats_a = build_features(candles_a)
        feats_b = build_features(candles_b)

        # Every feature row before index 70 must be bit-for-bit identical
        cutoff = candles_a[70]["ts"]
        before_a = [r for r in feats_a if r.ts < cutoff]
        before_b = [r for r in feats_b if r.ts < cutoff]
        self.assertGreater(len(before_a), 10)
        self.assertEqual(before_a, before_b)

    def test_sentiment_asof_strictly_backward_and_expires(self) -> None:
        t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
        candles = _make_candles(180, t0)  # 45 hours of 15m candles
        # News published at candle 60
        news_ts = candles[60]["ts"]
        sentiments = [
            {"published_at": news_ts, "sentiment_score": 0.85, "confidence": 0.9},
        ]

        feats = build_features(candles, sentiment_rows=sentiments, sentiment_max_age_hours=24.0)
        by_ts = {r.ts: r.as_dict() for r in feats}

        # Before news: must be neutral 0.0 (no look-ahead)
        self.assertEqual(by_ts[candles[59]["ts"]]["sentiment_score_asof"], 0.0)
        self.assertEqual(by_ts[candles[59]["ts"]]["sentiment_conf_asof"], 0.0)

        # At & shortly after news: must reflect sentiment
        self.assertAlmostEqual(by_ts[candles[60]["ts"]]["sentiment_score_asof"], 0.85)
        self.assertAlmostEqual(by_ts[candles[61]["ts"]]["sentiment_conf_asof"], 0.9)

        # > 24h after news (97 * 15m = 24h15m): must expire back to 0.0
        self.assertEqual(by_ts[candles[60 + 97]["ts"]]["sentiment_score_asof"], 0.0)

    def test_fear_greed_no_bfill_before_first_observation(self) -> None:
        t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
        candles = _make_candles(70, t0)
        fng = [{"ts": candles[60]["ts"], "value": 80}]
        feats = build_features(candles, fear_greed_rows=fng)
        by_ts = {r.ts: r.as_dict() for r in feats}

        # Before first F&G reading: neutral 0.5 (never backfilled to 0.8)
        self.assertAlmostEqual(by_ts[candles[55]["ts"]]["fear_greed_norm"], 0.5)
        self.assertAlmostEqual(by_ts[candles[60]["ts"]]["fear_greed_norm"], 0.8)

    def test_feature_columns_and_3class_labels(self) -> None:
        t0 = datetime(2026, 1, 1, tzinfo=timezone.utc)
        candles = _make_candles(70, t0)
        feats = build_features(candles)
        self.assertEqual(len(feats[0].features), len(FEATURE_COLUMNS))

        labels = make_3class_labels(feats, horizon=4)
        self.assertEqual(len(labels), len(feats))
        self.assertTrue(all(x is None for x in labels[-4:]))
        valid = {x for x in labels[:-4]}
        self.assertTrue(valid.issubset({CLASS_SHORT, CLASS_LONG, CLASS_FLAT}))


if __name__ == "__main__":
    unittest.main()
