"""Export PostgreSQL market context to CSV files for Google Colab training."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

from shared.config import Settings
from shared.db import connect_postgres


def export_query(
    conn,
    sql: str,
    output_path: Path,
    params: tuple | None = None,
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with conn.cursor() as cur:
        cur.execute(sql, params)
        columns = [description.name for description in cur.description]
        rows: Iterable[tuple] = cur.fetchall()
        count = 0
        with output_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(columns)
            for row in rows:
                writer.writerow(row)
                count += 1
    return count


def main() -> None:
    settings = Settings.from_env()
    data_dir = Path(__file__).resolve().parents[1] / "ml_engine" / "data"
    conn = connect_postgres(settings)
    try:
        counts = {
            "ohlcv": export_query(
                conn,
                """
                SELECT symbol, timeframe, ts, open, high, low, close, volume
                FROM ohlcv
                WHERE symbol = %s AND timeframe = %s
                ORDER BY ts
                """,
                data_dir / "ohlcv_15m.csv",
                (settings.symbol, settings.timeframe),
            ),
            "fear_greed": export_query(
                conn,
                """
                SELECT ts, value, classification
                FROM fear_greed
                ORDER BY ts
                """,
                data_dir / "fear_greed.csv",
            ),
            "news_raw": export_query(
                conn,
                """
                SELECT id, content_hash, source, url, title, body, published_at, fetched_at, processed
                FROM news_raw
                ORDER BY published_at
                """,
                data_dir / "news_raw.csv",
            ),
            "news_sentiment": export_query(
                conn,
                """
                SELECT news_id, symbol, sentiment_score, confidence, impact_level,
                       event_type, summary, published_at, analyzed_at
                FROM news_sentiment
                ORDER BY published_at
                """,
                data_dir / "news_sentiment.csv",
            ),
        }
    finally:
        conn.close()

    for name, count in counts.items():
        print(f"{name}={count}")


if __name__ == "__main__":
    main()
