# Autonomous Multi-Agent Trading Bot (LSTM + LLM Sentiment)
    Follow /Users/seaconcoding/Desktop/multiagents/AGENTS.md (Orchestrator +
    Researcher/Coder/Reviewer + Shared Memory + Harness).
24/7 autonomous trading bot combining **PyTorch LSTM** (price & technical patterns) with **Gemini API + Python Web Scraper** (news sentiment & high-impact pause filter) and a **Rule-Based Execution Engine & State Machine** (Crypto: Binance/Bybit with Paper/Mock mode first).

## Architecture (5 Microservices)

1. `collector/`: Real-time OHLCV feed (`price_ws.py`) + news scraper (`news_scraper.py`: RSS -> BeautifulSoup -> optional Selenium fallback).
2. `sentiment_worker/`: SHA-256 deduplication (`dedup.py`) + Gemini structured JSON sentiment extraction (`llm_extractor.py`) + Redis high-impact pause flag.
3. `ml_engine/`: Stationary features + as-of news merge (`feature_pipeline.py`), Purged Walk-Forward PyTorch LSTM training (`train_lstm.py`), and Champion inference (`inference.py`).
4. `execution/`: ATR dynamic lot/TP/SL + spread/session filter (`risk_engine.py`), state machine (`NORMAL` / `COOLDOWN` / `SHADOW_MODE` in `state_machine.py`), and idempotent broker client (`broker_client.py`).
5. `ops/`: Heartbeat monitor + Telegram alerts (`watchdog.py`) and weekly walk-forward retrain + Champion vs Challenger gatekeeper (`retrain_job.py`).

## Quick Start

```bash
cp .env.example .env
# Edit .env (set POSTGRES_PASSWORD, GEMINI_API_KEY, etc.)
docker compose up -d postgres redis
```

PostgreSQL automatically initializes tables from `db/init.sql`. Redis key/channel contracts live in `shared/redis_keys.py`.

## Colab Training Data

After collecting data, export PostgreSQL tables for Google Colab:

```bash
POSTGRES_HOST=localhost REDIS_HOST=localhost python3 -m ops.export_colab_dataset
```

CSV files are written to `ml_engine/data/`:

- `ohlcv_15m.csv`
- `fear_greed.csv`
- `news_raw.csv`
- `news_sentiment.csv`

Upload the CSV files with [Colab_LSTM_Training.ipynb](Colab_LSTM_Training.ipynb).
