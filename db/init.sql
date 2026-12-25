-- =============================================================================
-- Autonomous Multi-Agent Trading Bot - PostgreSQL Schema
-- =============================================================================

CREATE TABLE IF NOT EXISTS ohlcv (
    symbol        TEXT NOT NULL,
    timeframe     TEXT NOT NULL,
    ts            TIMESTAMPTZ NOT NULL,
    open          DOUBLE PRECISION NOT NULL,
    high          DOUBLE PRECISION NOT NULL,
    low           DOUBLE PRECISION NOT NULL,
    close         DOUBLE PRECISION NOT NULL,
    volume        DOUBLE PRECISION NOT NULL,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (symbol, timeframe, ts)
);

CREATE INDEX IF NOT EXISTS idx_ohlcv_symbol_tf_ts_desc
    ON ohlcv (symbol, timeframe, ts DESC);

CREATE TABLE IF NOT EXISTS news_raw (
    id            BIGSERIAL PRIMARY KEY,
    content_hash  CHAR(64) NOT NULL UNIQUE,
    source        TEXT NOT NULL,
    url           TEXT NOT NULL,
    title         TEXT NOT NULL,
    body          TEXT NOT NULL DEFAULT '',
    published_at  TIMESTAMPTZ NOT NULL,
    fetched_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    processed     BOOLEAN NOT NULL DEFAULT FALSE
);

-- Sentiment worker claim/retry bookkeeping (idempotent for existing DBs)
ALTER TABLE news_raw ADD COLUMN IF NOT EXISTS attempts   INT NOT NULL DEFAULT 0;
ALTER TABLE news_raw ADD COLUMN IF NOT EXISTS claimed_at TIMESTAMPTZ;
ALTER TABLE news_raw ADD COLUMN IF NOT EXISTS last_error TEXT;

CREATE INDEX IF NOT EXISTS idx_news_raw_unprocessed
    ON news_raw (processed, published_at DESC)
    WHERE processed = FALSE;

CREATE TABLE IF NOT EXISTS news_sentiment (
    id                 BIGSERIAL PRIMARY KEY,
    news_id            BIGINT NOT NULL UNIQUE REFERENCES news_raw(id) ON DELETE CASCADE,
    symbol             TEXT NOT NULL,
    sentiment_score    DOUBLE PRECISION NOT NULL CHECK (sentiment_score BETWEEN -1.0 AND 1.0),
    confidence         DOUBLE PRECISION NOT NULL CHECK (confidence BETWEEN 0.0 AND 1.0),
    impact_level       TEXT NOT NULL CHECK (impact_level IN ('LOW', 'MEDIUM', 'HIGH')),
    event_type         TEXT NOT NULL DEFAULT 'general'
                       CHECK (event_type IN ('war', 'pandemic', 'macro', 'regulation', 'exchange_risk', 'general')),
    summary            TEXT NOT NULL DEFAULT '',
    raw_json           JSONB NOT NULL,
    published_at       TIMESTAMPTZ NOT NULL,
    analyzed_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_news_sentiment_symbol_pub
    ON news_sentiment (symbol, published_at DESC);

CREATE TABLE IF NOT EXISTS fear_greed (
    ts                 TIMESTAMPTZ PRIMARY KEY,
    value              SMALLINT NOT NULL CHECK (value BETWEEN 0 AND 100),
    classification     TEXT NOT NULL DEFAULT '',
    fetched_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_fear_greed_ts_desc
    ON fear_greed (ts DESC);

CREATE TABLE IF NOT EXISTS model_registry (
    id                 BIGSERIAL PRIMARY KEY,
    model_name         TEXT NOT NULL,
    version            TEXT NOT NULL UNIQUE,
    role               TEXT NOT NULL CHECK (role IN ('champion', 'challenger', 'archived')),
    artifact_path      TEXT NOT NULL,
    metrics            JSONB NOT NULL DEFAULT '{}'::jsonb,
    trained_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS predictions (
    id                 BIGSERIAL PRIMARY KEY,
    symbol             TEXT NOT NULL,
    timeframe          TEXT NOT NULL,
    candle_ts          TIMESTAMPTZ NOT NULL,
    model_version      TEXT NOT NULL,
    prob_long          DOUBLE PRECISION NOT NULL,
    prob_short         DOUBLE PRECISION NOT NULL,
    prob_flat          DOUBLE PRECISION NOT NULL,
    regime             TEXT NOT NULL DEFAULT 'unknown',
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (symbol, timeframe, candle_ts, model_version)
);

CREATE TABLE IF NOT EXISTS orders (
    id                 BIGSERIAL PRIMARY KEY,
    client_order_id    TEXT NOT NULL UNIQUE,
    mode               TEXT NOT NULL CHECK (mode IN ('paper', 'live', 'shadow')),
    exchange           TEXT NOT NULL,
    symbol             TEXT NOT NULL,
    side               TEXT NOT NULL CHECK (side IN ('BUY', 'SELL')),
    qty                DOUBLE PRECISION NOT NULL,
    entry_price        DOUBLE PRECISION,
    stop_loss          DOUBLE PRECISION,
    take_profit        DOUBLE PRECISION,
    status             TEXT NOT NULL,
    exchange_order_id  TEXT,
    meta               JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_orders_symbol_created
    ON orders (symbol, created_at DESC);
