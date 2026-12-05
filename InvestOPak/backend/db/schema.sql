/*
===============================================================================
InvestOPak PostgreSQL Starter Schema
Version: 1.0
Purpose: Initial database foundation for the InvestOPak FYP.
Target: PostgreSQL 15+ (Supabase-compatible with authentication notes below).

IMPORTANT BEFORE RUNNING
1. Connect to the intended database (for example, investopak) first.
2. This script creates schemas/tables/indexes; it does NOT create the database.
3. It is intended for a NEW database. IF NOT EXISTS does not migrate existing
   tables or add missing constraints to tables that already exist.
4. pgvector is optional for the rest of the schema. If CREATE EXTENSION vector
   fails, comment out that statement, the chunk_embeddings table, and its
   vector index until pgvector is available.
5. The vector column below assumes 1536-dimensional embeddings. Change this
   dimension to match the embedding model actually selected by the project.
6. Supabase Auth integration is not wired automatically here. Before enabling
   Supabase authentication, decide whether app.users.user_id should reference
   auth.users(id) and use the authenticated user's UUID. Add RLS policies before
   exposing tables directly to clients.
7. This schema does not execute real broker trades and does not guarantee
   investment returns.

Architecture:
  app      - users, preferences, watchlists, portfolios, documents
  market   - stocks, daily OHLCV, financials, corporate actions, quotes, imports
  quant    - dataset/model versions, GA runs/trials, backtests, predictions
  research - news, sentiment, document chunks, embeddings, analysis evidence

Design notes:
- Daily OHLCV is stored in one shared table, not one table per stock.
- Price-series type and source are explicit so raw and adjusted prices do not
  silently overwrite one another.
- Large uploaded files and model artifacts should normally live in object/file
  storage; PostgreSQL stores their URI and metadata.
- Long-running GA/backtest/RAG work should run in background Python workers.
===============================================================================
*/

BEGIN;

-- Extensions. pgvector is optional; remove/comment this line if unavailable.
-- CREATE EXTENSION IF NOT EXISTS vector; -- (pgvector optional, uncomment when pgvector is installed)

CREATE SCHEMA IF NOT EXISTS app;
CREATE SCHEMA IF NOT EXISTS market;
CREATE SCHEMA IF NOT EXISTS quant;
CREATE SCHEMA IF NOT EXISTS research;

-- ============================================================================
-- MARKET DATA
-- ============================================================================

CREATE TABLE IF NOT EXISTS market.stocks (
    stock_id       BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    symbol         VARCHAR(30) NOT NULL UNIQUE,
    company_name   TEXT NOT NULL,
    sector         TEXT,
    exchange       VARCHAR(30) NOT NULL DEFAULT 'PSX',
    currency       CHAR(3) NOT NULL DEFAULT 'PKR',
    is_active      BOOLEAN NOT NULL DEFAULT TRUE,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS market.data_sources (
    source_id      BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_name    TEXT NOT NULL UNIQUE,
    source_type    TEXT NOT NULL
                   CHECK (source_type IN (
                       'price_provider', 'financial_provider',
                       'news_provider', 'manual', 'other'
                   )),
    source_url     TEXT,
    is_active      BOOLEAN NOT NULL DEFAULT TRUE,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

-- One row per stock/date/series/provider.
CREATE TABLE IF NOT EXISTS market.price_bars (
    price_bar_id   BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    stock_id       BIGINT NOT NULL REFERENCES market.stocks(stock_id),
    bar_date       DATE NOT NULL,
    series_type    VARCHAR(30) NOT NULL DEFAULT 'raw'
                   CHECK (series_type IN (
                       'raw', 'split_adjusted',
                       'dividend_adjusted', 'total_return'
                   )),
    source_id      BIGINT NOT NULL REFERENCES market.data_sources(source_id),
    open_price     NUMERIC(18,6) NOT NULL CHECK (open_price >= 0),
    high_price     NUMERIC(18,6) NOT NULL CHECK (high_price >= 0),
    low_price      NUMERIC(18,6) NOT NULL CHECK (low_price >= 0),
    close_price    NUMERIC(18,6) NOT NULL CHECK (close_price >= 0),
    volume         BIGINT CHECK (volume >= 0),
    ingested_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_price_bar
        UNIQUE (stock_id, bar_date, series_type, source_id),
    CONSTRAINT ck_price_bar_range CHECK (
        high_price >= low_price
        AND high_price >= open_price
        AND high_price >= close_price
        AND low_price <= open_price
        AND low_price <= close_price
    )
);

CREATE INDEX IF NOT EXISTS idx_price_bars_stock_date
    ON market.price_bars (stock_id, bar_date DESC);
CREATE INDEX IF NOT EXISTS idx_price_bars_date
    ON market.price_bars (bar_date DESC);

CREATE TABLE IF NOT EXISTS market.corporate_actions (
    action_id       BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    stock_id        BIGINT NOT NULL REFERENCES market.stocks(stock_id),
    source_id       BIGINT REFERENCES market.data_sources(source_id),
    action_type     VARCHAR(30) NOT NULL
                    CHECK (action_type IN (
                        'dividend', 'stock_split', 'bonus',
                        'rights_issue', 'other'
                    )),
    ex_date         DATE NOT NULL,
    cash_dividend   NUMERIC(18,6) CHECK (cash_dividend >= 0),
    split_ratio     NUMERIC(18,8) CHECK (split_ratio > 0),
    details         JSONB NOT NULL DEFAULT '{}'::JSONB,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_corporate_actions_stock_date
    ON market.corporate_actions (stock_id, ex_date DESC);

CREATE TABLE IF NOT EXISTS market.financial_statements (
    statement_id       BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    stock_id           BIGINT NOT NULL REFERENCES market.stocks(stock_id),
    source_id          BIGINT REFERENCES market.data_sources(source_id),
    statement_type     VARCHAR(30) NOT NULL
                       CHECK (statement_type IN (
                           'income', 'balance_sheet', 'cash_flow', 'other'
                       )),
    period_start       DATE,
    period_end         DATE NOT NULL,
    published_at       TIMESTAMPTZ,
    currency           CHAR(3) NOT NULL DEFAULT 'PKR',
    revenue            NUMERIC(22,4),
    net_income         NUMERIC(22,4),
    eps                NUMERIC(18,6),
    total_assets       NUMERIC(22,4),
    total_liabilities  NUMERIC(22,4),
    operating_cash_flow NUMERIC(22,4),
    raw_data           JSONB NOT NULL DEFAULT '{}'::JSONB,
    ingested_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (period_start IS NULL OR period_start <= period_end)
);
CREATE INDEX IF NOT EXISTS idx_financial_statements_stock_period
    ON market.financial_statements
       (stock_id, period_end DESC, published_at DESC);

-- Snapshots from a quote provider; do not store every tick unless required.
CREATE TABLE IF NOT EXISTS market.quote_snapshots (
    quote_id       BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    stock_id       BIGINT NOT NULL REFERENCES market.stocks(stock_id),
    source_id      BIGINT REFERENCES market.data_sources(source_id),
    quoted_at      TIMESTAMPTZ NOT NULL,
    last_price     NUMERIC(18,6) CHECK (last_price >= 0),
    bid_price      NUMERIC(18,6) CHECK (bid_price >= 0),
    ask_price      NUMERIC(18,6) CHECK (ask_price >= 0),
    day_volume     BIGINT CHECK (day_volume >= 0),
    raw_data       JSONB NOT NULL DEFAULT '{}'::JSONB,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_quote_snapshots_stock_time
    ON market.quote_snapshots (stock_id, quoted_at DESC);

CREATE TABLE IF NOT EXISTS market.ingestion_runs (
    ingestion_run_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_id        BIGINT REFERENCES market.data_sources(source_id),
    dataset_type     VARCHAR(30) NOT NULL
                     CHECK (dataset_type IN (
                         'daily_prices', 'financials', 'quotes',
                         'corporate_actions', 'other'
                     )),
    status           VARCHAR(20) NOT NULL DEFAULT 'running'
                     CHECK (status IN ('running', 'completed', 'failed', 'partial')),
    started_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    finished_at      TIMESTAMPTZ,
    records_read     BIGINT NOT NULL DEFAULT 0 CHECK (records_read >= 0),
    records_inserted BIGINT NOT NULL DEFAULT 0 CHECK (records_inserted >= 0),
    records_updated  BIGINT NOT NULL DEFAULT 0 CHECK (records_updated >= 0),
    records_skipped  BIGINT NOT NULL DEFAULT 0 CHECK (records_skipped >= 0),
    error_message    TEXT,
    metadata         JSONB NOT NULL DEFAULT '{}'::JSONB,
    CHECK (finished_at IS NULL OR finished_at >= started_at)
);
CREATE INDEX IF NOT EXISTS idx_ingestion_runs_source_time
    ON market.ingestion_runs (source_id, started_at DESC);

-- ============================================================================
-- APPLICATION / USER DATA
-- ============================================================================

CREATE TABLE IF NOT EXISTS app.users (
    user_id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    auth_provider    VARCHAR(50) NOT NULL DEFAULT 'local',
    auth_subject     TEXT NOT NULL,
    full_name        TEXT,
    email            TEXT,
    password_hash    TEXT,
    investor_profile VARCHAR(60) NOT NULL DEFAULT 'Retail Investor',
    role             VARCHAR(20) NOT NULL DEFAULT 'user'
                     CHECK (role IN ('user', 'admin')),
    account_status   VARCHAR(20) NOT NULL DEFAULT 'active'
                     CHECK (account_status IN ('active', 'suspended', 'closed')),
    last_login_at    TIMESTAMPTZ,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (auth_provider, auth_subject)
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_app_users_email_lower
    ON app.users (LOWER(email))
    WHERE email IS NOT NULL;

CREATE TABLE IF NOT EXISTS app.user_sessions (
    session_id       UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id          UUID NOT NULL REFERENCES app.users(user_id) ON DELETE CASCADE,
    token_hash       TEXT NOT NULL UNIQUE,
    user_agent       TEXT,
    ip_address       TEXT,
    expires_at       TIMESTAMPTZ NOT NULL,
    revoked_at       TIMESTAMPTZ,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_user_sessions_user_active
    ON app.user_sessions (user_id, expires_at DESC)
    WHERE revoked_at IS NULL;

CREATE TABLE IF NOT EXISTS app.password_reset_tokens (
    reset_id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id          UUID NOT NULL REFERENCES app.users(user_id) ON DELETE CASCADE,
    token_hash       TEXT NOT NULL UNIQUE,
    expires_at       TIMESTAMPTZ NOT NULL,
    used_at          TIMESTAMPTZ,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_password_reset_tokens_user_active
    ON app.password_reset_tokens (user_id, expires_at DESC)
    WHERE used_at IS NULL;

CREATE TABLE IF NOT EXISTS app.investment_preferences (
    user_id          UUID PRIMARY KEY REFERENCES app.users(user_id) ON DELETE CASCADE,
    investment_goal  VARCHAR(30),
    risk_profile     VARCHAR(20)
                     CHECK (risk_profile IS NULL OR risk_profile IN ('low', 'moderate', 'high')),
    horizon_days     INTEGER CHECK (horizon_days IS NULL OR horizon_days > 0),
    preferences      JSONB NOT NULL DEFAULT '{}'::JSONB,
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS app.watchlists (
    watchlist_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id      UUID NOT NULL REFERENCES app.users(user_id) ON DELETE CASCADE,
    name         TEXT NOT NULL,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (user_id, name)
);

CREATE TABLE IF NOT EXISTS app.watchlist_items (
    watchlist_id BIGINT NOT NULL REFERENCES app.watchlists(watchlist_id) ON DELETE CASCADE,
    stock_id     BIGINT NOT NULL REFERENCES market.stocks(stock_id),
    added_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (watchlist_id, stock_id)
);
CREATE INDEX IF NOT EXISTS idx_watchlist_items_stock
    ON app.watchlist_items (stock_id);

CREATE TABLE IF NOT EXISTS app.portfolios (
    portfolio_id  BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id       UUID NOT NULL REFERENCES app.users(user_id) ON DELETE CASCADE,
    name          TEXT NOT NULL,
    base_currency CHAR(3) NOT NULL DEFAULT 'PKR',
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (user_id, name)
);

-- This records simulated/user-entered transactions; it does not place broker orders.
CREATE TABLE IF NOT EXISTS app.portfolio_transactions (
    transaction_id   BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    portfolio_id     BIGINT NOT NULL REFERENCES app.portfolios(portfolio_id) ON DELETE CASCADE,
    stock_id         BIGINT NOT NULL REFERENCES market.stocks(stock_id),
    transaction_type VARCHAR(10) NOT NULL CHECK (transaction_type IN ('buy', 'sell')),
    quantity         NUMERIC(22,8) NOT NULL CHECK (quantity > 0),
    unit_price       NUMERIC(18,6) NOT NULL CHECK (unit_price >= 0),
    fees             NUMERIC(18,6) NOT NULL DEFAULT 0 CHECK (fees >= 0),
    executed_at      TIMESTAMPTZ NOT NULL,
    notes            TEXT,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_portfolio_transactions_portfolio_time
    ON app.portfolio_transactions (portfolio_id, executed_at DESC);

CREATE TABLE IF NOT EXISTS app.documents (
    document_id       UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id           UUID REFERENCES app.users(user_id) ON DELETE SET NULL,
    original_name     TEXT NOT NULL,
    storage_uri       TEXT NOT NULL,
    document_type     VARCHAR(50),
    content_hash      VARCHAR(128),
    processing_status VARCHAR(20) NOT NULL DEFAULT 'pending'
                      CHECK (processing_status IN ('pending', 'processing', 'completed', 'failed')),
    uploaded_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    processed_at      TIMESTAMPTZ,
    metadata          JSONB NOT NULL DEFAULT '{}'::JSONB
);
CREATE INDEX IF NOT EXISTS idx_documents_user_uploaded
    ON app.documents (user_id, uploaded_at DESC);

-- ============================================================================
-- QUANTITATIVE MODELS / GA / BACKTESTING
-- ============================================================================

CREATE TABLE IF NOT EXISTS quant.dataset_versions (
    dataset_version_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    dataset_name       TEXT NOT NULL,
    manifest_uri      TEXT,
    data_start_date   DATE,
    data_end_date     DATE,
    code_version      TEXT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    metadata          JSONB NOT NULL DEFAULT '{}'::JSONB,
    CHECK (data_start_date IS NULL OR data_end_date IS NULL OR data_start_date <= data_end_date)
);

CREATE TABLE IF NOT EXISTS quant.feature_sets (
    feature_set_id     BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    name               TEXT NOT NULL,
    version            TEXT NOT NULL,
    description        TEXT,
    feature_definition JSONB NOT NULL DEFAULT '{}'::JSONB,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (name, version)
);

CREATE TABLE IF NOT EXISTS quant.model_versions (
    model_version_id    BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_type          VARCHAR(40) NOT NULL
                        CHECK (model_type IN (
                            'hmm', 'forecast', 'sentiment', 'embedding',
                            'classifier', 'other'
                        )),
    version_name        TEXT NOT NULL,
    feature_set_id      BIGINT REFERENCES quant.feature_sets(feature_set_id),
    artifact_uri        TEXT,
    configuration       JSONB NOT NULL DEFAULT '{}'::JSONB,
    training_dataset_id BIGINT REFERENCES quant.dataset_versions(dataset_version_id),
    trained_at          TIMESTAMPTZ,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (model_type, version_name)
);

CREATE TABLE IF NOT EXISTS quant.model_evaluations (
    evaluation_id      BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model_version_id   BIGINT NOT NULL REFERENCES quant.model_versions(model_version_id),
    dataset_version_id BIGINT REFERENCES quant.dataset_versions(dataset_version_id),
    evaluation_start   DATE,
    evaluation_end     DATE,
    evaluation_method  TEXT,
    metrics            JSONB NOT NULL DEFAULT '{}'::JSONB,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (evaluation_start IS NULL OR evaluation_end IS NULL OR evaluation_start <= evaluation_end)
);

CREATE TABLE IF NOT EXISTS quant.optimization_runs (
    optimization_run_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    dataset_version_id  BIGINT NOT NULL REFERENCES quant.dataset_versions(dataset_version_id),
    feature_set_id      BIGINT REFERENCES quant.feature_sets(feature_set_id),
    optimization_mode   VARCHAR(20) NOT NULL CHECK (optimization_mode IN ('shared', 'per_stock')),
    random_seed         BIGINT NOT NULL,
    population_size     INTEGER NOT NULL CHECK (population_size > 0),
    generations         INTEGER NOT NULL CHECK (generations > 0),
    objective_config    JSONB NOT NULL,
    code_version        TEXT,
    status              VARCHAR(20) NOT NULL DEFAULT 'queued'
                        CHECK (status IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
    started_at          TIMESTAMPTZ,
    finished_at         TIMESTAMPTZ,
    error_message       TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (finished_at IS NULL OR started_at IS NULL OR finished_at >= started_at)
);
CREATE INDEX IF NOT EXISTS idx_optimization_runs_status
    ON quant.optimization_runs (status, created_at DESC);

CREATE TABLE IF NOT EXISTS quant.optimization_run_stocks (
    optimization_run_id BIGINT NOT NULL REFERENCES quant.optimization_runs(optimization_run_id) ON DELETE CASCADE,
    stock_id            BIGINT NOT NULL REFERENCES market.stocks(stock_id),
    stock_role          VARCHAR(20) NOT NULL DEFAULT 'evaluation'
                        CHECK (stock_role IN ('training', 'validation', 'evaluation')),
    PRIMARY KEY (optimization_run_id, stock_id)
);

CREATE TABLE IF NOT EXISTS quant.optimization_trials (
    trial_id             BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    optimization_run_id  BIGINT NOT NULL REFERENCES quant.optimization_runs(optimization_run_id) ON DELETE CASCADE,
    generation           INTEGER NOT NULL CHECK (generation >= 0),
    candidate_number     INTEGER NOT NULL CHECK (candidate_number >= 0),
    parameters           JSONB NOT NULL,
    fitness_score        DOUBLE PRECISION,
    metrics              JSONB NOT NULL DEFAULT '{}'::JSONB,
    is_valid             BOOLEAN NOT NULL DEFAULT TRUE,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (optimization_run_id, generation, candidate_number),
    UNIQUE (optimization_run_id, trial_id)
);
CREATE INDEX IF NOT EXISTS idx_optimization_trials_run_fitness
    ON quant.optimization_trials (optimization_run_id, fitness_score DESC);

CREATE TABLE IF NOT EXISTS quant.strategy_configs (
    strategy_config_id   BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    optimization_run_id  BIGINT NOT NULL REFERENCES quant.optimization_runs(optimization_run_id),
    selected_trial_id    BIGINT NOT NULL,
    stock_id             BIGINT REFERENCES market.stocks(stock_id),
    config_version       INTEGER NOT NULL DEFAULT 1 CHECK (config_version > 0),
    parameters           JSONB NOT NULL,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (optimization_run_id, stock_id, config_version),
    CONSTRAINT fk_strategy_trial_same_run
        FOREIGN KEY (optimization_run_id, selected_trial_id)
        REFERENCES quant.optimization_trials(optimization_run_id, trial_id)
);

CREATE TABLE IF NOT EXISTS quant.backtest_runs (
    backtest_run_id       BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    strategy_config_id    BIGINT NOT NULL REFERENCES quant.strategy_configs(strategy_config_id),
    stock_id              BIGINT NOT NULL REFERENCES market.stocks(stock_id),
    dataset_version_id    BIGINT REFERENCES quant.dataset_versions(dataset_version_id),
    period_start          DATE NOT NULL,
    period_end            DATE NOT NULL,
    transaction_cost_rate NUMERIC(12,8) NOT NULL DEFAULT 0.0025 CHECK (transaction_cost_rate >= 0),
    status                VARCHAR(20) NOT NULL DEFAULT 'queued'
                          CHECK (status IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
    started_at            TIMESTAMPTZ,
    finished_at           TIMESTAMPTZ,
    error_message         TEXT,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (period_start <= period_end),
    CHECK (finished_at IS NULL OR started_at IS NULL OR finished_at >= started_at)
);
CREATE INDEX IF NOT EXISTS idx_backtest_runs_stock_period
    ON quant.backtest_runs (stock_id, period_start, period_end);

CREATE TABLE IF NOT EXISTS quant.backtest_metrics (
    backtest_run_id BIGINT NOT NULL REFERENCES quant.backtest_runs(backtest_run_id) ON DELETE CASCADE,
    metric_name     TEXT NOT NULL,
    metric_value    DOUBLE PRECISION,
    details         JSONB NOT NULL DEFAULT '{}'::JSONB,
    PRIMARY KEY (backtest_run_id, metric_name)
);

CREATE TABLE IF NOT EXISTS quant.backtest_trades (
    backtest_trade_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    backtest_run_id   BIGINT NOT NULL REFERENCES quant.backtest_runs(backtest_run_id) ON DELETE CASCADE,
    stock_id          BIGINT NOT NULL REFERENCES market.stocks(stock_id),
    side              VARCHAR(10) NOT NULL CHECK (side IN ('buy', 'sell')),
    trade_date        DATE NOT NULL,
    price             NUMERIC(18,6) NOT NULL CHECK (price >= 0),
    quantity          NUMERIC(22,8) NOT NULL CHECK (quantity > 0),
    fees              NUMERIC(18,6) NOT NULL DEFAULT 0 CHECK (fees >= 0),
    reason            TEXT,
    metadata          JSONB NOT NULL DEFAULT '{}'::JSONB
);
CREATE INDEX IF NOT EXISTS idx_backtest_trades_run_date
    ON quant.backtest_trades (backtest_run_id, trade_date);

CREATE TABLE IF NOT EXISTS quant.predictions (
    prediction_id      BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    stock_id           BIGINT NOT NULL REFERENCES market.stocks(stock_id),
    model_version_id   BIGINT NOT NULL REFERENCES quant.model_versions(model_version_id),
    as_of_date         DATE NOT NULL,
    target_date        DATE,
    horizon_days       INTEGER NOT NULL CHECK (horizon_days > 0),
    predicted_return   DOUBLE PRECISION,
    probability_up     DOUBLE PRECISION CHECK (probability_up IS NULL OR probability_up BETWEEN 0 AND 1),
    prediction_details JSONB NOT NULL DEFAULT '{}'::JSONB,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (stock_id, model_version_id, as_of_date, horizon_days),
    CHECK (target_date IS NULL OR target_date >= as_of_date)
);
CREATE INDEX IF NOT EXISTS idx_predictions_stock_date
    ON quant.predictions (stock_id, as_of_date DESC);

CREATE TABLE IF NOT EXISTS quant.prediction_outcomes (
    prediction_id     BIGINT PRIMARY KEY REFERENCES quant.predictions(prediction_id) ON DELETE CASCADE,
    outcome_date      DATE NOT NULL,
    actual_return     DOUBLE PRECISION,
    direction_correct BOOLEAN,
    calculated_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS quant.regime_predictions (
    regime_prediction_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    stock_id             BIGINT NOT NULL REFERENCES market.stocks(stock_id),
    model_version_id     BIGINT NOT NULL REFERENCES quant.model_versions(model_version_id),
    as_of_date           DATE NOT NULL,
    regime_label         VARCHAR(50) NOT NULL,
    probabilities        JSONB NOT NULL DEFAULT '{}'::JSONB,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (stock_id, model_version_id, as_of_date)
);
CREATE INDEX IF NOT EXISTS idx_regime_predictions_stock_date
    ON quant.regime_predictions (stock_id, as_of_date DESC);

CREATE TABLE IF NOT EXISTS quant.analysis_runs (
    analysis_id       BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    user_id           UUID REFERENCES app.users(user_id) ON DELETE SET NULL,
    stock_id          BIGINT NOT NULL REFERENCES market.stocks(stock_id),
    model_version_id  BIGINT REFERENCES quant.model_versions(model_version_id),
    as_of_date        DATE NOT NULL,
    recommendation    VARCHAR(30)
                      CHECK (recommendation IS NULL OR recommendation IN
                      ('buy', 'hold', 'sell', 'insufficient_data', 'not_assessed')),
    confidence        DOUBLE PRECISION CHECK (confidence IS NULL OR confidence BETWEEN 0 AND 1),
    explanation       TEXT,
    input_snapshot    JSONB NOT NULL DEFAULT '{}'::JSONB,
    status            VARCHAR(20) NOT NULL DEFAULT 'completed'
                      CHECK (status IN ('queued', 'running', 'completed', 'failed')),
    created_at        TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_analysis_runs_user_time
    ON quant.analysis_runs (user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_analysis_runs_stock_date
    ON quant.analysis_runs (stock_id, as_of_date DESC);

CREATE TABLE IF NOT EXISTS quant.analysis_checks (
    check_id      BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    analysis_id   BIGINT NOT NULL REFERENCES quant.analysis_runs(analysis_id) ON DELETE CASCADE,
    check_type    VARCHAR(50) NOT NULL,
    result        VARCHAR(20) NOT NULL CHECK (result IN ('pass', 'fail', 'warning', 'not_run')),
    details       JSONB NOT NULL DEFAULT '{}'::JSONB,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_analysis_checks_analysis
    ON quant.analysis_checks (analysis_id, check_type);

-- ============================================================================
-- RESEARCH / NEWS / RAG
-- ============================================================================

CREATE TABLE IF NOT EXISTS research.news_sources (
    news_source_id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    source_name    TEXT NOT NULL UNIQUE,
    source_url     TEXT,
    source_type    VARCHAR(30) NOT NULL DEFAULT 'news'
                   CHECK (source_type IN ('news', 'filing', 'company_announcement', 'other')),
    language       VARCHAR(20),
    is_active      BOOLEAN NOT NULL DEFAULT TRUE,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS research.news_articles (
    article_id      BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    news_source_id  BIGINT REFERENCES research.news_sources(news_source_id),
    canonical_url   TEXT,
    title           TEXT NOT NULL,
    content         TEXT,
    content_hash    VARCHAR(128),
    language        VARCHAR(20),
    published_at    TIMESTAMPTZ,
    collected_at    TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    metadata        JSONB NOT NULL DEFAULT '{}'::JSONB
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_news_articles_canonical_url
    ON research.news_articles (canonical_url)
    WHERE canonical_url IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_news_articles_published
    ON research.news_articles (published_at DESC);
CREATE INDEX IF NOT EXISTS idx_news_articles_hash
    ON research.news_articles (content_hash);

CREATE TABLE IF NOT EXISTS research.article_stock_links (
    article_id      BIGINT NOT NULL REFERENCES research.news_articles(article_id) ON DELETE CASCADE,
    stock_id        BIGINT NOT NULL REFERENCES market.stocks(stock_id),
    relevance_score DOUBLE PRECISION CHECK (relevance_score IS NULL OR relevance_score BETWEEN 0 AND 1),
    link_method     VARCHAR(30),
    PRIMARY KEY (article_id, stock_id)
);
CREATE INDEX IF NOT EXISTS idx_article_stock_links_stock
    ON research.article_stock_links (stock_id, article_id);

CREATE TABLE IF NOT EXISTS research.news_sentiments (
    sentiment_id     BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    article_id       BIGINT NOT NULL REFERENCES research.news_articles(article_id) ON DELETE CASCADE,
    model_version_id BIGINT REFERENCES quant.model_versions(model_version_id),
    sentiment_label  VARCHAR(20) NOT NULL
                     CHECK (sentiment_label IN ('positive', 'neutral', 'negative', 'mixed', 'unknown')),
    sentiment_score  DOUBLE PRECISION CHECK (sentiment_score IS NULL OR sentiment_score BETWEEN -1 AND 1),
    confidence       DOUBLE PRECISION CHECK (confidence IS NULL OR confidence BETWEEN 0 AND 1),
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_news_sentiments_article_time
    ON research.news_sentiments (article_id, created_at DESC);

CREATE TABLE IF NOT EXISTS research.document_chunks (
    chunk_id     BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    article_id   BIGINT REFERENCES research.news_articles(article_id) ON DELETE CASCADE,
    document_id  UUID REFERENCES app.documents(document_id) ON DELETE CASCADE,
    chunk_number INTEGER NOT NULL CHECK (chunk_number >= 0),
    chunk_text   TEXT NOT NULL,
    token_count  INTEGER CHECK (token_count IS NULL OR token_count >= 0),
    metadata     JSONB NOT NULL DEFAULT '{}'::JSONB,
    created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CHECK (num_nonnulls(article_id, document_id) = 1)
);
CREATE UNIQUE INDEX IF NOT EXISTS uq_article_chunk_number
    ON research.document_chunks (article_id, chunk_number)
    WHERE article_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS uq_document_chunk_number
    ON research.document_chunks (document_id, chunk_number)
    WHERE document_id IS NOT NULL;

-- Assumes the chosen embedding model produces exactly 1536 dimensions.
-- Note: When pgvector is installed (default on Supabase), uncomment the chunk_embeddings table and HNSW index below:
/*
CREATE TABLE IF NOT EXISTS research.chunk_embeddings (
    chunk_id        BIGINT NOT NULL REFERENCES research.document_chunks(chunk_id) ON DELETE CASCADE,
    embedding_model TEXT NOT NULL,
    embedding       vector(1536) NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (chunk_id, embedding_model)
);
*/

CREATE TABLE IF NOT EXISTS research.analysis_evidence (
    evidence_id     BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    analysis_id     BIGINT NOT NULL REFERENCES quant.analysis_runs(analysis_id) ON DELETE CASCADE,
    chunk_id        BIGINT NOT NULL REFERENCES research.document_chunks(chunk_id),
    evidence_role   VARCHAR(30) NOT NULL
                    CHECK (evidence_role IN ('supporting', 'contradicting', 'context', 'other')),
    relevance_score DOUBLE PRECISION CHECK (relevance_score IS NULL OR relevance_score BETWEEN 0 AND 1),
    explanation     TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (analysis_id, chunk_id, evidence_role)
);

-- Optional vector index. Can be added later after testing vector search and installing pgvector.
-- CREATE INDEX IF NOT EXISTS idx_chunk_embeddings_vector
--     ON research.chunk_embeddings USING hnsw (embedding vector_cosine_ops);

COMMIT;

-- ============================================================================
-- POST-INSTALL VERIFICATION QUERIES (run manually after the script)
-- ============================================================================
-- SELECT schema_name FROM information_schema.schemata
-- WHERE schema_name IN ('app', 'market', 'quant', 'research')
-- ORDER BY schema_name;
--
-- SELECT table_schema, COUNT(*) AS table_count
-- FROM information_schema.tables
-- WHERE table_schema IN ('app', 'market', 'quant', 'research')
--   AND table_type = 'BASE TABLE'
-- GROUP BY table_schema ORDER BY table_schema;
--
-- SELECT COUNT(*) AS total_stocks FROM market.stocks;
-- SELECT COUNT(*) AS total_price_bars FROM market.price_bars;
--
-- IMPORTANT NEXT STEPS:
-- 1. Configure Supabase Auth mapping and RLS/access control before client access.
-- 2. Build validated ingestion/upsert scripts for provider data.
-- 3. Use a background worker for GA/backtesting and update job statuses safely.
-- 4. Ensure backtests use only data available as of each simulated date.
-- 5. Benchmark queries before adding partitioning or more indexes.

