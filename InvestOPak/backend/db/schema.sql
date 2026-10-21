-- ==============================================================================
-- INVESTOPAK - Enterprise Relational Database Schema (PostgreSQL 15+)
-- Tailored for Pakistan Stock Exchange (PSX) AI Decision-Support Platform
--
-- DESIGN DECISIONS IMPLEMENTED:
-- 1. OPTIMIZATION: Supports both stock-specific (per_stock) and shared basket GA modes.
-- 2. HISTORICAL DATA: Preserves raw exchange data; adjusted series live side-by-side without overwriting.
-- 3. REPRODUCIBILITY: Every model run, GA trial, and backtest logs git commit hash, random seed,
--    exact parameter snapshot, and data cutoff timestamp.
-- 4. SCOPE: Phase 1 (Core Quantitative Engine: 18 tables) implemented first;
--    Phase 2 (News Sentiment & Multi-User Portfolios: 10 tables) modularly separated.
-- 5. ZERO LOOKAHEAD BIAS: Enforced with explicit publishing / cutoff timestamp validation.
-- ==============================================================================

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pgcrypto";

-- ==============================================================================
-- UTILITY FUNCTIONS & TRIGGER PROCEDURES
-- ==============================================================================

CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- ==============================================================================
-- PHASE 1: CORE QUANTITATIVE & DECISION PLATFORM (TABLES 1 - 18)
-- ==============================================================================

-- ------------------------------------------------------------------------------
-- MODULE 1: HISTORICAL MARKET DATA & PSX ASSET UNIVERSE
-- ------------------------------------------------------------------------------

-- 1. Stocks & Market Indices Universe
CREATE TABLE IF NOT EXISTS stocks (
    stock_id            BIGSERIAL PRIMARY KEY,
    symbol              VARCHAR(20) NOT NULL UNIQUE,       -- E.g. 'OGDC', 'LUCK', 'SYS', 'KSE100'
    company_name        VARCHAR(255) NOT NULL,
    sector              VARCHAR(100),                      -- E.g. 'Commercial Banks', 'Cement', 'Technology'
    exchange            VARCHAR(20) NOT NULL DEFAULT 'PSX',
    asset_type          VARCHAR(20) NOT NULL DEFAULT 'equity'
                        CHECK (asset_type IN ('equity', 'index', 'etf', 'debt', 'mutual_fund')),
    is_tradable         BOOLEAN NOT NULL DEFAULT TRUE,     -- FALSE for benchmark indices (KSE100)
    currency            CHAR(3) NOT NULL DEFAULT 'PKR',
    lot_size            INTEGER NOT NULL DEFAULT 500 CHECK (lot_size > 0), -- PSX regular market lot
    is_active           BOOLEAN NOT NULL DEFAULT TRUE,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_stocks_sector ON stocks(sector);
CREATE INDEX IF NOT EXISTS idx_stocks_asset_type ON stocks(asset_type);
CREATE INDEX IF NOT EXISTS idx_stocks_symbol ON stocks(symbol);
CREATE INDEX IF NOT EXISTS idx_stocks_active ON stocks(is_active) WHERE is_active = TRUE;

-- 2. Data Sources Registry
CREATE TABLE IF NOT EXISTS data_sources (
    source_id           BIGSERIAL PRIMARY KEY,
    source_name         VARCHAR(100) NOT NULL UNIQUE,      -- E.g. 'PSX_Portal', 'Sarmaaya_Historical', 'DirectFeed'
    source_type         VARCHAR(50) NOT NULL
                        CHECK (source_type IN ('official_exchange', 'scraping', 'vendor_csv', 'live_websocket', 'manual_upload')),
    source_url          TEXT,
    description         TEXT,
    is_active           BOOLEAN NOT NULL DEFAULT TRUE,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 3. Price Bars (Raw & Adjusted Series Preserved Concurrently)
CREATE TABLE IF NOT EXISTS price_bars (
    stock_id            BIGINT NOT NULL REFERENCES stocks(stock_id) ON DELETE CASCADE,
    bar_time            TIMESTAMPTZ NOT NULL,              -- Market trading date
    interval            VARCHAR(10) NOT NULL DEFAULT '1d', -- '1d', '1h', '5m', '15m'
    adjustment_type     VARCHAR(20) NOT NULL DEFAULT 'raw'
                        CHECK (adjustment_type IN ('raw', 'split_adjusted', 'total_return')),
    open_price          NUMERIC(18,4) NOT NULL CHECK (open_price > 0),
    high_price          NUMERIC(18,4) NOT NULL CHECK (high_price > 0),
    low_price           NUMERIC(18,4) NOT NULL CHECK (low_price > 0),
    close_price         NUMERIC(18,4) NOT NULL CHECK (close_price > 0),
    volume              BIGINT NOT NULL DEFAULT 0 CHECK (volume >= 0),
    turnover_value      NUMERIC(24,2) DEFAULT 0 CHECK (turnover_value >= 0), -- Total PKR traded
    trades_count        INTEGER DEFAULT 0 CHECK (trades_count >= 0),
    source_id           BIGINT REFERENCES data_sources(source_id) ON DELETE SET NULL,
    fetched_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (stock_id, interval, bar_time, adjustment_type),
    CONSTRAINT chk_price_envelope CHECK (
        high_price >= low_price AND
        high_price >= open_price AND
        high_price >= close_price AND
        low_price <= open_price AND
        low_price <= close_price
    )
);

CREATE INDEX IF NOT EXISTS idx_price_bars_lookup ON price_bars(stock_id, adjustment_type, bar_time DESC);
CREATE INDEX IF NOT EXISTS idx_price_bars_time ON price_bars(bar_time DESC);

-- 4. Corporate Actions
CREATE TABLE IF NOT EXISTS corporate_actions (
    corporate_action_id BIGSERIAL PRIMARY KEY,
    stock_id            BIGINT NOT NULL REFERENCES stocks(stock_id) ON DELETE CASCADE,
    action_type         VARCHAR(30) NOT NULL
                        CHECK (action_type IN ('cash_dividend', 'bonus_issue', 'split', 'right_issue', 'capital_reduction')),
    ex_date             DATE NOT NULL,
    record_date         DATE,
    announcement_date   DATE,
    cash_dividend       NUMERIC(18,4),                     -- Dividend in PKR per share
    bonus_percentage    NUMERIC(8,4),                      -- E.g. 10.0 for 10% bonus
    split_ratio         NUMERIC(18,8),                     -- E.g. 2.0 for 2-for-1 split
    right_ratio         NUMERIC(18,8),
    right_price         NUMERIC(18,4),
    details             JSONB DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_corp_actions_stock ON corporate_actions(stock_id, ex_date DESC);

-- 5. Financial Statements (Fundamental Ratios with Lookahead Barrier)
CREATE TABLE IF NOT EXISTS financial_statements (
    financial_statement_id BIGSERIAL PRIMARY KEY,
    stock_id            BIGINT NOT NULL REFERENCES stocks(stock_id) ON DELETE CASCADE,
    statement_type      VARCHAR(20) NOT NULL
                        CHECK (statement_type IN ('quarterly', 'half_yearly', 'annual', 'ttm')),
    fiscal_year         SMALLINT NOT NULL CHECK (fiscal_year >= 1990),
    fiscal_quarter      SMALLINT NOT NULL DEFAULT 0 CHECK (fiscal_quarter BETWEEN 0 AND 4), -- 0 = Full Year
    period_end          DATE NOT NULL,
    published_at        TIMESTAMPTZ NOT NULL,              -- Lookahead barrier: must be <= as_of
    revenue             NUMERIC(24,2),
    net_income          NUMERIC(24,2),
    total_assets        NUMERIC(24,2),
    total_debt          NUMERIC(24,2),
    equity              NUMERIC(24,2),
    eps                 NUMERIC(18,4),
    book_value_per_share NUMERIC(18,4),
    pe_ratio            NUMERIC(18,4),
    pb_ratio            NUMERIC(18,4),
    roe                 NUMERIC(8,4),
    raw_data            JSONB DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_fin_statements UNIQUE (stock_id, statement_type, fiscal_year, fiscal_quarter)
);

CREATE INDEX IF NOT EXISTS idx_fin_stmt_published ON financial_statements(stock_id, published_at DESC);


-- ------------------------------------------------------------------------------
-- MODULE 2: TECHNICAL INDICATORS & MARKET REGIME DETECTION (HMM)
-- ------------------------------------------------------------------------------

-- 6. Indicator Definitions Registry
CREATE TABLE IF NOT EXISTS indicator_definitions (
    indicator_id        BIGSERIAL PRIMARY KEY,
    name                VARCHAR(50) NOT NULL,              -- 'rsi', 'macd', 'ema', 'bb', 'adx', 'obv', 'atr', 'stoch'
    display_name        VARCHAR(100) NOT NULL,
    category            VARCHAR(50) NOT NULL
                        CHECK (category IN ('momentum', 'trend', 'volatility', 'volume', 'custom')),
    description         TEXT,
    formula_version     VARCHAR(50) NOT NULL DEFAULT 'v1',
    default_parameters  JSONB NOT NULL DEFAULT '{}'::jsonb,
    is_active           BOOLEAN NOT NULL DEFAULT TRUE,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_indicator_def UNIQUE (name, formula_version)
);

-- 7. Indicator Values (Surrogate Key + Parameter Hash to avoid JSONB in PK)
CREATE TABLE IF NOT EXISTS indicator_values (
    indicator_val_id    BIGSERIAL PRIMARY KEY,
    stock_id            BIGINT NOT NULL REFERENCES stocks(stock_id) ON DELETE CASCADE,
    bar_time            TIMESTAMPTZ NOT NULL,
    indicator_id        BIGINT NOT NULL REFERENCES indicator_definitions(indicator_id) ON DELETE CASCADE,
    parameters_hash     VARCHAR(64) NOT NULL,              -- SHA-256 hash of canonical parameter JSON
    parameters          JSONB NOT NULL,                    -- Frozen parameters snapshot
    primary_value       NUMERIC(24,8),                     -- Main line (e.g. RSI, EMA)
    extra_values        JSONB DEFAULT '{}'::jsonb,         -- Multi-output signals: {"signal": ..., "hist": ...}
    calculated_at       TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_indicator_values UNIQUE (stock_id, bar_time, indicator_id, parameters_hash)
);

CREATE INDEX IF NOT EXISTS idx_ind_vals_lookup ON indicator_values(stock_id, indicator_id, bar_time DESC);

-- 8. Regime Model Runs (Ensemble Gaussian HMM with Versioning)
CREATE TABLE IF NOT EXISTS regime_model_runs (
    regime_model_run_id BIGSERIAL PRIMARY KEY,
    model_version       VARCHAR(100) NOT NULL UNIQUE,      -- E.g. 'hmm_ensemble_5seed_v1'
    algorithm           VARCHAR(50) NOT NULL DEFAULT 'EnsembleGaussianHMM',
    num_states          SMALLINT NOT NULL DEFAULT 3 CHECK (num_states BETWEEN 2 AND 6),
    training_start      DATE NOT NULL,
    training_end        DATE NOT NULL,
    num_seeds           SMALLINT NOT NULL DEFAULT 5,       -- Soft voting across N seeds (seeds: 0,1,2,3,4)
    feature_names       JSONB NOT NULL,                    -- ["trend", "volatility", "momentum"]
    configuration       JSONB NOT NULL,                    -- {"smoothing_window": 5, "features_type": "trend_scaled"}
    metrics             JSONB NOT NULL DEFAULT '{}'::jsonb,-- Log-likelihood, BIC, AIC
    code_version        VARCHAR(100) NOT NULL,             -- Git commit hash for exact reproducibility
    trained_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 9. Market Regime Predictions & Probabilities
CREATE TABLE IF NOT EXISTS market_regime_predictions (
    prediction_id       BIGSERIAL PRIMARY KEY,
    regime_model_run_id BIGINT NOT NULL REFERENCES regime_model_runs(regime_model_run_id) ON DELETE CASCADE,
    stock_id            BIGINT NOT NULL REFERENCES stocks(stock_id) ON DELETE CASCADE,
    bar_time            TIMESTAMPTZ NOT NULL,              -- As-of date
    regime_code         VARCHAR(30) NOT NULL CHECK (regime_code IN ('Bullish', 'Sideways', 'Bearish')),
    raw_confidence      NUMERIC(6,5) NOT NULL CHECK (raw_confidence BETWEEN 0 AND 1),
    prob_bullish        NUMERIC(6,5) NOT NULL CHECK (prob_bullish BETWEEN 0 AND 1),
    prob_sideways       NUMERIC(6,5) NOT NULL CHECK (prob_sideways BETWEEN 0 AND 1),
    prob_bearish        NUMERIC(6,5) NOT NULL CHECK (prob_bearish BETWEEN 0 AND 1),
    model_agreement     NUMERIC(6,5) CHECK (model_agreement BETWEEN 0 AND 1), -- Seed consensus (e.g. 0.8 = 4 of 5 agreed)
    features_snapshot   JSONB DEFAULT '{}'::jsonb,
    generated_at        TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_regime_pred UNIQUE (regime_model_run_id, stock_id, bar_time),
    CONSTRAINT chk_prob_sum CHECK (
        ABS((prob_bullish + prob_sideways + prob_bearish) - 1.0) < 0.05
    )
);

CREATE INDEX IF NOT EXISTS idx_regime_pred_lookup ON market_regime_predictions(stock_id, bar_time DESC);


-- ------------------------------------------------------------------------------
-- MODULE 3: QUANTITATIVE PROBABILITY CALIBRATION ENGINE
-- ------------------------------------------------------------------------------

-- 10. Calibration Models (Platt Scaling, ECE, Brier Score)
CREATE TABLE IF NOT EXISTS calibration_models (
    calibration_model_id BIGSERIAL PRIMARY KEY,
    model_version       VARCHAR(100) NOT NULL UNIQUE,      -- E.g. 'platt_pooled_v1'
    method              VARCHAR(50) NOT NULL DEFAULT 'platt_scaling'
                        CHECK (method IN ('platt_scaling', 'regime_specific_platt', 'isotonic')),
    regime_model_run_id BIGINT REFERENCES regime_model_runs(regime_model_run_id) ON DELETE SET NULL,
    sample_size         INTEGER NOT NULL CHECK (sample_size > 0),
    brier_score_raw     NUMERIC(10,6),
    brier_score_calib   NUMERIC(10,6),
    ece_raw             NUMERIC(10,6),                     -- Expected Calibration Error (Raw)
    ece_calib           NUMERIC(10,6),                     -- Expected Calibration Error (Calibrated)
    log_loss_raw        NUMERIC(10,6),
    log_loss_calib      NUMERIC(10,6),
    auc_roc             NUMERIC(10,6),
    scaling_parameters  JSONB NOT NULL,                    -- {"A": -1.23, "B": 0.45}
    reliability_bins    JSONB NOT NULL DEFAULT '[]'::jsonb,-- 10 bins: [{bin, mean_conf, accuracy, count, gap}]
    code_version        VARCHAR(100) NOT NULL,             -- Git commit hash
    created_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 11. Calibrated Regime Inferences & Out-of-Sample Hit Tracking
CREATE TABLE IF NOT EXISTS calibrated_predictions (
    calibrated_pred_id  BIGSERIAL PRIMARY KEY,
    stock_id            BIGINT NOT NULL REFERENCES stocks(stock_id) ON DELETE CASCADE,
    as_of_time          TIMESTAMPTZ NOT NULL,
    source              VARCHAR(30) NOT NULL DEFAULT 'live'
                        CHECK (source IN ('live', 'walkforward', 'historical_eval')),
    regime_code         VARCHAR(30) NOT NULL CHECK (regime_code IN ('Bullish', 'Sideways', 'Bearish')),
    raw_confidence      NUMERIC(6,5) NOT NULL CHECK (raw_confidence BETWEEN 0 AND 1),
    calibration_model_id BIGINT REFERENCES calibration_models(calibration_model_id) ON DELETE SET NULL,
    calibrated_prob     NUMERIC(6,5) CHECK (calibrated_prob BETWEEN 0 AND 1),
    target_horizon_days INTEGER NOT NULL DEFAULT 20 CHECK (target_horizon_days > 0),
    fwd_return          NUMERIC(18,6),                     -- Realized return over next 20 trading days
    hit                 SMALLINT CHECK (hit IN (0, 1)),    -- 1 if realized return matches regime rule, else 0
    resolved            BOOLEAN NOT NULL DEFAULT FALSE,
    evaluated_at        TIMESTAMPTZ,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CONSTRAINT uq_calib_pred UNIQUE (stock_id, as_of_time, source)
);

CREATE INDEX IF NOT EXISTS idx_calib_pred_eval ON calibrated_predictions(stock_id, resolved, as_of_time);
CREATE INDEX IF NOT EXISTS idx_calib_pred_source ON calibrated_predictions(source, resolved);


-- ------------------------------------------------------------------------------
-- MODULE 4: GENETIC ALGORITHM (GA-LITE) PARAMETER TUNING
-- ------------------------------------------------------------------------------

-- 12. Optimization Runs (Supports Stock-Specific & Shared Modes)
CREATE TABLE IF NOT EXISTS optimization_runs (
    optimization_run_id BIGSERIAL PRIMARY KEY,
    run_name            VARCHAR(100) NOT NULL,
    optimization_mode   VARCHAR(20) NOT NULL CHECK (optimization_mode IN ('per_stock', 'shared')),
    training_start      DATE NOT NULL,
    training_end        DATE NOT NULL,
    validation_start    DATE,
    validation_end      DATE,
    population_size     INTEGER NOT NULL DEFAULT 30 CHECK (population_size > 0),
    generations         INTEGER NOT NULL DEFAULT 20 CHECK (generations > 0),
    random_seed         INTEGER NOT NULL DEFAULT 42,
    objective_name      VARCHAR(100) NOT NULL DEFAULT 'sharpe_ratio_with_complexity_penalty',
    configuration       JSONB NOT NULL,                    -- Mutation rate, crossover, elite_count
    status              VARCHAR(20) NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending', 'running', 'completed', 'failed')),
    best_fitness        NUMERIC(24,10),
    code_version        VARCHAR(100) NOT NULL,             -- Git commit hash
    data_cutoff_time    TIMESTAMPTZ NOT NULL,              -- Data cutoff for zero lookahead
    created_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 13. Optimization Run Stocks (Junction Table for per_stock & shared modes)
CREATE TABLE IF NOT EXISTS optimization_run_stocks (
    optimization_run_id BIGINT NOT NULL REFERENCES optimization_runs(optimization_run_id) ON DELETE CASCADE,
    stock_id            BIGINT NOT NULL REFERENCES stocks(stock_id) ON DELETE CASCADE,
    stock_role          VARCHAR(20) NOT NULL DEFAULT 'target' CHECK (stock_role IN ('target', 'basket_member')),
    PRIMARY KEY (optimization_run_id, stock_id)
);

-- 14. Strategy Configurations (Frozen Best Genomes per Stock or Shared)
CREATE TABLE IF NOT EXISTS strategy_configs (
    strategy_config_id  BIGSERIAL PRIMARY KEY,
    config_name         VARCHAR(100) NOT NULL,
    optimization_run_id BIGINT NOT NULL REFERENCES optimization_runs(optimization_run_id) ON DELETE CASCADE,
    stock_id            BIGINT REFERENCES stocks(stock_id) ON DELETE SET NULL, -- NULL for shared configurations
    parameters          JSONB NOT NULL,                    -- Frozen indicator & threshold settings
    inclusion_bits      JSONB NOT NULL,                    -- {"include_rsi": 1, "include_macd": 1, "include_ema": 1}
    train_metrics       JSONB DEFAULT '{}'::jsonb,         -- In-sample fitness & trades
    test_metrics        JSONB DEFAULT '{}'::jsonb,         -- Out-of-sample test results (vs Buy&Hold & Presets)
    verdict             TEXT,                              -- Honest outcome description
    is_active           BOOLEAN NOT NULL DEFAULT TRUE,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);


-- ------------------------------------------------------------------------------
-- MODULE 5: BACKTESTING & VERIFICATION
-- ------------------------------------------------------------------------------

-- 15. Backtest Runs (Chronological Out-of-Sample Verification)
CREATE TABLE IF NOT EXISTS backtest_runs (
    backtest_run_id     BIGSERIAL PRIMARY KEY,
    strategy_config_id  BIGINT REFERENCES strategy_configs(strategy_config_id) ON DELETE SET NULL,
    stock_id            BIGINT NOT NULL REFERENCES stocks(stock_id) ON DELETE CASCADE,
    period_start        DATE NOT NULL,
    period_end          DATE NOT NULL,
    initial_capital     NUMERIC(18,2) NOT NULL DEFAULT 1000000.00 CHECK (initial_capital > 0),
    transaction_cost_rate NUMERIC(10,8) NOT NULL DEFAULT 0.0025, -- 0.25% PSX fee
    execution_lag_bars  INTEGER NOT NULL DEFAULT 1 CHECK (execution_lag_bars >= 0), -- Day t signal traded at Day t+1
    benchmark_stock_id  BIGINT REFERENCES stocks(stock_id) ON DELETE SET NULL,     -- Benchmark index (KSE100)
    total_return        NUMERIC(18,6),
    annualized_return   NUMERIC(18,6),
    sharpe_ratio        NUMERIC(18,6),
    max_drawdown        NUMERIC(18,6),
    win_rate            NUMERIC(6,5),
    trades_count        INTEGER CHECK (trades_count >= 0),
    equity_curve        JSONB DEFAULT '[]'::jsonb,
    status              VARCHAR(20) NOT NULL DEFAULT 'completed'
                        CHECK (status IN ('pending', 'running', 'completed', 'failed')),
    code_version        VARCHAR(100) NOT NULL,             -- Git commit hash
    created_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_backtest_runs_stock ON backtest_runs(stock_id, period_start, period_end);


-- ------------------------------------------------------------------------------
-- MODULE 6: EXPLAINABLE AI ANALYSIS, CONFLICTS & HUMAN AUDIT TRAIL
-- ------------------------------------------------------------------------------

-- 16. Analysis Runs (Multi-Signal Snapshot for Frontend)
CREATE TABLE IF NOT EXISTS analysis_runs (
    analysis_id         BIGSERIAL PRIMARY KEY,
    session_id          VARCHAR(64),                       -- Supports guest / demo sessions
    stock_id            BIGINT NOT NULL REFERENCES stocks(stock_id) ON DELETE CASCADE,
    as_of_time          TIMESTAMPTZ NOT NULL,
    investment_goal     VARCHAR(50),                       -- 'short_term', 'medium_term', 'long_term'
    risk_profile        VARCHAR(30),                       -- 'conservative', 'moderate', 'aggressive'
    regime_code         VARCHAR(30) CHECK (regime_code IN ('Bullish', 'Sideways', 'Bearish')),
    confidence          NUMERIC(6,5) CHECK (confidence BETWEEN 0 AND 1),
    calibrated_prob     NUMERIC(6,5) CHECK (calibrated_prob BETWEEN 0 AND 1),
    indicator_snapshot  JSONB DEFAULT '{}'::jsonb,         -- Snapshot of lines displayed on chart
    recommendation      JSONB DEFAULT '{}'::jsonb,         -- Preset vs GA recommendation
    created_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_analysis_runs_lookup ON analysis_runs(stock_id, as_of_time DESC);
CREATE INDEX IF NOT EXISTS idx_analysis_runs_session ON analysis_runs(session_id);

-- 17. Analysis Conflicts & Disconfirmation Engine
-- Directly maps to InvestGen-Landing/backend/conflicts.py
CREATE TABLE IF NOT EXISTS analysis_conflicts (
    conflict_id         BIGSERIAL PRIMARY KEY,
    analysis_id         BIGINT NOT NULL REFERENCES analysis_runs(analysis_id) ON DELETE CASCADE,
    rule_code           VARCHAR(50) NOT NULL,              -- 'price_vs_ema_vs_macd', 'rsi_overbought_bullish', 'obv_divergence', 'volatility_spike'
    signal_a            VARCHAR(150) NOT NULL,             -- E.g. 'Price above EMA'
    signal_b            VARCHAR(150) NOT NULL,             -- E.g. 'Negative MACD momentum'
    severity            VARCHAR(20) NOT NULL CHECK (severity IN ('caution', 'warning', 'info')),
    description         TEXT NOT NULL,
    resolution_status   VARCHAR(30) NOT NULL DEFAULT 'unresolved'
                        CHECK (resolution_status IN ('unresolved', 'acknowledged', 'dismissed', 'resolved')),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_conflicts_analysis ON analysis_conflicts(analysis_id);

-- 18. Human-in-the-Loop Investment Decisions Trail
-- Directly maps to backend/storage.py log_decision() and API /api/decisions
CREATE TABLE IF NOT EXISTS investment_decisions (
    decision_id         BIGSERIAL PRIMARY KEY,
    session_id          VARCHAR(64) NOT NULL,              -- Prototype / user session ID
    analysis_id         BIGINT REFERENCES analysis_runs(analysis_id) ON DELETE SET NULL,
    stock_id            BIGINT REFERENCES stocks(stock_id) ON DELETE SET NULL,
    action              VARCHAR(50) NOT NULL
                        CHECK (action IN ('buy', 'sell', 'hold', 'no_action', 'accept', 'reject', 'add', 'modify', 'ask_why')),
    decision            VARCHAR(50),                       -- Normalized classification
    indicators_seen     JSONB DEFAULT '[]'::jsonb,         -- Audit snapshot of what the human saw
    note                TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_decisions_session ON investment_decisions(session_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_decisions_stock ON investment_decisions(stock_id, created_at DESC);


-- ==============================================================================
-- PHASE 2: EXTENDED PLATFORM (OPTIONAL / DEFERRED MODULES 19 - 28)
-- Implement when News Scraping, Sentiment Agents & User Accounts are active.
-- ==============================================================================

-- 19. News Sources
CREATE TABLE IF NOT EXISTS news_sources (
    news_source_id      BIGSERIAL PRIMARY KEY,
    source_name         VARCHAR(100) NOT NULL UNIQUE,      -- 'Dawn Business', 'Business Recorder'
    source_type         VARCHAR(30) NOT NULL,
    is_active           BOOLEAN NOT NULL DEFAULT TRUE
);

-- 20. News Articles
CREATE TABLE IF NOT EXISTS news_articles (
    article_id          BIGSERIAL PRIMARY KEY,
    news_source_id      BIGINT NOT NULL REFERENCES news_sources(news_source_id) ON DELETE CASCADE,
    title               VARCHAR(500) NOT NULL,
    url                 TEXT NOT NULL UNIQUE,
    published_at        TIMESTAMPTZ,
    content_hash        VARCHAR(64),
    summary             TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 21. Article Stock Links
CREATE TABLE IF NOT EXISTS article_stock_links (
    article_id          BIGINT NOT NULL REFERENCES news_articles(article_id) ON DELETE CASCADE,
    stock_id            BIGINT NOT NULL REFERENCES stocks(stock_id) ON DELETE CASCADE,
    relevance_score     NUMERIC(5,4) DEFAULT 1.0,
    PRIMARY KEY (article_id, stock_id)
);

-- 22. News Sentiments
CREATE TABLE IF NOT EXISTS news_sentiments (
    news_sentiment_id   BIGSERIAL PRIMARY KEY,
    article_id          BIGINT NOT NULL REFERENCES news_articles(article_id) ON DELETE CASCADE,
    sentiment_label     VARCHAR(20) NOT NULL CHECK (sentiment_label IN ('positive', 'negative', 'neutral')),
    sentiment_score     NUMERIC(10,8),
    confidence          NUMERIC(10,8),
    model_version       VARCHAR(100) NOT NULL,
    processed_at        TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 23. Users
CREATE TABLE IF NOT EXISTS users (
    user_id             BIGSERIAL PRIMARY KEY,
    email               VARCHAR(254) NOT NULL UNIQUE,
    password_hash       TEXT NOT NULL,
    full_name           VARCHAR(150),
    account_status      VARCHAR(20) NOT NULL DEFAULT 'active' CHECK (account_status IN ('active', 'suspended', 'pending')),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 24. User Investment Preferences
CREATE TABLE IF NOT EXISTS investment_preferences (
    user_id             BIGINT PRIMARY KEY REFERENCES users(user_id) ON DELETE CASCADE,
    investment_goal     VARCHAR(50) DEFAULT 'medium_term',
    risk_tolerance      VARCHAR(30) DEFAULT 'moderate',
    preferred_sectors   JSONB DEFAULT '[]'::jsonb,
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 25. Portfolios
CREATE TABLE IF NOT EXISTS portfolios (
    portfolio_id        BIGSERIAL PRIMARY KEY,
    user_id             BIGINT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    portfolio_name      VARCHAR(100) NOT NULL,
    base_currency       CHAR(3) NOT NULL DEFAULT 'PKR',
    created_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    updated_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 26. Portfolio Transactions Ledger
CREATE TABLE IF NOT EXISTS portfolio_transactions (
    transaction_id      BIGSERIAL PRIMARY KEY,
    portfolio_id        BIGINT NOT NULL REFERENCES portfolios(portfolio_id) ON DELETE CASCADE,
    stock_id            BIGINT NOT NULL REFERENCES stocks(stock_id) ON DELETE RESTRICT,
    transaction_type    VARCHAR(20) NOT NULL CHECK (transaction_type IN ('buy', 'sell', 'dividend', 'fee')),
    quantity            NUMERIC(24,4) NOT NULL CHECK (quantity > 0),
    unit_price          NUMERIC(18,4) NOT NULL CHECK (unit_price >= 0),
    fees                NUMERIC(18,4) NOT NULL DEFAULT 0 CHECK (fees >= 0),
    executed_at         TIMESTAMPTZ NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_port_tx_portfolio ON portfolio_transactions(portfolio_id, executed_at DESC);

-- 27. Watchlists
CREATE TABLE IF NOT EXISTS watchlists (
    watchlist_id        BIGSERIAL PRIMARY KEY,
    user_id             BIGINT NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    name                VARCHAR(100) NOT NULL,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

-- 28. Watchlist Items
CREATE TABLE IF NOT EXISTS watchlist_items (
    watchlist_id        BIGINT NOT NULL REFERENCES watchlists(watchlist_id) ON DELETE CASCADE,
    stock_id            BIGINT NOT NULL REFERENCES stocks(stock_id) ON DELETE CASCADE,
    added_at            TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (watchlist_id, stock_id)
);


-- ==============================================================================
-- ANALYTICAL VIEWS FOR REPORTING & FRONTEND CONSUMPTION
-- ==============================================================================

-- View 1: Latest Stock Price & Volume Snapshot
CREATE OR REPLACE VIEW v_latest_stock_prices AS
SELECT DISTINCT ON (s.stock_id)
    s.stock_id,
    s.symbol,
    s.company_name,
    s.sector,
    pb.bar_time AS last_trading_date,
    pb.close_price AS latest_close,
    pb.volume AS latest_volume,
    pb.turnover_value
FROM stocks s
JOIN price_bars pb ON s.stock_id = pb.stock_id AND pb.interval = '1d' AND pb.adjustment_type = 'raw'
WHERE s.is_active = TRUE
ORDER BY s.stock_id, pb.bar_time DESC;

-- View 2: Unresolved Walk-Forward Predictions (for Calibrator Worker)
CREATE OR REPLACE VIEW v_unresolved_predictions AS
SELECT
    cp.calibrated_pred_id,
    s.symbol,
    cp.as_of_time,
    cp.source,
    cp.regime_code,
    cp.raw_confidence,
    cp.calibrated_prob,
    cp.target_horizon_days,
    cp.created_at
FROM calibrated_predictions cp
JOIN stocks s ON cp.stock_id = s.stock_id
WHERE cp.resolved = FALSE
ORDER BY cp.as_of_time ASC;

-- View 3: Human Decision Audit Trail
CREATE OR REPLACE VIEW v_human_decision_audit AS
SELECT
    d.decision_id,
    d.session_id,
    s.symbol,
    d.action,
    d.decision,
    d.indicators_seen,
    d.note,
    d.created_at AS decision_time
FROM investment_decisions d
LEFT JOIN stocks s ON d.stock_id = s.stock_id
ORDER BY d.created_at DESC;


-- ==============================================================================
-- SEED ESSENTIAL METADATA (STANDARDS & REGISTRY)
-- ==============================================================================

-- Data Sources
INSERT INTO data_sources (source_name, source_type, description)
VALUES 
    ('PSX_Official_Daily', 'official_exchange', 'Official Pakistan Stock Exchange daily end-of-day market quote files'),
    ('PSX_Yearly_Archives', 'vendor_csv', 'PSX historical price archives back to inception 2000-2004'),
    ('Sarmaaya_Portal', 'scraping', 'Sarmaaya Financial historical company portals and metrics')
ON CONFLICT (source_name) DO NOTHING;

-- Standard Indicator Definitions
INSERT INTO indicator_definitions (name, display_name, category, description, formula_version, default_parameters)
VALUES
    ('rsi', 'Relative Strength Index', 'momentum', 'Measures speed and change of price movements (0-100)', 'v1', '{"period": 14}'::jsonb),
    ('macd', 'Moving Average Convergence Divergence', 'trend', 'Trend-following momentum indicator with signal line and histogram', 'v1', '{"fast": 12, "slow": 26, "signal": 9}'::jsonb),
    ('ema', 'Exponential Moving Average', 'trend', 'Weighted moving average giving higher priority to recent prices', 'v1', '{"period": 20}'::jsonb),
    ('bb', 'Bollinger Bands', 'volatility', 'Volatility bands placed above and below a moving average', 'v1', '{"period": 20, "std_dev": 2}'::jsonb),
    ('adx', 'Average Directional Index', 'trend', 'Quantifies trend strength regardless of trend direction', 'v1', '{"period": 14}'::jsonb),
    ('obv', 'On-Balance Volume', 'volume', 'Relates volume to price change to measure buying/selling pressure', 'v1', '{}'::jsonb),
    ('atr', 'Average True Range', 'volatility', 'Measures market volatility by decomposing range of an asset', 'v1', '{"period": 14}'::jsonb),
    ('stoch', 'Stochastic Oscillator', 'momentum', 'Compares closing price to price range over a given period', 'v1', '{"k_period": 14, "d_period": 3}'::jsonb)
ON CONFLICT (name, formula_version) DO NOTHING;

-- PSX Benchmark Index Universe
INSERT INTO stocks (symbol, company_name, sector, exchange, asset_type, is_tradable)
VALUES 
    ('KSE100', 'KSE 100 Index Benchmark', 'Benchmark Index', 'PSX', 'index', FALSE),
    ('ALLSHR', 'KSE All Shares Index', 'Market Index', 'PSX', 'index', FALSE),
    ('KMI30', 'KMI 30 Islamic Index', 'Islamic Index', 'PSX', 'index', FALSE)
ON CONFLICT (symbol) DO NOTHING;

-- ==============================================================================
-- END OF COMPLETE ENTERPRISE INVESTOPAK SCHEMA SPECIFICATION
-- ==============================================================================
