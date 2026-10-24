# INVESTOPAK - Enterprise Relational Database Design & Architecture
**Target RDBMS:** PostgreSQL 15+  
**Project:** InvestOPak AI Decision-Support Platform for Pakistan Stock Exchange (PSX)  
**Schema Specification File:** [`InvestOPak/backend/db/schema.sql`](file:///c:/Users/FastComputer/Downloads/psx%20prototype/PSX-prototype-/InvestOPak/backend/db/schema.sql)  
**Backend DB Module:** [`InvestOPak/backend/db/`](file:///c:/Users/FastComputer/Downloads/psx%20prototype/PSX-prototype-/InvestOPak/backend/db/)

---

## 1. Executive Summary & Design Rationale

In accordance with **Chapter 5 (Section 5.6 Data Design)** of the InvestOPak FYP Specification, the data architecture cleanly decouples:
1. **File-based ingestion and archives:** Historical raw daily stock CSVs and offline optimization artifacts (JSON).
2. **Persistent Relational Database (PostgreSQL):** Enterprise relational schema managing canonical stock universe, calibrated predictions, genetic algorithm strategy configurations, conflict detection logs, and human-in-the-loop decision trails.

### Core Architectural Guarantees
- **Strict Determinism & Reproducibility:** Every regime model run, GA optimization, and backtest logs the exact git commit hash (`code_version`), random seed, parameter snapshot, and data cutoff timestamp.
- **Zero Look-Ahead Bias:** Every price bar, indicator value, financial statement, and regime inference enforces time barriers (`bar_time <= as_of_time` and `published_at <= as_of_time`).
- **Concurrent Series Preservation:** Raw exchange data, split-adjusted data, and total-return series are preserved side-by-side using composite keys without destructive overwrites.
- **Two-Phase Modular Layout:**
  - **Phase 1 (18 Tables):** Core Quantitative & Decision Platform (Stock universe, indicators, HMM regimes, Platt calibration, GA-Lite configs, backtests, conflict detection, and human audit trail).
  - **Phase 2 (10 Tables):** Extended Platform (News scraping, sentiment NLP agents, user accounts, and multi-user portfolios).

---

## 2. Entity-Relationship (ER) Architecture

```mermaid
erDiagram
    stocks ||--o{ price_bars : "records"
    stocks ||--o{ corporate_actions : "undergoes"
    stocks ||--o{ financial_statements : "publishes"
    stocks ||--o{ indicator_values : "computes"
    stocks ||--o{ market_regime_predictions : "evaluates"
    stocks ||--o{ calibrated_predictions : "tracks"
    stocks ||--o{ backtest_runs : "simulates"
    stocks ||--o{ analysis_runs : "generates"
    stocks ||--o{ investment_decisions : "audits"

    data_sources ||--o{ price_bars : "originates"
    indicator_definitions ||--o{ indicator_values : "defines"
    regime_model_runs ||--o{ market_regime_predictions : "produces"
    regime_model_runs ||--o{ calibration_models : "calibrates"
    calibration_models ||--o{ calibrated_predictions : "scales"

    optimization_runs ||--o{ optimization_run_stocks : "targets"
    optimization_runs ||--o{ strategy_configs : "discovers"
    strategy_configs ||--o{ backtest_runs : "evaluates"

    analysis_runs ||--o{ analysis_conflicts : "detects"
    analysis_runs ||--o{ investment_decisions : "informs"

    users ||--o{ investment_preferences : "configures"
    users ||--o{ portfolios : "manages"
    portfolios ||--o{ portfolio_transactions : "contains"
    users ||--o{ watchlists : "creates"
    watchlists ||--o{ watchlist_items : "contains"
    news_sources ||--o{ news_articles : "publishes"
    news_articles ||--o{ news_sentiments : "analyzed_by"
    news_articles ||--o{ article_stock_links : "mentions"
```

---

## 3. Detailed Module Breakdown

### Phase 1: Core Quantitative & Decision Platform (18 Tables)

#### Module 1: Market Data & PSX Universe (Tables 1–5)
- **`stocks`**: Master PSX universe (812+ tickers discovered). Categorized into `equity`, `index` (e.g. KSE100, KMI30), `etf`, `debt`. Tracks active trading status and regular lot size (500 shares).
- **`data_sources`**: Ingestion audit log registering official PSX portals, historical yearly archives, and data feeds.
- **`price_bars`**: High-performance OHLCV table with composite primary key `(stock_id, interval, bar_time, adjustment_type)`. Enforces price envelope integrity check (`high >= low`, `high >= open`, `high >= close`, etc.).
- **`corporate_actions`**: Historical cash dividends, bonus share issues, and stock splits with exact adjustment ratios.
- **`financial_statements`**: Fundamental quarterly, half-yearly, and annual financial statements with explicit `published_at` lookahead barrier.

#### Module 2: Technical Indicators & HMM Regimes (Tables 6–9)
- **`indicator_definitions`**: Central catalog of technical indicators (RSI, MACD, EMA, Bollinger Bands, ADX, OBV, ATR, Stochastic) and versioned parameter schemas.
- **`indicator_values`**: Calculated indicator points with deterministic SHA-256 parameter hashing to enable rapid index lookups.
- **`regime_model_runs`**: Tracks Gaussian HMM ensemble runs (5 seeds: 0, 1, 2, 3, 4), feature definitions (`trend_scaled`), AIC/BIC model selection metrics, and code commit hashes.
- **`market_regime_predictions`**: Discrete regime states (`Bullish`, `Sideways`, `Bearish`) and soft-voting ensemble probabilities summing strictly to 1.0.

#### Module 3: Probability Calibration Engine (Tables 10–11)
- **`calibration_models`**: Platt scaling model coefficients ($A, B$), empirical reliability bins (10 quantile bins), Expected Calibration Error (ECE), and Brier score before vs. after calibration.
- **`calibrated_predictions`**: Walk-forward and live regime predictions with forward 20-day return tracking (`fwd_return`) and binary hit resolution (`hit = 0` or `1`).

#### Module 4: Genetic Algorithm (GA-Lite) Parameter Tuning (Tables 12–14)
- **`optimization_runs`**: Evolutionary indicator tuning jobs supporting both **single-stock** (`per_stock`) and **shared market basket** modes. Logs population size, generation count, complexity penalties, and data cutoff dates.
- **`optimization_run_stocks`**: Junction table associating target tickers or basket members with GA optimization runs.
- **`strategy_configs`**: Optimized parameter genomes (indicator inclusion bitmasks, buy/sell thresholds) alongside honest in-sample vs out-of-sample test metrics.

#### Module 5: Backtesting & Performance Verification (Table 15)
- **`backtest_runs`**: Realistic backtesting simulations enforcing a **1-day execution lag** (day $t$ signal traded on day $t+1$), **0.25% PSX broker & tax fees**, and benchmark comparison against KSE-100.

#### Module 6: Explainable AI Analysis, Conflicts & Decision Audit (Tables 16–18)
- **`analysis_runs`**: Consolidated analysis snapshot displayed to retail investors on the frontend.
- **`analysis_conflicts`**: Rule-based conflict detection engine capturing contradictory signals (e.g. Price > EMA but negative MACD momentum, or RSI overbought in bullish regime).
- **`investment_decisions`**: Complete audit trail of human-in-the-loop decisions (`buy`, `sell`, `hold`, `accept`, `reject`, `modify`, `ask_why`), capturing user notes and the exact indicators reviewed.

---

### Phase 2: Extended Platform (Tables 19–28)
- **News & Sentiment NLP (Tables 19–22):** `news_sources`, `news_articles`, `article_stock_links`, `news_sentiments`.
- **User Accounts & Portfolios (Tables 23–28):** `users`, `investment_preferences`, `portfolios`, `portfolio_transactions`, `watchlists`, `watchlist_items`.

---

## 4. Analytical Views

Three database views are provided out-of-the-box for high-throughput reporting:
1. **`v_latest_stock_prices`**: Instant snapshot of latest close price, volume, and trading day for all active PSX stocks.
2. **`v_unresolved_predictions`**: Queue of pending predictions awaiting future price data resolution.
3. **`v_human_decision_audit`**: Readable audit log joining user decisions with stock symbols and indicator snapshots.

---

## 5. How to Deploy & Verify with PostgreSQL

### Option A: Using Docker (Fastest)
```powershell
# 1. Run PostgreSQL 15 container
docker run --name investopak-postgres -e POSTGRES_PASSWORD=postgres -e POSTGRES_DB=investopak -p 5432:5432 -d postgres:15-alpine

# 2. Set environment variable
$env:DATABASE_URL="postgresql://postgres:postgres@localhost:5432/investopak"

# 3. Apply schema and seed stocks
python -m backend.db.seed
```

### Option B: Using Local PostgreSQL / Cloud (Neon, Supabase, AWS RDS)
1. In your PostgreSQL client (pgAdmin, DBeaver, or psql):
   ```sql
   \i database/schema.sql
   ```
2. In your `.env` or environment:
   ```bash
   DATABASE_URL=postgresql://<user>:<password>@<host>:5432/investopak
   ```
3. Run the automated seeder:
   ```powershell
   python -m backend.db.seed
   ```

### Option C: Standalone Python Verification Utility
```powershell
# Check connection status
python -m backend.db.database --check

# Initialize schema from Python
python -m backend.db.database --init
```
