# INVESTOPAK: System Requirements & Architectural Design (Chapters 4 & 5)

This document provides the formal **Software Requirements Specification (SRS)** and **System Design** for the INVESTOPAK PSX AI-guided technical analysis platform.

---

# CHAPTER 4: SOFTWARE REQUIREMENTS SPECIFICATION (SRS)

## 4.1 System Overview & User Profiles
INVESTOPAK is a human-in-the-loop, AI-assisted decision-support platform tailored for equities listed on the Pakistan Stock Exchange (PSX). It assists both retail investors seeking horizon-appropriate guidance and active technical traders requiring multi-regime risk characterisation.

---

## 4.2 Use Cases

### UC-1: Characterise Market Regime
* **Actor**: Retail Investor / Analyst
* **Description**: User requests technical characterisation for a specific PSX ticker.
* **Preconditions**: Valid PSX ticker exists in `backend/data/stocks/` with at least 250 rows.
* **Postconditions**: The system classifies the market into Trending Bullish, Trending Bearish, or Sideways, returns ensemble posterior probabilities, and charts price action with regime background shading.

### UC-2: Interactive Stock Screening & Indicator Recommendation
* **Actor**: User
* **Description**: User engages with the interactive chat interface, specifying investment horizon (Long-term, Short-term, Exploring) and risk appetite (Conservative, Balanced, Aggressive).
* **Postconditions**: System computes relevant technical indicator presets and presents a concise recommendation with quantitative rationales.

### UC-3: Rule-Based Disconfirmation & Conflict Detection
* **Actor**: Automated System
* **Description**: Before finalizing an assessment, the system audits indicator signals against price trends and regime states to uncover contradictions (e.g. overbought RSI in a bullish run, price vs MACD divergence, OBV volume divergence, volatility spikes).
* **Postconditions**: Conflicts are highlighted in a prominent Disconfirmation Card with actionable safeguard recommendations.

### UC-4: Human-in-the-Loop Decision Logging
* **Actor**: User
* **Description**: The user exercises human judgment by accepting, adding, or removing recommended indicators.
* **Postconditions**: Actions are persisted into the local SQLite audit log (`investopak.db`) for compliance and iterative feedback.

---

## 4.3 Numbered Functional Requirements (FRs)

* **FR-1 [Data Ingestion & Cleaning]**: The system shall ingest per-stock CSV files from `backend/data/stocks/`, sanitize numeric values, resolve date formatting ambiguities, repair missing OHLC fields to Close price, and enforce $High \ge Close \ge Low$.
* **FR-2 [Technical Indicator Engine]**: The system shall compute technical indicators (EMA, SMA, RSI, MACD, Bollinger Bands, ATR, ADX, OBV, Stochastic) strictly on historical data without look-ahead bias.
* **FR-3 [HMM Regime Detection]**: The system shall fit an ensemble of 5 Gaussian Hidden Markov Models (3 states) using log-return, 10-day volatility, and 20-day momentum features, applying soft voting and run-length smoothing ($\ge 5$ days).
* **FR-4 [Adaptive Recommendation]**: The system shall map detected regime states, user horizon goals, and risk profiles to recommended indicator sets with generated plain-language justifications.
* **FR-5 [Conflict Detection / Disconfirmation]**: The system shall detect trend-momentum divergences, overbought/oversold regime clashes, OBV volume divergences, and ATR volatility spikes, returning structured conflict alerts: `[{rule, severity, text}]`.
* **FR-6 [Interactive Screener Interface]**: The system shall provide a conversational UI guiding users through goal selection, stock input, indicator exploration, conflict warnings, and final synthesis.
* **FR-7 [Lightweight Chart Visualization]**: The system shall visualize candlestick price history, indicator overlays, and regime background shading using TradingView Lightweight Charts.
* **FR-8 [Decision Audit Trail]**: The system shall record all user choices (accept, reject, add, modify) alongside session IDs, timestamps, and active indicators in an SQLite database.
* **FR-9 [Under the Hood Diagnostics]**: The system shall expose model agreement metrics, regime statistics, data quality summaries, GA optimization parameters, and raw JSON payloads in an expandable diagnostics panel.
* **FR-10 [API Error Handling & Validation]**: The REST API shall return HTTP 404 for unknown tickers, HTTP 422 for invalid goals/risk values, and HTTP 400 for tickers with insufficient history ($< 250$ rows).

---

## 4.4 Numbered Non-Functional Requirements (NFRs)

* **NFR-1 [Determinism]**: Identical data and random seeds shall produce identical regime classifications, indicator values, and recommendations.
* **NFR-2 [Zero Look-Ahead Integrity]**: Calculations computed as of date $T$ shall only access rows with timestamp $\le T$.
* **NFR-3 [Response Latency]**: Core API endpoints (`/api/stocks/{ticker}/analysis`) shall respond in $< 800\text{ ms}$ on standard multi-core hardware.
* **NFR-4 [Auditability & Persistence]**: Every interactive human decision and model prediction shall be logged with UTC timestamps in local SQLite storage.
* **NFR-5 [Graceful Degradation]**: If the FastAPI backend service is offline, the frontend shall display an informative offline status and fall back to pre-cached client demonstrations without crashing.
* **NFR-6 [Automated Testability]**: All business logic, API routes, data loaders, backtesters, and conflict rules shall be validated through automated test suites.

---

## 4.5 Requirements Traceability Matrix (RTM)

| Req ID | Requirement Summary | Implementation Source | Verification Test |
| :--- | :--- | :--- | :--- |
| **FR-1** | Data ingestion & normalization | `backend/data_loader.py` | `tests/test_data_loader.py` |
| **FR-2** | Technical indicator engine | `backend/indicators.py` | `tests/test_indicators.py` |
| **FR-3** | Ensemble HMM regime detection | `backend/regime.py` | `tests/test_regime.py` |
| **FR-4** | Goal/risk indicator recommendation | `backend/recommender.py` | `tests/test_recommender.py` |
| **FR-5** | Rule-based conflict detection | `backend/conflicts.py` | `tests/test_conflicts.py` |
| **FR-6** | Interactive screener chat flow | `screener-demo.html` | Browser verification / UI test |
| **FR-7** | Candlestick & overlay charting | `screener-demo.html` | Visual verification |
| **FR-8** | Decision audit trail logging | `backend/storage.py` | `tests/test_api.py`, `tests/test_storage.py` |
| **FR-9** | Under the Hood engine panel | `screener-demo.html` | Browser verification |
| **FR-10**| REST API validation (404, 422, 400) | `backend/main.py` | `tests/test_api.py` |

---

# CHAPTER 5: SYSTEM DESIGN

## 5.1 Architecture Overview
INVESTOPAK follows a decoupled, three-tier architecture:
1. **Presentation Layer**: Vanilla HTML5/CSS3 and JavaScript (ES6) utilizing TradingView Lightweight Charts and FontAwesome CDN assets.
2. **Application & Service Layer**: FastAPI REST API providing endpoints for health, data inventory, analysis, and decision auditing.
3. **Quantitative & Persistence Layer**: Python data science core (`pandas`, `numpy`, `hmmlearn`, `scikit-learn`) coupled with a local SQLite database (`investopak.db`).

```mermaid
graph TD
    UI["Frontend Client (screener-demo.html)"] -->|HTTP / JSON| API["FastAPI Application (backend/main.py)"]
    API --> SVC["Service Orchestrator (backend/service.py)"]
    SVC --> DL["Data Loader (backend/data_loader.py)"]
    SVC --> REG["Ensemble HMM (backend/regime.py)"]
    SVC --> IND["Indicators (backend/indicators.py)"]
    SVC --> REC["Recommender (backend/recommender.py)"]
    SVC --> CONF["Conflict Engine (backend/conflicts.py)"]
    API --> ST["Storage Manager (backend/storage.py)"]
    ST --> DB[("SQLite Database: investopak.db")]
    DL --> CSV[("Local Stocks CSV Repository")]
```

---

## 5.2 Interactive Chat-Flow Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Browser as Frontend (screener-demo.html)
    participant API as FastAPI (backend/main.py)
    participant Engine as Quantitative Engine (service.py)
    participant DB as SQLite (investopak.db)

    User->>Browser: Selects Goal & Risk Appetite
    User->>Browser: Inputs Stock Ticker (e.g. LUCK)
    Browser->>Browser: Displays Loading State Spinner
    Browser->>API: GET /api/stocks/LUCK/analysis?goal=...&risk=...
    API->>Engine: analyze(ticker, goal, risk)
    Engine->>Engine: Load CSV -> Compute Indicators -> Detect HMM Regime
    Engine->>Engine: Run Conflict Checks (backend.conflicts)
    Engine->>DB: Log Model Prediction (predictions table)
    Engine-->>API: Analysis Payload (Candles, Regime, Conflicts, Recs)
    API-->>Browser: HTTP 200 JSON
    Browser->>Browser: Render Candles, Active Indicators & "Under the Hood" Diagnostics
    Browser->>User: Displays Regime & AI Recommendations
    User->>Browser: Accepts / Adds / Removes Indicators
    Browser->>API: POST /api/decisions {session_id, action, indicators}
    API->>DB: INSERT into decisions table
    DB-->>API: Logged
    API-->>Browser: HTTP 200 {id: ...}
    Browser->>Browser: Refresh Decision Audit Trail Panel
    Browser->>User: Render Rule-Based Disconfirmation Card & Final Assessment
```

---

## 5.3 Database Entity Relationship Diagram (ERD)

```mermaid
erDiagram
    DECISIONS {
        int id PK "Auto Increment"
        string session_id "UUID or Session Hash"
        string ticker "PSX Stock Symbol (e.g. LUCK)"
        string action "accept | reject | add | modify"
        string indicators "JSON Array of active indicators"
        string note "Optional user reasoning"
        string created_at "ISO-8601 UTC Timestamp"
    }

    PREDICTIONS {
        int id PK "Auto Increment"
        string ticker "PSX Stock Symbol"
        string as_of "Reference Trading Date (YYYY-MM-DD)"
        string regime "Bullish | Sideways | Bearish"
        float confidence "Ensemble posterior (0.0 to 1.0)"
        string created_at "ISO-8601 UTC Timestamp"
        float fwd_return_20d "20-day Forward Return"
        int resolved "0 = Pending, 1 = Resolved"
        int hit "1 = True, 0 = False"
        string source "live | walkforward"
    }
```

---

## 5.4 Evolution from Static Prototype to Technical Engine

1. **Initial Prototype (v1-v3)**:
   * Pure client-side static mockups with simulated `Math.random()` synthetic candles.
   * Hardcoded indicator overlays and simulated mock historical vector contradictions.
2. **Current Mid Implementation (v5)**:
   * **Real Market Data**: Connected to 25+ years of historical daily PSX data with automated cleaning and date parsing.
   * **Quantitative Foundation**: 5-seed Gaussian HMM ensemble with zero-lookahead walk-forward fitting.
   * **Rule-Based Disconfirmation**: Deterministic divergence checks replacing placeholder text.
   * **Audited Decision Capture**: Full SQLite persistence capturing human-in-the-loop decisions for auditability and compliance.
   * **Transparent Diagnostics**: Real-time "Under the Hood" panel revealing model agreement, data quality, and Genetic Algorithm results.
