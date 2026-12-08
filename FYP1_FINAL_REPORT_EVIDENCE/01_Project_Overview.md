# 01 — Complete Current Project Overview

## 1. Project Purpose & Scope
InvestOPak (`F26-014`) is a quantitative stock analysis and decision-support platform for the **Pakistan Stock Exchange (PSX)**.  
- **FYP-1 Scope (Implemented):** Data ingestion & quality auditing, technical indicator engine, Genetic Algorithm (GA) parameter optimization, 3-state Gaussian HMM regime detection, point-in-time (PIT) fundamental scoring, FinBERT news sentiment analysis, investment risk scoring, multimodal conflict detection, calibrated multi-horizon ML forecasting (`5D`, `10D`, `20D`), and a multi-page web dashboard with PostgreSQL authentication.
- **FYP-2 Scope (Planned / Not Implemented):** LLM natural-language reasoning, RAG pipeline, `pgvector` semantic document retrieval, and multi-agent orchestration.

## 2. Technology Stack & Dependency Versions
Source: `InvestOPak/requirements.txt`, `InvestOPak/requirements-pinned.txt`, `docs/reports/FINAL_FYP1_FREEZE_REPORT.md`
- **Runtime:** Python `3.12.10` (canonical verified with `hmmlearn==0.3.3`) / Python `3.14` (without `hmmlearn` wheel)
- **Web Framework:** `fastapi>=0.110`, `uvicorn[standard]>=0.29`, `httpx>=0.27.0`
- **Data & ML:** `pandas>=2.0`, `numpy>=1.26`, `scikit-learn>=1.4.0` (`1.9.0`/`1.9.1`), `scipy>=1.11.0`, `joblib>=1.3.0`, `pyarrow>=14.0.0`, `hmmlearn>=0.3.0` (`0.3.3`), `shap>=0.45.0`, `xgboost>=2.0.0`
- **Database:** PostgreSQL (via Tailscale), `sqlalchemy>=2.0`, `psycopg2-binary>=2.9`
- **Market Data & News:** `pypsx>=2.5.2`, `psxdata`, `feedparser>=6.0`, `python-dotenv>=1.0.0`
- **PDF & Testing:** `reportlab>=4.0.0`, `pytest>=8.0`
- **Frontend:** Vanilla HTML5, CSS3, ES6 JavaScript (`InvestOPak/frontend/*.html`, `InvestOPak/frontend/js/*.js`)

## 3. Complete Module Inventory
- **Application (`InvestOPak/`):**
  - `backend/`: 37 Python modules (`main.py`, `auth.py`, `technical_engine.py`, `indicators.py`, `ga.py`, `regime.py`, `fundamental_engine.py`, `fundamental_data.py`, `news.py`, `risk_engine.py`, `sector_context.py`, `conflicts.py`, `recommendation_synthesizer.py`, `ml_engine.py`, `model_registry.py`, `explainability_engine.py`, `dataset_builder.py`, `data_loader.py`, `backtest.py`, `calibration.py`, `walkforward.py`, `track_record.py`, `live_market.py`, `pdf_export.py`, `storage.py`, `system_health.py`, etc.)
  - `frontend/`: 30 HTML pages + 14 JS modules
  - `tests/`: 21 test suites (`test_*.py`)
- **Offline / Research Pipelines:**
  - `module 0 data preparation and quality/`: OHLCV cleaning, corporate-action/discontinuity audits, ticker resolution
  - `module 2 news sentiment analysis/`: FinBERT (`ProsusAI/finbert`) sentiment pipeline & evaluation (frozen)
  - `independent_forecasting_v2/`: Track A (technical), Track B (fundamental), Track C (news) independent experiments
  - `investopak_fusion_research/`: `train_purged_v3_models.py`, `preprocessor.py`, `eval_candidate_baselines_and_cis.py`

## 4. End-to-End User Journey
1. User registers/logs in (`signup.html`, `login.html`, `auth.js` -> `/api/auth/*` in `auth.py` backed by `app.users` / `app.user_sessions`).
2. User views market overview & regimes (`dashboard.html`, `market-overview.html` -> `/api/market/regime`, `/api/market/quotes`, `/api/news/live`).
3. User screens/compares PSX stocks (`screener.html`, `all-stocks.html`, `compare.html` -> `/api/stocks`).
4. User opens a stock (`stock-details.html` / `forecasting-lab.html`) -> backend computes technicals, GA parameters, PIT fundamentals, news sentiment, risk score, sector context, multimodal conflicts, calibrated `5D/10D/20D` probabilities, and synthesized `BUY/HOLD/WAIT/SELL/AVOID/ABSTAIN` recommendation, with optional PDF export (`/api/v2/forecasting-lab/export-pdf/{ticker}`).
