# InvestOPak — FYP1 Final Quantitative Architecture

## 1. End-to-End Quantitative Pipeline
1. **Market & Stock Data Layer (`backend/data/`)**: Daily PSX OHLCV CSVs (`stocks/*.csv`), `market_index_kse100_v2.parquet`, point-in-time fundamentals (`unified_fundamentals_v2.parquet`), pre-computed technical & news feature panels (`track_a_technical_panel.parquet`, `track_c_news_panel.parquet`), and `stock_sectors.json`.
2. **Offline Optimization (`backend/ga.py`)**: 3-fold walk-forward genetic algorithm optimizing chart indicator presets stored in `docs/ga_results/{ticker}.json` (non-blocking during live inference).
3. **Forecasting & Regime Layer (`backend/model_registry.py`, `backend/regime.py`)**:
   - **5D (`candidate_5d_tn.joblib`)**: Technical + News (`±2.0%` 3-class).
   - **10D (`candidate_10d_tnh.joblib`)**: Technical + News + KSE-100 20D momentum proxy (`±2.5%` 3-class).
   - **20D (`candidate_20d_tfn.joblib`)**: Technical + PIT Fundamental + News (`> 0.0%` binary).
   - **HMM Market Regime (`backend/regime.py`)**: Independent 5-seed, 3-state Gaussian HMM over volatility-scaled KSE-100 momentum.
4. **FYP1 Final Decision-Support Modules**:
   - **Investment Risk Engine (`backend/risk_engine.py`)**: 15 PIT risk & liquidity metrics + heuristic 0–100 risk score.
   - **Market & Sector Context (`backend/sector_context.py`)**: Relative strength, 60D beta/correlation, sector breadth & rank.
   - **Unified Conflict Detector (`backend/conflicts.py`)**: 6-category (`A–F`) rule-based disconfirmation with bank-aware & missing-news safeguards.
   - **Deterministic Recommendation Synthesizer (`backend/recommendation_synthesizer.py`)**: Risk-adjusted `BUY / HOLD / SELL / AVOID / ABSTAIN / INSUFFICIENT EVIDENCE` output.
5. **Presentation & API Layer (`backend/main.py`, `frontend/*.html`)**: FastAPI REST endpoints + `forecasting-lab.html`, `stock-details.html`, `market-overview.html`.
6. **FYP2 Deferred Scope (Preserved Untouched)**: LLM Investment Consultant, RAG Agent (`pgvector`), and LLM Disconfirmation Agent (`backend/agents/*`).
