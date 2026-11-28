# InvestOPak — FYP1 Mid vs. FYP1 Final Architecture Comparison

| Component | FYP1 Mid Status | FYP1 Final Status | Evidence / Module |
|---|---|---|---|
| **Technical & Fundamental Panels** | Implemented | Preserved & Verified | `track_a_technical_panel.parquet`, `unified_fundamentals_v2.parquet` |
| **FinBERT News Sentiment** | Implemented (sparse coverage) | Frozen / Untouched (per scope) | `track_c_news_panel.parquet`, `stacked_calibrator_v1.joblib` |
| **5D / 10D / 20D Forecasting** | Implemented | Preserved (SHA-256 & 10-stock parity verified) | `candidate_5d_tn.joblib`, `candidate_10d_tnh.joblib`, `candidate_20d_tfn.joblib` |
| **HMM Market Regime** | Discrepancy: `regime.py` vs 10D momentum proxy | Forensically verified & compared in isolation | `backend/regime.py` vs `candidate_10d_tnh.joblib` |
| **Probability Calibration** | In-sample 2024 temperature (`T < 1`) | Leakage audited; OOS `T` quantified | `CALIBRATION_AND_LEAKAGE_AUDIT.md` |
| **Investment Risk Engine** | Missing (only feature-level vol) | **Implemented** (15 metrics + heuristic score + API) | `backend/risk_engine.py`, `GET /api/stocks/{t}/risk` |
| **Market & Sector Context** | Missing in production | **Implemented** (RS, beta, corr, breadth, rank + API) | `backend/sector_context.py`, `GET /api/stocks/{t}/sector-context` |
| **Rule-Based Conflict Detector** | Fragmented inline checks | **Implemented** (Unified 6-category A–F + API) | `backend/conflicts.py`, `GET /api/stocks/{t}/conflicts` |
| **Recommendation Synthesizer** | Missing (probabilities only) | **Implemented** (`BUY/HOLD/SELL/AVOID/ABSTAIN` + API) | `backend/recommendation_synthesizer.py` |
| **Genetic Algorithm (GA)** | Unclear live vs offline role | Verified as **offline** chart-overlay optimizer | `backend/ga.py`, `docs/ga_results/*.json` |
| **LLM / RAG / Disconfirmation Agents** | Prototype stubs | Preserved untouched for FYP2 | `backend/agents/*` |
