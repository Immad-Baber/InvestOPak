# 04 — Software Requirements and Traceability Matrix

> **Note:** Original Mid-Report Requirement IDs (`REQ-*` / `UC-*`) are not stored in the repository. Functional capabilities below are inventoried from actual code so they can be mapped to the Mid-Report IDs.

| Functional Area | Implementation File & Symbol | API Endpoint | Frontend Component | Test Evidence | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **User Auth & Profile** | `backend/auth.py` | `/api/auth/*` (in `main.py` / `auth.py`) | `login.html`, `signup.html`, `forgot-password.html`, `profile.html`, `js/auth.js` | `tests/test_auth.py` | Implemented and verified |
| **Stock Universe & Candles** | `backend/data_loader.py`, `backend/live_market.py` | `GET /api/stocks`, `/api/stocks/{t}/candles`, `/api/market/quote/{t}` | `all-stocks.html`, `stock-details.html`, `js/live-candle.js` | `tests/test_data_loader.py` | Implemented and verified |
| **Technical Indicators & Patterns** | `backend/indicators.py`, `backend/technical_engine.py` | `GET /api/stocks/{t}/technical`, `/api/stocks/{t}/analysis` | `pattern-terminal.html`, `js/pattern-terminal.js`, `js/technical-engine.js` | `tests/test_indicators.py`, `tests/test_technical_engine.py` | Implemented and verified |
| **GA Optimization** | `backend/ga.py`, `ga_batch.py`, `ga_worker.py` | `POST /api/optimization/run`, `GET /api/engine/ga/{t}` | `forecasting-lab.html` | `tests/test_ga.py` | Implemented and verified |
| **HMM Regime Detection** | `backend/regime.py`, `backend/eval_regime.py` | `GET /api/market/regime` | `market-overview.html`, `dashboard.html` | `tests/test_regime.py`, `tests/test_eval_regime.py` (Python 3.12) | Implemented and verified |
| **PIT Fundamentals** | `backend/fundamental_engine.py`, `fundamental_data.py` | `GET /api/stocks/{t}/fundamental` | `stock-details.html`, `forecasting-lab.html` | `tests/test_fundamental_engine.py` | Implemented and verified |
| **News Sentiment (FinBERT)** | `backend/news.py`, `module 2 news sentiment analysis/` | `GET /api/news/live`, `/api/news/catalysts`, `POST /api/news/sync` | `js/news.js`, `dashboard.html` | `tests/test_fyp1_quantitative_engine.py` | Implemented and verified |
| **Risk, Sector & Conflicts** | `backend/risk_engine.py`, `sector_context.py`, `conflicts.py` | `GET /api/stocks/{t}/{risk,sector-context,conflicts}` | `stock-details.html`, `forecasting-lab.html` | `tests/test_conflicts.py`, `tests/test_fyp1_quantitative_engine.py` | Implemented and verified |
| **Calibrated ML Forecasting & SHAP** | `backend/model_registry.py`, `ml_engine.py`, `explainability_engine.py` | `GET /api/ml/predict/{t}`, `/api/ml/explain/{t}` | `forecasting-lab.html` | `tests/test_ml_engine.py`, `tests/test_explainability_engine.py` | Implemented and verified |
| **Recommendation Synthesis** | `backend/recommendation_synthesizer.py`, `recommender.py` | `GET /api/stocks/{t}/recommendation` | `stock-details.html`, `forecasting-lab.html` | `tests/test_recommender.py` | Implemented and verified |
| **PDF Report Export** | `backend/pdf_export.py` | `GET /api/v2/forecasting-lab/export-pdf/{t}` | `forecasting-lab.html` | `tests/test_fyp1_quantitative_engine.py` | Implemented and verified |
| **LLM / RAG / pgvector / Multi-Agent** | `InvestOPak/backend/agents/*` (stubbed/frozen), `schema.sql` (`research.document_chunks`, `chunk_embeddings`) | None active | None | None | **Planned for FYP-2** |
