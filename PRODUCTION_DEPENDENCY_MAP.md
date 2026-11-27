# InvestOPak — Production Dependency Map & Runtime Architecture

**Document Version:** 1.0.0  
**Date:** November 27, 2026  
**Status:** Architectural Blueprint for Repository Consolidation  
**Target:** 100% Self-Contained Deployment inside `InvestOPak/`  

---

## 1. System Overview

The InvestOPak web application consists of:
- **Backend:** FastAPI REST API server (port 8000) running with Uvicorn.
- **Frontend:** React / Vite dashboard & Forecasting Lab (port 5173).
- **Databases:** PostgreSQL (production news/statements) + SQLite (`investopak.db` for user portfolios, assessment history, and shadow audit).
- **ML Subsystems:** HistGradientBoosting multi-horizon candidate models (5D, 10D, 20D), legacy production model, HMM regime detector, FinBERT news sentiment, and Point-in-Time fundamental statements.

Currently, the backend dynamically resolves files across parent and sister folders (`../independent_forecasting_v2`, `../investopak_fusion_research`, `../psx all data`). The goal of this cleanup consolidation is to **relocate all essential production assets into `InvestOPak/`**, eliminating all external cross-directory path resolution.

---

## 2. Production Feature to Asset Dependency Matrix

| Production Feature / Endpoint | Code Files Responsible | Critical Data / Model Files | Current Location | Consolidated Target Location | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Stock Forecasting Lab** (`/api/forecast/lab`) | `backend/model_registry.py` | `candidate_5d_tn.joblib`<br>`candidate_10d_tnh.joblib`<br>`candidate_20d_tfn.joblib`<br>`candidate_models_manifest.json` | `investopak_fusion_research/models/` | `InvestOPak/backend/models/` | **CONSOLIDATE** |
| **Point-in-Time Multi-Modal Panels** | `backend/model_registry.py` | `track_a_technical_panel.parquet` (94.8 MB)<br>`track_b_fundamental_panel.parquet` (9.8 MB)<br>`track_c_news_panel.parquet` (9.5 MB)<br>`market_index_kse100_v2.parquet` (0.28 MB) | `independent_forecasting_v2/data_v2/` | `InvestOPak/backend/data/` | **CONSOLIDATE** |
| **Decision-Support & Rankings** (`/api/rankings`, `/api/predict`) | `InvestOPak_Fusion_v1/production/api.py`<br>`InvestOPak_Fusion_v1/production/service.py` | `unified_features_2021_2026.parquet`<br>`production_model.joblib` | `InvestOPak_Fusion_v1/production/` | `InvestOPak/backend/production_decision/` | **CONSOLIDATE** |
| **Evidence & RAG Agent** (`/api/agent/rag`) | `backend/agents/rag_agent.py` | `master_news_corpus.parquet` (6.56 MB) | `psx all data/7_news_and_sentiment/` (and `InvestOPak/news data/`) | `InvestOPak/backend/data/master_news_corpus.parquet` | **CONSOLIDATE** |
| **Continuous Holdout Metrics** (`/api/model/statistical_tests`) | `backend/model_registry.py` | `STATISTICAL_TESTS_AND_CIS.json` (5.2 KB) | `investopak_fusion_research/continuous_holdout_verification/` | `InvestOPak/backend/data/STATISTICAL_TESTS_AND_CIS.json` | **CONSOLIDATE** |
| **Fundamentals Data & Seeder** (`/api/fundamentals`) | `backend/fundamental_data.py`<br>`backend/seed_all_fundamentals.py` | `fundamentals_statements_cleaned.parquet` (0.38 MB)<br>`stock_sectors.json` | `module 0 data preparation and quality/artifacts/cleaned/v1.0.1/` | `InvestOPak/backend/data/fundamentals_statements_cleaned.parquet` | **CONSOLIDATE** |
| **Historical & Live OHLCV Data** (`/api/chart`, `/api/stock/{ticker}`) | `backend/data_loader.py`<br>`backend/live_market.py` | `InvestOPak/backend/data/stocks/*.csv` (500+ CSVs) | `InvestOPak/backend/data/stocks/` | `InvestOPak/backend/data/stocks/` | **KEEP (In Place)** |
| **Live News & Sentiment** (`/api/news/feed`) | `backend/news.py` | `live_news_cache.json`<br>`financial_news_historical_2002_2026.csv` | `InvestOPak/backend/data/` | `InvestOPak/backend/data/` | **KEEP (In Place)** |
| **HMM Market Regime Detection** (`/api/regime`) | `backend/regime.py` | Built-in Baum-Welch GaussianHMM ensemble (`hmmlearn`) | Internal python module | `InvestOPak/backend/regime.py` | **KEEP (In Place)** |
| **Technical Indicators & Genetic Algorithm** (`/api/ga/backtest`) | `backend/technical_engine.py`<br>`backend/ga.py`<br>`backend/indicators.py` | Algorithmic (TA-Lib, custom indicators, GA optimizer) | Internal python module | `InvestOPak/backend/` | **KEEP (In Place)** |
| **Critic & Orchestrator Agents** (`/api/agent/orchestrator`) | `backend/agents/orchestrator.py`<br>`backend/agents/critic_agent.py` | `shadow_evaluation.db` | `investopak_fusion_research/final_fyp2_reconciliation/` | `InvestOPak/backend/investopak.db` (unified) | **CONSOLIDATE** |
| **PDF Institutional Export** (`/api/pdf/export`) | `backend/pdf_export.py` | ReportLab PDF engine | Internal python module | `InvestOPak/backend/pdf_export.py` | **KEEP (In Place)** |
| **System Health & Pre-flight Diagnostics** (`/api/system/health`) | `backend/system_health.py` | Diagnostic verifier | Internal python module | `InvestOPak/backend/system_health.py` | **KEEP (In Place)** |

---

## 3. Post-Consolidation Path Resolution

Currently, `model_registry.py` uses dynamic fallback logic:
```python
_BACKEND_DIR = Path(__file__).resolve().parent
_INVESTOPAK_DIR = _BACKEND_DIR.parent
_REPO_DIR = _INVESTOPAK_DIR.parent
_PARENT_ROOT = _REPO_DIR.parent
```
After consolidation, all candidate models and datasets reside strictly within `InvestOPak/backend/`:
```python
BACKEND_DIR = Path(__file__).resolve().parent
MODELS_DIR = BACKEND_DIR / "models"
DATA_DIR = BACKEND_DIR / "data"
DB_PATH = BACKEND_DIR / "investopak.db"
```
This guarantees **zero cross-folder leakage** and ensures that cloning ONLY the repository root allows the entire application to boot immediately on any machine without external dependencies.
