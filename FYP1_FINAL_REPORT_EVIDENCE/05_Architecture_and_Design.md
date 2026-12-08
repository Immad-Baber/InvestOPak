# 05 — Architecture and Design Evolution

## 1. Layered Modular Monolith Architecture
InvestOPak follows a **layered modular monolith** (`InvestOPak/backend/main.py` FastAPI serving 35+ REST endpoints + static frontend `InvestOPak/frontend/`) backed by PostgreSQL (`market`, `app`, `quant`, `research` schemas in `InvestOPak/backend/db/schema.sql`) and offline/selective pipelines (`module 0`, `module 2`, `investopak_fusion_research/`).

## 2. Component Status Matrix

| Component | Implementation | Integrated | Tested | Status |
| :--- | :--- | :---: | :---: | :--- |
| **Web Dashboard** (`frontend/*.html`, `js/*.js`) | FastAPI static mount | Yes | Syntax + TestClient | **Implemented** |
| **FastAPI Layer** (`backend/main.py`, `auth.py`) | 35+ REST routes + Auth | Yes | `test_api.py`, `test_auth.py` | **Implemented & Tested** |
| **Technical Analysis** (`indicators.py`, `technical_engine.py`) | 15+ indicator families + 20 patterns | Yes | `test_indicators.py`, `test_technical_engine.py` | **Implemented & Tested** |
| **GA Optimization** (`ga.py`, `ga_batch.py`, `ga_worker.py`) | Per-stock parameter search | Yes | `test_ga.py` | **Implemented & Tested** |
| **HMM Regime Detection** (`regime.py`, `eval_regime.py`) | 3-state `GaussianHMM` (`asof` causal) | Yes | `test_regime.py` (Py 3.12) | **Implemented & Tested** |
| **Fundamental Analysis** (`fundamental_engine.py`, `fundamental_data.py`) | PIT `fundamentals_pit_v2.parquet` | Yes | `test_fundamental_engine.py` | **Implemented & Tested** |
| **News Sentiment / FinBERT** (`news.py`, `module 2/`) | `ProsusAI/finbert` offline + live cache | Yes | `test_fyp1_quantitative_engine.py` | **Implemented (Frozen)** |
| **Risk, Sector, Conflicts** (`risk_engine.py`, `sector_context.py`, `conflicts.py`) | Deterministic 6-category conflict & risk rules | Yes | `test_conflicts.py`, `test_fyp1_*` | **Implemented & Tested** |
| **Recommendation Synthesis** (`recommendation_synthesizer.py`) | Calibrated probs + risk + conflicts -> `BUY/HOLD/WAIT/SELL/AVOID/ABSTAIN` | Yes | `test_recommender.py` | **Implemented & Tested** |
| **Forecasting Models & Feature Store** (`model_registry.py`, `ml_engine.py`, `dataset_builder.py`) | `candidate_{5d,10d,20d}*.joblib` + `investopak_production_models.pkl` | Yes | `test_ml_engine.py`, `test_dataset_builder.py` | **Implemented & Tested** |
| **PostgreSQL** (`db/schema.sql`, `storage.py`) | `market`, `app`, `quant`, `research` schemas | Yes | `test_database.py`, `test_storage.py` | **Implemented & Tested** |
| **LLM / RAG / pgvector / Multi-Agent** (`agents/*`, `research.chunk_embeddings`) | Schema placeholders & frozen agent stubs only | No | No | **Planned for FYP-2** |

## 3. Key Architectural Decisions Since Prototype
- **Offline CSV Determinism (`use_postgres=False`):** Isolated offline ML training/evaluation from operational PostgreSQL minor-ticker sync lag.
- **Recommender Decoupling:** `recommendation_synthesizer.py` uses calibrated candidate probabilities (`5D`, `10D`, `20D`), **not** the diagnostic continuous regressor.
- **Causal Leakage Fixes:** Replaced 20-row gap with trading-date purging, removed random 15% early-stopping split, and removed `.bfill()` regime lookahead.
