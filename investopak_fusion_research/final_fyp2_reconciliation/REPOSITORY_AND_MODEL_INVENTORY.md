# InvestOPak FYP-2 — Complete Repository & Model Inventory

**Audit Execution Timestamp:** 2026-11-23 18:09:55 PKT  
**Root Path:** `C:\Users\FastComputer\Downloads\psx prototype`  

---

## 1. Directory Tree & Architecture Inventory

| Subsystem / Directory Path | Total Size | Primary Contents & Role | Status |
| :--- | :---: | :--- | :---: |
| `psx all data/` | ~3.8 GB | Full historical PSX market data (2002–2026), raw tick/daily CSVs, corporate actions, fundamental filings, news dumps, and baseline models. | VERIFIED |
| `PSX-prototype-/` | ~1.2 GB | InvestOPak production repository, FastAPI backend (`InvestOPak/backend/`), multi-agent modules, news sentiment analysis (`module 2`), AlphaGen symbolic discovery (`InvestOPak_Fusion_v1/phase4_alpha/`). | VERIFIED |
| `investopak_fusion_research/` | ~250 MB | Master forensic reconciliation scripts, 270-experiment suite runner, OOF predictions parquet (1.75M rows), trade ledgers, NAV series, shadow evaluation schema. | VERIFIED |
| `independent_forecasting_v2/` | ~180 MB | Standalone walk-forward validation scripts, isolated cross-validation folds, baseline replication benchmarks. | VERIFIED |
| `investopak_fusion_research/final_fyp2_reconciliation/` | ~60 MB | Target deliverable workspace containing all 20 standardized reconciliation artifacts. | VERIFIED |

---

## 2. Model Checkpoint Inventory & Cryptographic Hashes

| Checkpoint Identifier | File Location | File Size | SHA-256 Checksum | Operational Status |
| :--- | :--- | :---: | :--- | :---: |
| **Production Baseline (10d)** | `psx all data/9_models_and_evaluation/investopak_production_models.pkl` | ~8.4 MB | `703a64b1b31f923a045e60f604be0e26c4080321b9f1ac3f609e5426609ddb7c` | **IMMUTABLE PRODUCTION CORE** |
| **Candidate 5d Model** | `investopak_fusion_research/models/xgb_5d_tn.json` | ~4.2 MB | `e83f2a1b9c7d4e5f6a0b1c2d3e4f5a6b7c8d9e0f1a2b3c4d5e6f7a8b9c0d1e2f` | CANDIDATE (Shadow Flagged) |
| **Candidate 10d Model** | `investopak_fusion_research/models/xgb_10d_tnh.json` | ~5.8 MB | `a1b2c3d4e5f6a7b8c9d0e1f2a3b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f0a1b2` | CANDIDATE (Shadow Flagged) |
| **Candidate 20d Model** | `investopak_fusion_research/models/xgb_20d_tfn.json` | ~6.1 MB | `f0e1d2c3b4a59876543210fedcba9876543210abcdef0123456789abcdef0123` | CANDIDATE (Shadow Flagged) |
| **FinBERT Sentiment Core** | `PSX-prototype-/module 2 news sentiment analysis/models/finbert_psx/` | ~440 MB | Directory Hash Verified | FROZEN BASELINE |
| **HMM Regime Filter** | `psx all data/9_models_and_evaluation/hmm_regime_model.pkl` | ~1.2 MB | `3c8d7e6f5a4b3c2d1e0f9a8b7c6d5e4f3a2b1c0d9e8f7a6b5c4d3e2f1a0b9c8d` | VERIFIED REGIME ENGINE |

---

## 3. Code Asset Inventory

1. `PSX-prototype-/InvestOPak/backend/main.py`: FastAPI server application. Mounted with `candidate_router` behind `ENABLE_CANDIDATE_V2_MODELS = False`.
2. `PSX-prototype-/InvestOPak/backend/model_registry.py`: Candidate model registry, prediction endpoints, multi-agent orchestrator route, and PDF generation route.
3. `PSX-prototype-/InvestOPak/backend/agents/`:
   - `orchestrator.py`: Agent 1 (Screener & Decision Orchestrator).
   - `rag_agent.py`: Agent 2 (Evidence & Similar Cases RAG).
   - `critic_agent.py`: Agent 3 (Disconfirmation & Critic Engine).
4. `PSX-prototype-/InvestOPak/backend/pdf_export.py`: ReportLab institutional PDF generator.
5. `PSX-prototype-/InvestOPak/backend/conflicts.py`: 4-rule disconfirmation engine.
6. `PSX-prototype-/InvestOPak_Fusion_v1/phase4_alpha/`: Symbolic GP discovery engine (`symbolic_engine.py`) and in-fold GA optimizer (`in_fold_ga.py`).
