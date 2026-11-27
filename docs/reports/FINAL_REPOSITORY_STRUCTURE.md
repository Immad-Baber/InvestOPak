# InvestOPak — Target Clean Repository Structure

**Document Version:** 1.0.0  
**Date:** November 27, 2026  
**Status:** Blueprint for Consolidated Repository Layout  

---

## Proposed Clean Repository Tree

Once the consolidation and cleanup plan is executed, the repository will be structured as follows:

```
PSX-prototype-/
├── .github/                              # CI/CD workflows and actions
├── .gitignore                            # Comprehensive ignore rules (excluding redundant caches)
├── CONTRIBUTING.md                       # Developer contribution guidelines
├── README.md                             # Authoritative repository overview & quickstart
├── SETUP_GUIDE.md                        # Cross-machine portable setup instructions
├── setup_environment.py                  # Portability verification and database seeder
├── test_cross_machine_portability.py     # 16-point automated verification suite
├── DELETION_MANIFEST.csv                 # Complete audit classification of all workspace files
├── REPOSITORY_CLEANUP_AUDIT.md           # Workspace disk audit and inventory
├── FINAL_MODEL_SELECTION.md              # Empirical and theoretical model selection justification
├── PRODUCTION_DEPENDENCY_MAP.md          # Runtime dependency architecture
├── RESEARCH_EXPERIMENT_SUMMARY.md        # Academic record of all 45 experiments for FYP defense
├── FINAL_REPOSITORY_STRUCTURE.md         # Target repository layout specification
│
├── docs/                                 # Institutional documentation & FYP defense reports
│   ├── API_DOCUMENTATION.md
│   ├── ARCHITECTURE.md
│   ├── FORECASTING_METHODOLOGY.md
│   └── USER_GUIDE.md
│
├── tests/                                # Unit and integration test suites
│   ├── test_api_endpoints.py
│   ├── test_calibration.py
│   ├── test_feature_pipeline.py
│   └── test_model_inference.py
│
└── InvestOPak/                           # THE AUTHORITATIVE APPLICATION ROOT
    ├── backend/                          # FastAPI REST API Backend
    │   ├── main.py                       # FastAPI application entrypoint & router registry
    │   ├── config.py                     # Central configuration & dynamic path resolution
    │   ├── database.py                   # SQLAlchemy connection & session manager
    │   ├── model_registry.py             # Point-in-time forecasting engine & candidate loader
    │   ├── system_health.py              # Diagnostics, model status & pre-flight health endpoint
    │   ├── preprocessor.py               # StrictTrainPreprocessor (aliased for candidate models)
    │   ├── calibration.py                # Temperature scaling & isotonic calibrator
    │   ├── data_loader.py                # Per-stock CSV parser & historical stitcher
    │   ├── live_market.py                # Live market polling & cache manager
    │   ├── technical_engine.py           # Technical indicators (RSI, MACD, Bollinger, ATR)
    │   ├── fundamental_data.py           # Point-in-time fundamental statement loader
    │   ├── fundamental_engine.py         # Financial ratio calculator & health scorer
    │   ├── news.py                       # Live RSS aggregator & FinBERT sentiment tagger
    │   ├── regime.py                     # Baum-Welch Gaussian HMM market regime detector
    │   ├── pdf_export.py                 # Institutional ReportLab PDF report generator
    │   ├── ga.py                         # Genetic Algorithm technical strategy optimizer
    │   ├── explainability_engine.py      # Feature attribution & SHAP explainer
    │   │
    │   ├── agents/                       # Multi-Agent Institutional Decision System
    │   │   ├── orchestrator.py           # ReAct coordinator & screening orchestrator
    │   │   ├── rag_agent.py              # Evidence retrieval across 40k news articles
    │   │   └── critic_agent.py           # Dialectic bear-case disconfirmation agent
    │   │
    │   ├── production_decision/          # Consolidated Decision-Support Subsystem
    │   │   ├── api.py                    # /api/rankings & /api/predict routes
    │   │   ├── service.py                # Daily cross-sectional ranking service
    │   │   └── feature_pipeline.py       # Online feature transformation pipeline
    │   │
    │   ├── models/                       # FROZEN SERIALIZED MODEL CHECKPOINTS
    │   │   ├── candidate_5d_tn.joblib    # 5-Day T+N model (63 features, 3-class)
    │   │   ├── candidate_10d_tnh.joblib  # 10-Day T+N+H model (66 features, 3-class)
    │   │   ├── candidate_20d_tfn.joblib  # 20-Day T+F+N model (75 features, binary)
    │   │   ├── candidate_models_manifest.json # Cryptographic hashes & metadata
    │   │   └── investopak_production_models.pkl # Technical baseline reference (65 features)
    │   │
    │   └── data/                         # RUNTIME DATASETS & POINT-IN-TIME PANELS
    │       ├── stocks/                   # 500+ PSX ticker historical OHLCV CSV files
    │       ├── track_a_technical_panel.parquet     # 94.8 MB Technical feature panel
    │       ├── track_b_fundamental_panel.parquet   # 9.8 MB Fundamental statement panel
    │       ├── track_c_news_panel.parquet          # 9.5 MB FinBERT news sentiment panel
    │       ├── market_index_kse100_v2.parquet      # 0.28 MB KSE-100 benchmark index
    │       ├── master_news_corpus.parquet          # 6.56 MB 40k news articles for RAG
    │       ├── fundamentals_statements_cleaned.parquet # 0.38 MB Cleaned financials
    │       ├── financial_news_historical_2002_2026.csv # Historical news archive
    │       ├── live_news_cache.json                # Live news feed cache
    │       ├── stock_sectors.json                  # Ticker-to-sector mapping
    │       ├── STATISTICAL_TESTS_AND_CIS.json      # Verified holdout research metrics
    │       └── investopak.db                       # SQLite database for state & history
    │
    └── frontend/                         # React / Vite Interactive UI
        ├── src/
        │   ├── App.jsx
        │   ├── main.jsx
        │   ├── pages/
        │   │   ├── Dashboard.jsx
        │   │   ├── Screener.jsx
        │   │   ├── StockDetails.jsx
        │   │   └── ForecastingLab.jsx
        │   └── components/
        │       ├── Forecasting/
        │       ├── Fundamental/
        │       ├── Technical/
        │       └── News/
        ├── package.json
        └── vite.config.js
```

---

## Key Benefits of This Consolidated Architecture

1. **Complete Portability:** Zero reliance on parent folders (`../psx all data`, `../independent_forecasting_v2`, `../investopak_fusion_research`). Anyone cloning `PSX-prototype-` can run `python setup_environment.py` and immediately start the app.
2. **Deterministic Provenance:** All 3 candidate models and the baseline reference model are located in `InvestOPak/backend/models/` with cryptographic SHA-256 validation.
3. **Streamlined Footprint:** The Git repository drops from **2.64 GB down to ~850 MB** (a ~68% reduction in repository weight) while preserving 100% of functional features and training/validation evidence.
4. **Clean Distinction Between Production & Research:** Production code lives exclusively inside `InvestOPak/`, while research documentation and experiment summaries live in `docs/` and root markdown files for academic defense.
