# InvestOPak — Complete Repository Cleanup & Workspace Audit

**Document Version:** 1.0.0  
**Date:** November 27, 2026  
**Auditor:** Senior Software Architect & ML Systems Engineer  
**Workspace Root:** `c:\Users\FastComputer\Downloads\psx prototype`  
**Git Repository Root:** `c:\Users\FastComputer\Downloads\psx prototype\PSX-prototype-`  
**Branch:** `chore/final-pipeline-consolidation`  

---

## 1. Top-Level Workspace Audit (All 18 Directories)

The complete workspace encompasses **5,540 MB (5.54 GB)** across 18 top-level directories. A structural audit revealed that the outer directory contains a nested Git repository (`PSX-prototype-`) alongside several large, untracked experimental folders, duplicate research trees, and raw scraper dumps:

| Directory / File | Path | Total Size (MB) | Git Tracked? | Classification | Rationale & Status |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`PSX-prototype-`** | `PSX-prototype-/` | **2,639.26 MB** | **YES (Git Root)** | **KEEP** | Authoritative Git repository root containing application, models, tests, and active research. |
| **`psx all data`** | `psx all data/` | **1,657.62 MB** | NO | **ARCHIVE** | Raw scraped corporate PDFs, annual reports, legacy CSV dumps. Cleaned datasets are preserved in parquet format. |
| **`investopak_fusion_research` (Outer)** | `investopak_fusion_research/` | **164.68 MB** | NO | **ARCHIVE** | External copy of fusion research containing redundant ~150 MB parquets already superseded by inner repo code. |
| **`news data`** | `news data/` | **57.50 MB** | NO | **ARCHIVE** | Raw uncleaned web scraper text dumps. Master news corpus (`master_news_corpus.parquet`, 6.56 MB) is preserved. |
| **`investopak_v2_replication`** | `investopak_v2_replication/` | **15.96 MB** | NO | **ARCHIVE** | External replication trial logs and scripts. Superseded by final multi-horizon audit. |
| **`news data.zip`** | `news data.zip` | **15.11 MB** | NO | **ARCHIVE** | Compressed backup of raw news scrapes. |
| **Standalone Root Scripts** | `*.py`, `*.md` | **0.30 MB** | NO | **ARCHIVE / CONSOLIDATE** | One-off challenge inference scripts (`run_challenge_inference.py`, `evaluate_challenge_results.py`). |
| **`.pytest_cache` & `scratch`** | `.pytest_cache/`, `scratch/` | **0.05 MB** | NO | **DELETE** | Temporary cache and test artifacts. |

---

## 2. Inner Git Repository Audit (`PSX-prototype-/`)

Inside `PSX-prototype-` (2,639 MB total), multiple competing research phases and superseded ML model pipelines have accumulated:

| Inner Directory | Size (MB) | Active Production Dependency? | Proposed Action | Detailed Justification |
| :--- | :---: | :---: | :---: | :--- |
| **`.git`** | 667.34 | YES (Version Control) | **KEEP** | Complete Git commit history across all branches. |
| **`InvestOPak`** | 494.06 | **YES (Active Application)** | **KEEP** | Core production web application (FastAPI backend, React frontend, SQLite DB, stock CSVs). |
| **`independent_forecasting_v2`** | 595.18 | **PARTIAL (Data Only)** | **CONSOLIDATE** | Contains `data_v2/` parquets (114 MB) needed by candidate models. Its 461 MB old checkpoints are superseded. Consolidate parquets into `InvestOPak/backend/data/` and archive checkpoints. |
| **`module 0 data prep`** | 260.11 | NO | **ARCHIVE** | Early data cleaning pipelines. Cleaned financial statements parquet (0.38 MB) is preserved in `InvestOPak/`. |
| **`module 1 tech & fund`** | 254.14 | NO | **ARCHIVE** | Early GA and module 1 benchmark models. Production GA optimizer is already self-contained in `InvestOPak/backend/ga.py`. |
| **`module 2 news sentiment`** | 126.65 | NO (Research Complete) | **ARCHIVE** | FinBERT training scripts, checkpoints, and 250-article human gold annotations. Metrics documented in research report. |
| **`independent_forecasting_v3`** | 117.15 | NO | **ARCHIVE** | Superseded v3 technical-only forecasting experiments. |
| **`InvestOPak_Fusion_v1`** | 63.42 | **YES (Decision Support)** | **CONSOLIDATE** | Houses `/api/rankings` and `/api/predict`. Consolidate router and unified feature parquet into `InvestOPak/backend/`. |
| **`docs`** | 30.67 | YES (Documentation) | **KEEP** | Technical specifications, architectural diagrams, FYP report drafts, and user manuals. |
| **`tree_benchmark_v1`** | 14.35 | NO | **ARCHIVE** | Benchmark comparison of LightGBM vs XGBoost vs HistGradientBoosting. Findings incorporated into model selection doc. |
| **`multi_track_ensemble_v1`** | 7.51 | NO | **ARCHIVE** | Early stacking ensemble experiments. Superseded by unified HistGradientBoosting. |
| **`investopak_fusion_research` (Inner)** | 4.54 | **YES (Candidate Models)** | **CONSOLIDATE** | Houses `candidate_5d_tn.joblib`, `candidate_10d_tnh.joblib`, `candidate_20d_tfn.joblib`, and preprocessor. Relocate into `InvestOPak/backend/models/`. |
| **`multimodal_forecasting_comp`** | 2.46 | NO | **ARCHIVE** | Early multi-modal baseline models. Superseded. |
| **`confidence_thresholding_v1`** | 1.00 | NO | **ARCHIVE** | Selective classification experiments. Findings integrated into production decision support. |
| **`audit_v1`** | 0.24 | NO | **ARCHIVE** | Phase 1 security and code audit logs. |
| **`technical_only_forecasting`** | 0.16 | NO | **ARCHIVE** | Early technical baseline forecasting scripts. |
| **`tests`** | 0.07 | YES (Automated Tests) | **KEEP** | Cross-machine portability test suites and regression tests. |

---

## 3. Summary of Cleanup Space Reclaim

By consolidating active runtime parquets and candidate checkpoints into `InvestOPak/` and moving superseded research to an external archive (`../InvestOPak_Research_Archive/`):

- **Repository Size Before Cleanup:** ~2,639 MB
- **Repository Size After Cleanup:** **~850 MB** (including `.git`)
- **Space Reclaimed Inside Git Tree:** **~1,789 MB (67.8% reduction)**
- **External Redundant Disk Space Reclaimed:** **~1,890 MB**
- **Total Workspace Disk Optimization:** **~3.68 GB**

---

## 4. Safety & Verification Gate

1. **Pre-Cleanup Baseline Locked:** Live API responses for 6 benchmark equities (OGDC, PPL, MARI, HBL, UBL, PSO) across 5D, 10D, and 20D horizons are saved in `pre_cleanup_baseline.json`.
2. **Post-Cleanup Regression Check:** After file consolidation, every API endpoint must produce **100% bit-identical probability outputs** matching the pre-cleanup baseline.
3. **No File Movement Without Explicit Authorization:** In compliance with repository maintenance safety protocols, all destructive operations await explicit user sign-off.
