# InvestOPak — Existing Model & Codebase Inventory

**Audit Date:** 2026-11-22 22:04:16  
**Target Repository:** `c:\Users\FastComputer\Downloads\psx prototype`  
**Production Checkpoint Preservation:** CONFIRMED & VERIFIED  

---

## 1. Production Model Checkpoint (`investopak_production_models.pkl`)

- **File Path:** `psx all data/9_models_and_evaluation/investopak_production_models.pkl` & `PSX-prototype-/InvestOPak/backend/models/investopak_production_models.pkl`
- **File Size:** 1,842,538 bytes
- **SHA-256 Checksum:** `703a64b1b31f923a045e60f604be0e26c4080321b9f1ac3f609e5426609ddb7c`
- **Training Timestamp:** `2026-11-09T20:12:52.696965`
- **Production Symbols (4 Tickers):** `OGDC, SYS, MCB, ENGRO`
- **Total Training Samples:** `3,639`
- **Feature Set:** `65` features (technical indicators, candlestick patterns, fundamental ratios)
- **Classifier Architecture:** `HistGradientBoostingClassifier`
  - `class_weight='balanced'`, `early_stopping=True`, `max_iter=120`, `l2_regularization=0.1`, `learning_rate=0.05`
- **Regressor Architecture:** `HistGradientBoostingRegressor`
  - `early_stopping=True`, `max_iter=120`, `loss='squared_error'`, `l2_regularization=0.1`
- **Target Map:** `Bearish: 0, Sideways: 1, Bullish: 2` (20-day horizon, +-3.0% threshold)
- **Integrity Status:** **IMMUTABLE** — preserved with strictly zero overwrites.

---

## 2. Research Modules & Pipelines Inventory

| Module / Directory | Key Artefacts & Checkpoints | Features & Scope | Target Formulations | Key Results / Findings |
| :--- | :--- | :--- | :--- | :--- |
| **`InvestOPak/`** | `backend/models/investopak_production_models.pkl`, Flask API, Vite frontend | 65 features (4 tickers) | 20-day 3-class (+-3%) | Baseline production reference: 40.0% nominal accuracy. |
| **`independent_forecasting_v2/`** | `track_a_technical_panel.parquet`, `track_b_fundamental_panel.parquet`, `track_c_news_panel.parquet`, `market_index_kse100_v2.parquet` | 102 tickers, 2000–2026. 52 tech, 40 fund, 30 news features | 1d, 5d, 10d, 20d, 60d forward horizons | Cleaned modular panels establishing verified PIT fundamentals & FinBERT news. |
| **`independent_forecasting_v3/`** | `oof_predictions_track_a_cleaned_2007_2026.parquet`, `hmm_engine.py`, `v3_study_summary.json` | 3-state Gaussian HMM (forward-only alpha pass), CRSP split adjustments | 20-day 3-class (Raw, Excess, Vol-Scaled, Rank Tercile) | Identified CRSP split adjustments & Oct 2026 replay excision; HMM added regime awareness. |
| **`multi_track_ensemble_v1/`** | `ensemble_study_results.json`, `ensemble_walk_forward_oof_2024_2026.parquet` | Multi-track ensemble weighting (T + F + N) | 20-day directional & 3-class | Verified that naive uncalibrated ensembling degrades calibration; late fusion needs temperature scaling. |
| **`InvestOPak_Fusion_v1/`** | `unified_features_2021_2026.parquet`, `in_fold_ga.py`, `backtest_ranking.py` | 5-stream unified panel, in-fold Genetic Algorithm | 20-day 3-class & ranking terciles | Demonstrated genuine in-fold GA optimization of technical parameters (Spearman IC). |
| **`investopak_v2_replication/`** | `01_historical_data_audit.py` to `05_generate_release_readiness_report.py`, OOF parquets | 4 model families (XGB, HistGB, RF, ET), walk-forward 2021–2026 | 5d vol-aware, 10d binary breakout, 10d 3-class, 20d 3-class | Resolved Baseline 55.79% gap: 35.8% neutrals dropped in conditional breakout; unconditional live accuracy collapses to 36.14%. |

---

## 3. Preservation & Safety Commitments

1. No existing model checkpoint in `psx all data/` or `InvestOPak/backend/` has been or will be modified.
2. All new experiments run in isolated sandboxed scripts and output into `investopak_fusion_research/`.
3. Strict out-of-fold chronological separation ensures zero leakage into evaluation folds.