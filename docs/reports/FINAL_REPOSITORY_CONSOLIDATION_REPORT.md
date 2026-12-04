> **[HISTORICAL — SUPERSEDED]** This consolidation report is retained for historical audit traceability and is superseded by [FINAL_FYP1_FREEZE_REPORT.md](FINAL_FYP1_FREEZE_REPORT.md) (which reflects the final canonical 508-equity production dataset alignment, Python 3.12.10 + `hmmlearn==0.3.3` verification, and final repository freeze).

# InvestOPak — Final Acceptance, Cleanup, Model Correction & Reproducibility Report

**Completion Date:** 2026-12-04  
**Pre-Cleanup Git Tag:** `fyp1-pre-cleanup-checkpoint`  
**Python Version Verified:** `3.14.7` (minimum supported `3.10+`)  
**Frozen Scope Status:** `git diff --stat fyp1-pre-cleanup-checkpoint -- "module 2 news sentiment analysis/" "InvestOPak/backend/agents/"` is **empty** (FinBERT/Module 2 and FYP2 agent prototypes untouched).

---

## 1. Status of All Six Original Fixes & Acceptance Corrections

| # | Issue | Status | Root Cause & Implemented Verification |
|---|---|---|---|
| 1 | Walk-forward leakage (20 rows vs 20 trading dates) | **Resolved & Verified** | `PurgedWalkForwardSplitter.split` in `InvestOPak/backend/dataset_builder.py` subtracted `horizon` rows instead of unique trading dates. Now computes `cutoff_date_pos = test_start_date_pos - self.horizon - 1` on unique `DatetimeIndex` sessions (`test_purged_walk_forward_splitter` & `test_purged_splitter_multi_stock_no_trading_date_overlap` PASS). |
| 2 | Early-stopping leakage & `test_evaluate_experiment` failure | **Resolved & Verified** | `create_classifier` / `create_regressor` in `InvestOPak/backend/ml_engine.py` removed `early_stopping=True, validation_fraction=0.15` (replaced with `l2_regularization=1.0`, `min_samples_leaf=30`, `max_iter=100`). Added per-fold non-NaN guard (`notna().sum() >= 2`), and fixed `test_evaluate_experiment`. |
| 3 | Regime `.bfill()` leakage | **Resolved & Verified** | Replaced `df_m[c].ffill().bfill()` in `InvestOPak/backend/model_registry.py` with causal `df_m[c].ffill().fillna(1.0 if c == "hmm_regime_sideways" else 0.0)`. `regime.detect(..., asof=...)` truncates before scaling/fitting/smoothing and passed prefix/perturbation invariance (`max_diff = 0.0`). |
| 4 | Incorrect metrics & overlapping trade compounding | **Resolved & Verified** | Removed bogus `"accuracy_3class": 42.55` on binary 20D in `CANDIDATE_MODEL_REGISTRY`; updated `approaches` & `research_benchmark` to exact promoted metrics; removed overlapping `np.cumprod()` equity curve from `ml_engine.compute_financial_performance`, reporting `non_compounded_trade_level: true`, `mean_trade_return_pct`, and `worst_single_trade_pct`. |
| 5 | Promote `purged_v3` checkpoints | **Resolved & Verified** | Trained & promoted clean `purged_v3` checkpoints (`63 / 66 / 75` exact features, purged `<=2023` train, purged `2024` OOS calibration) into canonical `InvestOPak/backend/models/candidate_{5d_tn,10d_tnh,20d_tfn}.joblib`. |
| 6 | Production `ml_engine` 4-stock limitation | **Resolved & Evaluated OOS** | Added `get_eligible_psx_universe(min_bars=252)` and trained `investopak_production_models.pkl` across **487 eligible PSX stocks** (`65` features; `50` exclusions recorded). Independent chronological OOS benchmark completed (`2025-01-01..2026-11-03`, `192,977` samples). |

---

## 2. Canonical Assets & Consolidated Scripts/Data Inventory

- **Training, Evaluation & Audit Scripts**:
  - `investopak_fusion_research/train_purged_v3_models.py` (5D/10D/20D training, purged OOS calibration & promotion)
  - `investopak_fusion_research/eval_candidate_baselines_and_cis.py` (uniform & training-prior baselines, date-block 95% CIs, 487-stock OOS evaluation)
  - `investopak_fusion_research/eval_20d_threshold_sensitivity.py` (20D deadband sensitivity)
  - `investopak_fusion_research/build_dataset_manifest.py` (generates `docs/reports/DATASET_MANIFEST.csv`)
  - `InvestOPak/evaluation/technical_model_benchmark.py` (genuine prefix-truncation & future-perturbation leakage audit)
  - `InvestOPak/reproduce_all.py` (master Windows/Linux reproduction runner), `InvestOPak/requirements-pinned.txt`, `.env.example`, `SETUP_GUIDE.md`
- **Reports & Manifests (`docs/reports/`)**:
  - `DATASET_MANIFEST.csv` (43 entries covering 537 stock CSVs, parquets, news & sector caches, with row/stock counts, date ranges, sizes, SHA-256)
  - `MODEL_MANIFEST_AND_METRICS.json`
  - `CANDIDATE_AND_PROD_BENCHMARKS.json`
  - `GENUINE_LEAKAGE_AUDIT_RESULTS.json`
  - `THRESHOLD_20D_SENSITIVITY.json`
- **Obsolete Duplicates Deleted**:
  - `investopak_fusion_research/models/purged_v2/`, `investopak_fusion_research/models/purged_v3/` (canonical checkpoints live exclusively in `InvestOPak/backend/models/`).

---

## 3. Canonical Model Inventory & Feature Counts

| File (`InvestOPak/backend/models/`) | Model ID | Horizon | Features | OOS Temp | SHA-256 |
|---|---|---:|---:|---:|---|
| `candidate_5d_tn.joblib` | `V3_H5_PURGED_TN` | 5D (3-Class) | 63 | 1.5160 | `8fba068be61ef01bc9230a12a281122b9540d7cde99b1287125f1178b8235a22` |
| `candidate_10d_tnh.joblib` | `V3_H10_PURGED_TNH_PROXY` | 10D (3-Class) | 66 | 2.1590 | `ebffd658c130e87f7bfe1cd29cf22125c710781b87a6f5453ff811f2473f1258` |
| `candidate_20d_tfn.joblib` | `V3_H20_PURGED_TFN` | 20D (Binary) | 75 | 1.3978 | `5ebc8aae49fd5357f2caaf1436609e7efdf9c1d601e1ffd994ee56999f4112d0` |
| `investopak_production_models.pkl` | `ML_ENGINE_UNIVERSE_C` | 20D (487 stocks) | 65 | N/A | `08b10b0ed3f4d226393ab8c9f67ad426f2d3b0c3fa0b8cc725efa6afc0cd45b3` |

---

## 4. Out-of-Sample Benchmarks, Baselines & Confidence Intervals

### A. Promoted Candidate Models (`2025-01-01` to `2026-10-01`, Calibrated OOS on Purged 2024)
From `docs/reports/CANDIDATE_AND_PROD_BENCHMARKS.json` (date-block bootstrap 95% CIs, 400 resamples):

| Model | Eval N | Acc [95% Date-Block CI] | Log Loss | Uniform LL | Train-Prior LL | Brier | Uniform Brier | Beats Baselines? |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **5D (3-Class)** | 41,447 | **42.81%** [41.68%, 43.99%] | **1.0654** | 1.0986 | 1.0856 | **0.6434** | 0.6667 | **Yes** |
| **10D (3-Class)** | 41,417 | **41.22%** [40.03%, 42.55%] | **1.0761** | 1.0986 | 1.0974 | **0.6515** | 0.6667 | **Yes** |
| **20D (Binary)** | 41,357 | **54.58%** [53.07%, 56.24%] | 0.7003 | **0.6931** | **0.6932** | 0.2527 | **0.2500** | **No** (LL & Brier slightly worse than uniform/prior) |

### B. Independent Chronological OOS Evaluation of 487-Stock Production Model
From `docs/reports/CANDIDATE_AND_PROD_BENCHMARKS.json`:
- **Eligible Universe:** **487** PSX stocks (`>= 252` sessions); **50** excluded (`2` market indices `KSE100`/`PSX` + `48` tickers/year-slices with `< 252` bars).
- **Train Period:** `2000-08-15` to `2024-06-28` (`514,329` observations, 6-month purge/gap before OOS eval).
- **OOS Eval Period:** `2025-01-01` to `2026-11-03` (`192,977` observations, `65` features).
- **Classifier Metrics:** Accuracy **39.19%**, Balanced Accuracy **38.39%**, Macro F1 **0.3665**, Log Loss **1.0870** (slightly below uniform 3-class log loss `1.0986`).
- **Regressor Metrics:** MAE **16.18%**, RMSE **96.63%**, R² **0.1033**, Sign Accuracy **49.30%**.

### C. 20D Binary Threshold Sensitivity (`THRESHOLD_20D_SENSITIVITY.json`)
Production `R20 > 0%` target was kept intact (not tuned on OOS). Sensitivity findings: `±2.0%` deadband achieves higher 2024 val bal acc (`0.6119`) and 2025–2026 eval bal acc (`0.5767`) than `±3.0%` (`0.5553`) while retaining `80.95%` of sessions; `> 0.0%` achieves `0.5452` on `100%` retention.

---

## 5. Genuine Prefix-Truncation & Future-Perturbation Leakage Audit

Executed via `python InvestOPak/evaluation/technical_model_benchmark.py` (`exit code 0`, `docs/reports/GENUINE_LEAKAGE_AUDIT_RESULTS.json`):
- **Schema Audit (4 Pipelines: 63, 66, 75, 65 features)**: Zero `fwd_*`/`target_*`/`future_*`/`next_*`/`lead_*` feature columns in `candidate_5d_tn.joblib` (63), `candidate_10d_tnh.joblib` (66), `candidate_20d_tfn.joblib` (75), and `investopak_production_models.pkl` (65).
- **Full vs. Truncated vs. 2x Future-Perturbed Checks (`OGDC`, `HBL`, `SYS` at `2022-06-30` & `2024-06-28`)**:
  - All **65** `dataset_builder` features (49 technical + 16 PIT fundamentals via `merge_asof`) + **15** `indicators.compute_all` series + causal `regime.detect(..., asof=cutoff)`: `max_diff = 0.0` across every check.
  - `fund_pub_pit_ok = true`, `risk_analysis_date <= cutoff`, `sector_analysis_date <= cutoff` on all 6 `(symbol, cutoff)` pairs.
- **KSE-100 Causal Regime Proxy (`hmm_regime_bull/bear/sideways`)**: `max_diff = 0.0` across full vs. truncated vs. 2x perturbed KSE-100 series at both cutoffs.
- **Track A/B/C Panel Alignment**: Track A (`230,414` rows), Track B (`230,414` rows), Track C (`229,876` rows) — `0` duplicate `(symbol, trading_date)` rows and `0` future source-date violations.
- **Synthetic Positive Control**: Injected `Close.shift(-5)` at `2024-06-28` -> `synthetic_positive_control_detected: true`.

---

## 6. Clean-Environment Reproduction, API Smoke Tests & Full Verification

- **Clean-Room Reproduction (`%TEMP%\investopak_clean_repro` -> `python InvestOPak/reproduce_all.py`)**:
  - Ran cleanly in isolated directory outside workspace (`exit code 0`): retrained 5D/10D/20D models with identical OOS metrics (`5D Acc=0.4281, T_oos=1.5160, ECE=0.0061`; `10D Acc=0.4122, T_oos=2.1590, ECE=0.0126`; `20D Acc=0.5458, T_oos=1.3978, ECE=0.0603`), retrained 487-stock `investopak_production_models.pkl`, ran 20D threshold sensitivity, and passed pytest (`126 passed, 9 skipped`). Clean temp folder was removed after verification.
- **Live FastAPI Smoke Tests (`TestClient(app)`)**: All 7 endpoints returned **HTTP 200**:
  - `POST /api/predict` (`{"ticker": "OGDC"}`)
  - `GET /api/ml/predict/OGDC`
  - `GET /api/v2/forecasting-lab/analysis?ticker=OGDC`
  - `GET /api/stocks/OGDC/{risk,sector-context,conflicts,recommendation}`
- **Final Workspace Test Suites**:
  - `cd InvestOPak && python -m pytest tests -v --tb=short`: **126 passed, 9 skipped, 0 failed** (`90.45s`).
    - All live PostgreSQL tests (`test_database.py` all 6 tests including `test_postgres_live_schemas_and_table_counts`, `test_task8_cross_run_trial_selection_is_physically_rejected`, `test_price_bar_envelope_constraint_rejection`, `test_postgres_fetch_historical_bars_kse100`; and `test_storage.py` all 3 tests) **PASSED**.
    - **All 9 Skips Explained**:
      - `1` skip in `tests/test_data_loader.py::test_store_survives_disk_cache`: `data_loader.load_stock("X")` checks `if config.USE_DISK_CACHE: raise KeyError(ticker)` (`L635`) before `_scan()`/`_save_to_disk_store` can index synthetic CSV files inside pytest `tmp_path`.
      - `8` skips in `tests/test_regime.py` (3 tests: `test_asof_ignores_appended_future`, `test_repeat_deterministic`, `test_planted_three_regimes_above_chance`) and `tests/test_walkforward.py` (5 tests): require optional `hmmlearn` C++ extension (`could not import 'hmmlearn'` on Python 3.14).
  - `python test_cross_machine_portability.py`: **14/14 PORTABILITY TESTS PASSED** (`0` hardcoded user paths).
