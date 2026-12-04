# InvestOPak — Final FYP1 Pre-Freeze Verification Report

**Verification Date:** 2026-12-04  
**Verification Branch:** `chore/fyp1-freeze-verification` (local branch — `main` untouched & unpushed)  
**Pre-Cleanup Baseline Tag:** `fyp1-pre-cleanup-checkpoint`  
**Environments Verified:** Python `3.12.10` (`hmmlearn==0.3.3` active) & Python `3.14.7` (system runtime)  
**Frozen Scope (`module 2 news sentiment analysis/` & `InvestOPak/backend/agents/*`):** `git diff --stat fyp1-pre-cleanup-checkpoint` is empty (**0 modifications**).

---

## 1. Status of the Six Original Technical Fixes

| # | Original Issue | Resolution & Verification |
|---|---|---|
| 1 | Walk-forward leakage (20 rows vs. 20 trading dates) | `PurgedWalkForwardSplitter.split` in `InvestOPak/backend/dataset_builder.py` purges by unique `DatetimeIndex` trading dates (`cutoff_date_pos = test_start_date_pos - horizon - 1`), and checks per-symbol `label_end_date` boundary purging (`test_purged_splitter_suspended_stock_label_end_date_purge` & `test_purged_splitter_multi_stock_no_trading_date_overlap` PASS). |
| 2 | Random 15% early-stopping split & `test_evaluate_experiment` failure | `create_classifier` / `create_regressor` in `InvestOPak/backend/ml_engine.py` removed `early_stopping=True, validation_fraction=0.15` (now `early_stopping=False, l2_regularization=1.0, min_samples_leaf=30, max_iter=100`). Added per-fold column non-NaN guard (`notna().sum() >= 2`). `test_evaluate_experiment` PASSES. |
| 3 | Regime `.bfill()` lookahead leakage | Removed `.bfill()` in `InvestOPak/backend/model_registry.py`; causal `df_m[c].ffill().fillna(1.0 if c == "hmm_regime_sideways" else 0.0)`. `regime.detect(..., asof=cutoff)` truncates before scaling/fitting/smoothing. |
| 4 | Misleading accuracy, baseline & compounded overlapping-trade metrics | Removed invalid `"accuracy_3class": 42.55` on binary 20D in `CANDIDATE_MODEL_REGISTRY`; updated `model_registry.py` and `forecasting-lab.html` to canonical `purged_v3` metrics (`43.65%`, `40.46%`, `54.81%`, CIs & OOS LL/ECE); removed improper `np.cumprod()` compounding on overlapping 20D trades in `compute_financial_performance` (now reports `non_compounded_trade_level: true`, `mean_trade_return_pct`, `worst_single_trade_pct`). |
| 5 | Promote verified `purged_v3` models | Trained & promoted clean `purged_v3` checkpoints (`63`, `66`, `75` features) via `investopak_fusion_research/train_purged_v3_models.py` (train `<=2023-12-31` purged, OOS temp-calib `2024` purged, strict per-ticker `end_{h}d < 2024-01-01 / 2025-01-01`). |
| 6 | Production `ml_engine` 4-stock limitation | Replaced `DEFAULT_UNIVERSE` with `get_eligible_psx_universe(min_bars=252)` (fixed to filter out non-stock archive CSVs via `data_loader.list_tickers()`). Trained on **481 legitimate PSX equities** (`743,337` PG-backed observations) locally and verified across **508 CSV-stitched equities** (`1,159,401` observations) in fresh Git clone without `.env`. |

---

## 2. Genuine Gaussian HMM Verification (`Python 3.12.10` + `hmmlearn==0.3.3`)

- **Environment:** Dedicated Python `3.12.10` environment with `hmmlearn==0.3.3` installed via prebuilt wheel (`hmmlearn.hmm.GaussianHMM`).
- **All 8 Previously Skipped Regime & Walk-Forward Tests Executed & Passed (`15/15` in `test_regime.py` + `test_walkforward.py`):**
  - `tests/test_regime.py::test_asof_ignores_appended_future` — **PASSED**
  - `tests/test_regime.py::test_repeat_deterministic` — **PASSED**
  - `tests/test_regime.py::test_planted_three_regimes_above_chance` — **PASSED**
  - `tests/test_walkforward.py::test_forward_filter_matches_hmmlearn_on_last_day` — **PASSED**
  - `tests/test_walkforward.py::test_appending_future_data_changes_nothing` — **PASSED**
  - `tests/test_walkforward.py::test_model_is_trained_only_on_earlier_years` — **PASSED**
  - `tests/test_walkforward.py::test_calibration_uses_only_resolved_earlier_predictions` — **PASSED**
  - `tests/test_walkforward.py::test_score_has_baselines_confusion_and_kappa` — **PASSED**
- **Genuine HMM vs. 10D KSE-100 Momentum-Proxy Distinction:**
  - `GENUINE_LEAKAGE_AUDIT_RESULTS.json` confirms `"hmmlearn_gaussian_hmm_active": true` — `regime.detect(..., asof=cutoff)` fits actual 3-state `GaussianHMM` on causal trailing inputs (`hmm_regime_asof_max_diff = 0.0` between full+`asof`, truncated, and `2x`-future-perturbed data across `OGDC`, `HBL`, `SYS`).
  - Separately, `candidate_10d_tnh.joblib` (`66` features) preserves its schema columns named `hmm_regime_{bear,sideways,bull}`, which represent causal KSE-100 20D trailing-momentum proxy indicators (`mom20 > +2%`, `< -2%`, else `0`), explicitly labeled `T+N+KSE100-Proxy` in backend/frontend without altering the 10D feature schema.

---

## 3. Feature-Level Leakage Audit Coverage (`GENUINE_LEAKAGE_AUDIT_RESULTS.json`)

Executed via `InvestOPak/evaluation/technical_model_benchmark.py` under Python `3.12.10` (`exit code 0`):
- **Schema Audit (all 4 active pipelines: 63, 66, 75, 65 features):** Zero `fwd_*`/`target_*`/`future_*`/`next_*`/`lead_*` feature columns.
- **`dataset_builder` (65 features), `indicators.compute_all` (15 series), Causal `GaussianHMM` (`regime.detect`), `risk_engine`, `sector_context`:** Tested on `OGDC`, `HBL`, `SYS` at `2022-06-30` and `2024-06-28` across full history vs. truncated history vs. `2x`-future-perturbed OHLCV (`max_diff = 0.0`, `fund_pub_pit_ok = true`, `risk/sector analysis_date <= cutoff`).
- **Stage 4 Recomputed Fusion Pipelines (63 / 66 / 75 active features):** Invoked `independent_forecasting_v2/src/stage4_features.py` directly on full vs. truncated vs. `2x`-future-perturbed inputs at `2024-06-28`:
  - Track A recomputed (`51` derived technical/KSE/breadth features x `3` tickers = `153` checks): `max_diff = 0.0`, `passed = true`.
  - Track B recomputed (`12` PIT fundamental features x `3` tickers = `36` checks): `max_diff = 0.0`, `passed = true`.
  - Track C recomputed (`11` FinBERT news sentiment/coverage features x `3` tickers = `33` checks): `max_diff = 0.0`, `passed = true`.
  - KSE-100 causal 20D momentum-proxy (`3` features): `max_diff = 0.0` at `2022-06-30` and `2024-06-28`.
- **Frozen / Upstream Unmodified Inputs Documented Honestly:**
  - `daily_ret_pct_v2`: Precomputed causal bar-to-bar close return from upstream Stage 2/3 OHLCV remediation (verified via Track A panel alignment & schema checks; upstream raw pre-remediation dump files sit outside `InvestOPak/backend/data/`).
  - `module 2 news sentiment analysis/artifacts/processed_data/processed_articles.parquet`: Frozen Module 2 FinBERT output (`40,583` rows); verified consumed strictly with conservative `+1d` publication-date lag inside `build_track_c_news_dataset` (`days_since_article >= 1.0`, zero future source dates).
- **Per-Ticker Forward Label Boundary Audit (`5D / 10D / 20D`):** Previously, purging only by global panel dates left **2** thinly-traded/suspended ticker rows (`IBFL`, `SSOM`) crossing `2024-01-01` from late-2023. Added explicit `end_{h}d < 2024-01-01` and `< 2025-01-01` filtering in `train_purged_v3_models.py` -> verified `tr_cross_into_cal = 0`, `cal_cross_into_ev = 0` across `5D`, `10D`, and `20D`.
- **Synthetic Positive Control:** `Close.shift(-5)` at `2024-06-28` -> `synthetic_positive_control_detected: true`.

---

## 4. Production Regression Investigation (`96.63% RMSE -> 29.45% RMSE`)

- **Root Causes Identified Before Correction:**
  1. `ml_engine.get_eligible_psx_universe()` scanned `stocks/*.csv` filenames directly instead of `data_loader.list_tickers()`, pulling **6 non-stock multi-ticker archive/index CSVs** (`SARMAAYA_ALL_HISTORICAL_DATA`, `PSX_2025_FULL_DATA`, `PSX_2005_FULL_DATA`, `PSX_2010_FULL_DATA`, `PSX_2020_FULL_DATA`, `KSE100_INDEX_HISTORY_2002_2026`) into training/evaluation as fake single stocks. Mixing unaligned multi-stock prices across adjacent dates created spurious jumps up to **`+28,928%`** (`SARMAAYA_ALL_HISTORICAL_DATA`, `close=1.32`) and **`+12,819%`** (`PSX_2025_FULL_DATA`), inflating OOS RMSE to **96.63%** (`MAE 16.18%`).
  2. PostgreSQL `fetch_stock_prices_from_postgres` (`load_historical_data.py`) had duplicate `(stock_id, bar_date)` rows for `ABL`, `ACIETF`, `ARCTM`, `ASLCPS`, `ASLPS` (fixed via `SELECT DISTINCT ON (pb.bar_date) ...` + index deduplication).
- **Post-Fix Clean Production OOS Results (`CANDIDATE_AND_PROD_BENCHMARKS.json`, `481` Genuine Equities, `n_train=496,083` [`<=2024-06-28`], `n_eval=191,340` [`2025-01-01..2026-11-03`]):**
  - **Classifier OOS:** Accuracy **38.81%**, Balanced Acc **38.03%**, Macro F1 **0.3633**, LogLoss **1.0891** (vs. uniform 3-class `1.0986`).
  - **Regressor OOS vs. Naive Baselines:** Model MAE **13.66%**, RMSE **29.45%**, R² **-0.0279**, Sign Acc **49.41%** (vs. Zero baseline `MAE 13.33%, RMSE 29.24%`; Train Mean `+1.96%`: `MAE 13.51%, RMSE 29.08%`; Train Median `-0.06%`: `MAE 13.33%, RMSE 29.25%`).
  - **Eval Target Quantiles & Largest Errors:** `p01 = -44.1%`, `p05 = -21.23%`, `p50 = -0.15%`, `p95 = +35.11%`, `p99 = +96.30%`, `max = +1207.72%`. Top remaining errors are legitimate micro-cap equity rallies (e.g., `BML` on `2025-07-23` at `4.79 PKR`, realized `+1207.72%`, predicted `+1.25%`). All genuine stocks & targets preserved unclipped.

---

## 5. Fresh Git Clone Reproduction, Reproducibility Boundary & Sample Discrepancy

- **Fresh Clone Source:** `git clone --branch chore/fyp1-freeze-verification` (`commit 1f2ecc7f`, `3,645` tracked files) into `%TEMP%\investopak_fresh_clone` with brand-new Python `3.12.10` virtualenv (`pip install -r InvestOPak/requirements-pinned.txt`).
- **Observed Fresh-Clone Workflow Outputs:**
  - `python InvestOPak/reproduce_all.py`: `exit code 0`. Candidate models reproduced **bit-for-bit identically (`file_sha_eq=True`, `metrics_eq=True`, `temp_eq=True`)** against commit `1f2ecc7f`!
  - `pytest tests` (no `.env` / PostgreSQL unconfigured): **130 passed, 7 skipped, 0 failed** (the 7 skips are strictly `test_database.py` x4 + `test_storage.py` x3 guarded by `@pytest.mark.skipif(not is_postgres_available())`). All 8 `hmmlearn` tests & `test_store_survives_disk_cache` PASSED.
  - `python InvestOPak/evaluation/technical_model_benchmark.py`: `exit code 0` (`hmmlearn_gaussian_hmm_active: true`).
  - `python test_cross_machine_portability.py`: **14/14 PASSED**.
- **Exact Reproducibility Boundary Documented Honestly:**
  - **`reproduce_all.py` Part 1 (`train_purged_v3_models.py`):** Trains & calibrates `5D / 10D / 20D` models cleanly from **committed processed feature panels** (`track_a_technical_panel.parquet`, `track_b_fundamental_panel.parquet`, `track_c_news_panel.parquet`, `market_index_kse100_v2.parquet`); it does **not** re-run upstream FinBERT NLP (`module 2`) or Module 0 scraping from external URLs/PDFs.
  - **`reproduce_all.py` Part 2 (`train_production_models`):** Regenerates all **65** features (`49` technical + `16` PIT fundamentals) directly from per-stock OHLCV CSVs (`InvestOPak/backend/data/stocks/*.csv`) + `fundamentals_pit_v2.parquet`.
- **Explanation of `763,935` vs. `763,936` AND Workspace `743,337 (481)` vs. Fresh Clone `1,159,401 (508)`:**
  - Earlier `763,935` vs. `763,936` came from two pre-fix runs hitting live local PostgreSQL (`market.price_bars`) across which 1 live price bar differed while multi-stock CSVs (`SARMAAYA_ALL_HISTORICAL_DATA`, `PSX_*_FULL_DATA`) were still included.
  - Current `743,337 (481 equities)` in workspace vs. `1,159,401 (508 equities)` in fresh clone occurs because workspace `.env` connects to local PostgreSQL (`PG_AVAILABLE=True`), where earlier DB ingestion loaded un-stitched `4`-bar snapshots for ~27 tickers (`ZUMA: 4`, `WAHDAT: 4`) and truncated older pre-2020 yearly rows compared to `_with_full_history` CSV stitching (`ZUMA: 6125` bars from `PSX_2002..2026_Full_Data.csv`). Fresh clone without `.env` uses CSV stitching across all `508` equities (`1,159,401` rows).

---

## 6. Git Repository Audit, Active Model & Dataset Inventories

- **Secrets & Git LFS / Large File Audit:**
  - `InvestOPak/.env` is properly ignored by `.gitignore` (not tracked); `0` secret tokens found across tracked/untracked text/code files (Note: `InvestOPak/backend/db/database.py` and `.env.example` contain a standard localhost dev fallback `postgres:admin@localhost:5432/investopak` — use explicit env overrides in non-local environments).
  - No `.gitattributes` / Git LFS currently configured. Largest tracked files: `InvestOPak/backend/data/track_a_technical_panel.parquet` (**96.19 MiB** / `100,867,009` bytes — below GitHub's 100 MiB binary hard block `104,857,600` bytes, though triggers GitHub's >50 MiB warning and >100 MB decimal threshold; recommend Git LFS if migrating remotes) and `Sarmaaya_All_Historical_Data.csv` (**59.58 MiB**). `processed_articles.jsonl` (**101.87 MiB**) is gitignored.
- **Tracked Repository Tree Summary (`3,645` tracked files on `chore/fyp1-freeze-verification`):**
  - `InvestOPak/` (`2,112` files: `backend/` `629`, `frontend/` `60`, `technical and fundamental/` `1,318`, `scripts/` `50`, `tests/` `20`, `news data/` `19`, `evaluation/` `6`, configs/requirements)
  - `docs/` (`1,262` files: `walkforward/` `1,192`, `reports/` `62`, `ga_results/` `5`)
  - `module 2 news sentiment analysis/` (`121` files — frozen)
  - `module 0 data preparation and quality/` (`104` files)
  - `independent_forecasting_v2/` (`25` files)
  - `investopak_fusion_research/` (`8` scripts)
  - Root scripts & guides (`.github/`, `setup_environment.py`, `SETUP_GUIDE.md`, `test_cross_machine_portability.py`, `.gitignore`, `.env.example`, `README.md`, `tests/`)
- **Obsolete Files Removed:** `investopak_fusion_research/models/purged_v2/` (3 duplicate `.joblib` files) and `investopak_fusion_research/models/purged_v3/` (3 duplicate `.joblib` files).
- **Canonical Dataset Inventory:** All 43 dataset groups cataloged in [DATASET_MANIFEST.csv](DATASET_MANIFEST.csv) (537 stock CSVs, `fundamentals_pit_v2.parquet`, `fundamentals_statements_cleaned.parquet`, `market_index_kse100_v2.parquet`, `track_a/b/c` parquets, Module 2 FinBERT outputs, JSON sector/news caches).
- **Active Canonical Model Inventory (`InvestOPak/backend/models/`):**

| Artifact | Features | Calibration / Target | OOS Eval Acc [95% CI] | SHA-256 |
|---|---:|---|---|---|
| `candidate_5d_tn.joblib` | 63 | 3-Class (±2%), `T_oos=1.5291` | **43.65%** [42.59%, 44.97%], ECE `0.0077` | `aa62891c4f9f5b8ba756d9c4cc4840614b2759a79b766522f8e6eb6c93cf6285` |
| `candidate_10d_tnh.joblib` | 66 | 3-Class (±2.5%, KSE Proxy), `T_oos=1.9937` | **40.46%** [39.24%, 41.77%], ECE `0.0026` | `a15c0e50d33823feb3f9af9053be2899d0d1654f4a245617b22f5f1653220f29` |
| `candidate_20d_tfn.joblib` | 75 | Binary (`R20 > 0%`), `T_oos=1.4562` | **54.81%** [53.33%, 56.31%], ECE `0.0494` | `0919ec49a0b33f8f2fda7b999c352d0cdef08bcd493e95380353f112007b1a81` |
| `investopak_production_models.pkl` | 65 | 3-Class + Cont. Return (481 PG / 508 CSV) | **38.81%** (3-Class), RMSE `29.45%` | `27a514aa84668894fce568ab3e8fbfbf0c7a0de708dd23014f36b7fc34896d98` |

---

## 7. Backend, PostgreSQL, API & Frontend Integration Results

- **Workspace Full Test Suite (`Python 3.12.10`, `hmmlearn==0.3.3`, PostgreSQL live):** **`137 passed, 0 skipped, 0 failed`** (`test_database.py` x6 PG tests PASSED, `test_storage.py` x3 PG tests PASSED, `test_regime.py` x4 & `test_walkforward.py` x11 PASSED, `test_store_survives_disk_cache` PASSED, `test_purged_splitter_suspended_stock_label_end_date_purge` PASSED, `test_eligible_psx_universe_excludes_archives` PASSED).
- **Cross-Machine Portability Suite (`test_cross_machine_portability.py`):** **14/14 PASSED**.
- **Deep FastAPI Schema & Payload Validation (`TestClient`):**
  - `GET /api/v2/forecasting-lab/analysis?ticker={OGDC,SYS}`: HTTP `200`, valid 5D/10D/20D classes/probabilities summing to `1.0`, exact benchmark match (`43.65%`, `40.46%`, `54.81%`) against `MODEL_MANIFEST_AND_METRICS.json`.
  - `POST /api/predict` (`{"ticker":"OGDC"}`): Mounted cleanly once `xgboost>=2.0.0` was added to `InvestOPak/requirements.txt`; HTTP `200`, valid 20D probabilities + selective abstention block.
  - `GET /api/ml/predict/OGDC`: HTTP `200`, valid `direction`, `probabilities`, `expected_return_20d_pct`.
  - `GET /api/stocks/OGDC/{risk,sector-context,conflicts,recommendation}` & `GET /api/v2/forecasting-lab/export-pdf/OGDC`: All HTTP `200`, valid JSON keys & `%PDF` export (`4,314` bytes).
- **Frontend Verification (`InvestOPak/frontend/`):** Pure static HTML/CSS/JS (no Node bundler/`package.json`). Updated `forecasting-lab.html` benchmark matrix & collapsible cards to match canonical `purged_v3` manifests. All **25** active JS files and inline HTML `<script>` blocks compile cleanly under Node `v24.20.0` (`InvestOPak/frontend/test.js` is an unreferenced legacy prototype snippet with escaped backticks).

---

## 8. Remaining Genuine Limitations

1. **Historical PSX Adjusted Prices Unavailable:** As audited in `remediation_v2_audit.json`, verified ex-dividend/split ratios are unavailable (`269` flagged discontinuity bars remain raw closes).
2. **PostgreSQL Historical Depth vs. CSV Stitching:** Workspace PostgreSQL `market.price_bars` has un-stitched `4`-bar histories for ~27 minor tickers (e.g. `ZUMA`) whereas `_with_full_history` CSV stitching recovers 2002–2026 history (`508` vs `481` eligible tickers). Re-running `load_csv_data_to_postgres` after stitching would align PG and CSV counts if desired in FYP2.
3. **Production Continuous Regressor Predictability:** Even after removing archive-CSV corruption (`96.63% -> 29.45% RMSE`), continuous 20D OLS/HGBR return prediction (`MAE 13.66%, R² -0.0279`) does not outperform constant zero (`MAE 13.33%, RMSE 29.24%`) and remains shadowed/diagnostic while classification handles gating.
4. **Module 2 FinBERT News Sparsity & `hmmlearn` Python 3.14 Wheel Availability:** Frozen historical news corpus has `99.4%` headline-only articles before FYP2 ingestion upgrades; `hmmlearn` requires Python `<=3.12` (or C++ compiler) for prebuilt Windows wheels.
5. **External GitHub Storage Policy:** `track_a_technical_panel.parquet` (`96.19 MiB`) sits under GitHub's `100 MiB` hard limit but above `50 MiB`; configuring Git LFS before remote pushes of binary artifacts is recommended.
