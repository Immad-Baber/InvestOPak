# InvestOPak — Final FYP1 Pre-Freeze Verification Report

**Verification Date:** 2026-12-04  
**Verification Branch:** `chore/fyp1-freeze-verification` (local branch — `main` untouched & unpushed)  
**Pre-Cleanup Baseline Tag:** `fyp1-pre-cleanup-checkpoint`  
**Canonical Verified Python Environment:** `Python 3.12.10` (`InvestOPak/requirements-pinned.txt`, `hmmlearn==0.3.3`)  
**Frozen Scope (`module 2 news sentiment analysis/` & `InvestOPak/backend/agents/*`):** `git diff --stat fyp1-pre-cleanup-checkpoint` is empty (**0 modifications**).

---

## 1. Status of the Six Original Technical Fixes

| # | Original Issue | Resolution & Verification |
|---|---|---|
| 1 | Walk-forward leakage (20 rows vs. 20 trading dates) | `PurgedWalkForwardSplitter.split` in `InvestOPak/backend/dataset_builder.py` purges by unique `DatetimeIndex` trading dates (`cutoff_date_pos = test_start_date_pos - horizon - 1`), and checks per-symbol `label_end_date` boundary purging (`test_purged_splitter_suspended_stock_label_end_date_purge` & `test_purged_splitter_multi_stock_no_trading_date_overlap` PASS). |
| 2 | Random 15% early-stopping split & `test_evaluate_experiment` failure | `create_classifier` / `create_regressor` in `InvestOPak/backend/ml_engine.py` removed `early_stopping=True, validation_fraction=0.15` (now `early_stopping=False, l2_regularization=1.0, min_samples_leaf=30, max_iter=100`). Added per-fold column non-NaN guard (`notna().sum() >= 2`). `test_evaluate_experiment` PASSES. |
| 3 | Regime `.bfill()` lookahead leakage | Removed `.bfill()` in `InvestOPak/backend/model_registry.py`; causal `df_m[c].ffill().fillna(1.0 if c == "hmm_regime_sideways" else 0.0)`. `regime.detect(..., asof=cutoff)` truncates before scaling/fitting/smoothing. |
| 4 | Misleading accuracy, baseline & compounded overlapping-trade metrics | Removed invalid `"accuracy_3class": 42.55` on binary 20D in `CANDIDATE_MODEL_REGISTRY`; updated `model_registry.py` and `forecasting-lab.html` to canonical `purged_v3` (`43.65%`, `40.46%`, `54.81%`) and canonical 508-equity production OOS (`38.47%`) metrics; removed improper `np.cumprod()` compounding on overlapping 20D trades in `compute_financial_performance` (reports `non_compounded_trade_level: true`, `mean_trade_return_pct`, `worst_single_trade_pct`). |
| 5 | Promote verified `purged_v3` models | Trained & promoted clean `purged_v3` checkpoints (`63`, `66`, `75` features) via `investopak_fusion_research/train_purged_v3_models.py` (train `<=2023-12-31` purged, OOS temp-calib `2024` purged, strict per-ticker `end_{h}d < 2024-01-01 / 2025-01-01`). |
| 6 | Production `ml_engine` 4-stock & DB/CSV divergence | Replaced `DEFAULT_UNIVERSE` with `get_eligible_psx_universe(min_bars=252, use_postgres=False)`. Offline training & evaluation read deterministically from the canonical **508-equity** CSV snapshot (`1,159,893` observations) regardless of local PostgreSQL state, while PostgreSQL remains intact as the operational runtime database. |

---

## 2. Canonical Dataset Source, Integrity Audit & Hash

- **Canonical Offline Production Dataset:** `InvestOPak/backend/data/stocks/*.csv` (`508` eligible PSX equities) + `InvestOPak/backend/data/fundamentals_pit_v2.parquet`
- **Deterministic Dataset SHA-256:** `5e5e3c001c28a360cf8c42d3fe5b46596b71534a528aac4a4f5011f68dc8a0e7`
- **Universe & Sample Counts:**
  - **508** eligible equities (`>= 252` valid OHLCV sessions), **30** excluded (`27` combined multi-stock/index CSV archives `PSX_*_FULL_DATA`, `SARMAAYA_ALL_HISTORICAL_DATA`, `KSE100_INDEX_HISTORY_2002_2026`; `2` benchmark indices `KSE100`, `PSX`; `1` invalid filename key `SARMAAYA`).
  - **1,169,561** raw OHLCV bars (`2000-08-15` to `2026-12-04`) -> **1,159,893** resolved 20D training samples across all `508` equities.
- **508-Equity Dataset Integrity Audit Results:**
  - Duplicate or non-monotonic dates: `0`
  - Non-positive or NaN closes: `0`
  - `high < low` inversions: `0`
  - Negative volumes: `0`
  - Single-day price jumps `> 50%`: `72` bars (`0.006%` of raw bars), reflecting unadjusted corporate actions/re-listings (preserved honestly rather than arbitrarily clipped, since verified split/ex-dividend ratios are unavailable).
- **Operational PostgreSQL Note:** Local PostgreSQL (`market.price_bars`) previously held un-stitched `4`-bar histories for ~27 minor tickers (e.g., `ZUMA`, `WAHDAT`, `BLUEX`), which caused the earlier `481` (`743,337`) vs. `508` (`1,159,401`) divergence. Setting `use_postgres=False` for offline `ml_engine` training & evaluation resolves the divergence cleanly without altering the operational DB.

---

## 3. Genuine Gaussian HMM Verification (`Python 3.12.10` + `hmmlearn==0.3.3`)

- **All 8 Previously Skipped HMM Tests Executed & Passed (`15/15` in `test_regime.py` + `test_walkforward.py`):**
  - `test_regime.py`: `test_asof_ignores_appended_future`, `test_repeat_deterministic`, `test_planted_three_regimes_above_chance` (plus `test_too_little_history`) — **4/4 PASSED**.
  - `test_walkforward.py`: `test_forward_filter_matches_hmmlearn_on_last_day`, `test_appending_future_data_changes_nothing`, `test_model_is_trained_only_on_earlier_years`, `test_calibration_uses_only_resolved_earlier_predictions`, `test_score_has_baselines_confusion_and_kappa` (plus 6 base tests) — **11/11 PASSED**.
- **Genuine HMM vs. 10D KSE-100 Momentum-Proxy Distinction:**
  - `GENUINE_LEAKAGE_AUDIT_RESULTS.json` confirms `"hmmlearn_gaussian_hmm_active": true` (`regime.detect(..., asof=cutoff)` fits 3-state `GaussianHMM`, `hmm_regime_asof_max_diff = 0.0`).
  - `candidate_10d_tnh.joblib` (`66` features) retains its existing schema column names `hmm_regime_{bear,sideways,bull}`, which compute causal KSE-100 20D trailing-momentum proxy states (`T+N+KSE100-Proxy`).

---

## 4. Feature-Level Leakage Audit Coverage (`GENUINE_LEAKAGE_AUDIT_RESULTS.json`)

Executed via `InvestOPak/evaluation/technical_model_benchmark.py` (`exit code 0`):
- **Schema Audit (`63 / 66 / 75 / 65`):** `0` `fwd_*`/`target_*`/`future_*`/`next_*`/`lead_*` columns across all 4 active models.
- **Full vs. Truncated vs. `2x` Future-Perturbed (`OGDC`, `HBL`, `SYS` at `2022-06-30` & `2024-06-28`):** `65` `dataset_builder` features, `15` `indicators.compute_all` series, causal `GaussianHMM`, `risk_engine`, and `sector_context` all yielded `max_diff = 0.0`.
- **Stage 4 Recomputed Pipelines (`independent_forecasting_v2/src/stage4_features.py` at `2024-06-28`):** Track A (`153` checks), Track B (`36` checks), Track C (`33` checks), and KSE-100 causal proxy (`2022-06-30` & `2024-06-28`) all yielded `max_diff = 0.0`.
- **Per-Ticker Boundary Audit (`5D / 10D / 20D`):** `tr_cross_into_cal = 0`, `cal_cross_into_ev = 0` after filtering `end_{h}d < 2024-01-01 / 2025-01-01` (resolving the 2 thinly-traded ticker crossings `IBFL`, `SSOM`).
- **Synthetic Positive Control:** `Close.shift(-5)` at `2024-06-28` -> `synthetic_positive_control_detected: true`.

---

## 5. Active Canonical Model Inventory & Synchronized Benchmarks

| Artifact (`InvestOPak/backend/models/`) | Features | Split / Role | OOS Benchmark [95% CI] | SHA-256 |
|---|---:|---|---|---|
| `candidate_5d_tn.joblib` | 63 | Eval (`<=2023` purged train, `2024` OOS calib, `2025–2026` test) | **43.65%** [42.59%, 44.97%], LL `1.0622`, ECE `0.0077` | `aa62891c4f9f5b8ba756d9c4cc4840614b2759a79b766522f8e6eb6c93cf6285` |
| `candidate_10d_tnh.joblib` | 66 | Eval (`<=2023` purged train, `2024` OOS calib, `2025–2026` test) | **40.46%** [39.24%, 41.77%], LL `1.0774`, ECE `0.0026` | `a15c0e50d33823feb3f9af9053be2899d0d1654f4a245617b22f5f1653220f29` |
| `candidate_20d_tfn.joblib` | 75 | Eval (`<=2023` purged train, `2024` OOS calib, `2025–2026` test) | **54.81%** [53.33%, 56.31%], LL `0.6928`, ECE `0.0494` | `0919ec49a0b33f8f2fda7b999c352d0cdef08bcd493e95380353f112007b1a81` |
| `investopak_production_models.pkl` | 65 | **Deployment:** all **1,159,893** samples (`508` equities); **Eval Model:** `n_train=867,501` (`<=2024-06-28`), `n_eval=228,467` (`2025-01-01..2026-11-03`) | **38.47%** 3-Class (Bal `37.58%`, LL `1.0971`); **Reg (Diagnostic):** MAE `12.14%`, RMSE `23.55%`, R² `-0.0681` | `79e5bc9a6f03f1a085bc952fd054e90e30b6daca1d6c105a78b46e85d724bffe` |

- **Production Regression & Recommender Audit (`CANDIDATE_AND_PROD_BENCHMARKS.json`):**
  - Naive 20D regression baselines on `n_eval=228,467`: Zero (`MAE 11.76%, RMSE 23.02%`), Train Mean `+1.65%` (`MAE 11.86%, RMSE 22.84%`), Train Median `+0.09%` (`MAE 11.76%, RMSE 23.01%`).
  - Eval return quantiles: `p01 = -32.19%`, `p50 = +0.09%`, `p99 = +84.29%`, `max = +665.99%` (`ICIBL` `2025-05-30`).
  - Verified `InvestOPak/backend/recommendation_synthesizer.py` never imports `ml_engine` or reads continuous regression predictions; recommendations are driven solely by calibrated candidate probabilities, risk bounds, sector context, and conflicts.

---

## 6. Fresh Git Clone Production Reproducibility Evidence

- Cloned `chore/fyp1-freeze-verification` (`commit 41fe3b9f`, `3,645` tracked files) into `%TEMP%\investopak_fresh_clone` (no `.env`, no access to original workspace) and ran `train_production_models(save_to_disk=True)` under Python `3.12.10`:
  - `eligible_stock_count_eq`: `True` (**508** vs **508**)
  - `symbols_eq`: `True`
  - `samples_eq`: `True` (**1,159,893** vs **1,159,893**)
  - `features_eq`: `True` (**65** vs **65**)
  - `dataset_sha256_eq`: `True` (`5e5e3c001c28a360cf8c42d3fe5b46596b71534a528aac4a4f5011f68dc8a0e7`)
- **Reproducibility Boundary:** Candidate training (`train_purged_v3_models.py`) starts from committed processed feature panels (`track_a/b/c`, `market_index_kse100_v2.parquet`) and does not re-run upstream FinBERT NLP (`module 2`) or raw scraping; production training (`train_production_models`) regenerates all 65 features directly from `stocks/*.csv` + `fundamentals_pit_v2.parquet`.

---

## 7. Backend, PostgreSQL, API & Frontend Verification

- **Backend & PostgreSQL Test Suite (`Python 3.12.10`, `hmmlearn==0.3.3`):** **`137 passed, 0 skipped, 0 failed`** (`test_database.py` x6 PG tests PASSED, `test_storage.py` x3 PG tests PASSED, `test_regime.py` x4 & `test_walkforward.py` x11 PASSED, `test_store_survives_disk_cache` PASSED).
- **Cross-Machine Portability (`test_cross_machine_portability.py`):** **14/14 PASSED**.
- **API & Static Frontend Parity:** Verified `POST /api/predict` (`xgboost` dependency added to `requirements.txt` & `requirements-pinned.txt`), `/api/ml/predict/OGDC`, `/api/v2/forecasting-lab/analysis?ticker=OGDC` (`508 Eligible Equities`, `38.47% OOS`), `/api/stocks/OGDC/{risk,sector-context,conflicts,recommendation}`, `/api/v2/forecasting-lab/export-pdf/OGDC`, and `GET /forecasting-lab.html` (`38.47% OOS (508 Equities)`).
- **Browser Smoke Test Note:** Local `uvicorn` was started cleanly; Chrome DevTools MCP could not attach because `DevToolsActivePort` was unavailable on the host. All 25 active JS/HTML script blocks compiled cleanly under Node `v24.20.0`.

---

## 8. Repository Hygiene, Tree Summary & Frozen Scope

- **Removed Obsolete Files:**
  - `InvestOPak/frontend/test.js` (confirmed unreferenced legacy prototype with broken escaped backticks)
  - `investopak_fusion_research/models/purged_v2/` (3 duplicate checkpoints)
  - `investopak_fusion_research/models/purged_v3/` (3 duplicate checkpoints)
- **Superseded Historical Report Marked:** Added `[HISTORICAL — SUPERSEDED]` notice to `docs/reports/FINAL_REPOSITORY_CONSOLIDATION_REPORT.md`.
- **Canonical Dataset Inventory:** 43 dataset entries documented in [DATASET_MANIFEST.csv](DATASET_MANIFEST.csv).
- **Tracked Repository Tree (`3,644` files):** `InvestOPak/` (`2,111`), `docs/` (`1,262`, including `docs/walkforward/` `1,192` consumed by `track_record.py` and `docs/reports/` `62`), `module 2 news sentiment analysis/` (`121` — frozen), `module 0 data preparation and quality/` (`104`), `independent_forecasting_v2/` (`25`), `investopak_fusion_research/` (`8`), plus root config/guides/scripts (`13`).
- **Git LFS & Security:** `InvestOPak/.env` ignored (`0` leaked API keys/tokens). `track_a_technical_panel.parquet` (`96.19 MiB` / `100.87 MB`) and `Sarmaaya_All_Historical_Data.csv` (`59.58 MiB`) exceed GitHub's `50 MiB` warning threshold (`96.19 MiB < 100 MiB` binary cap); configure Git LFS before remote pushes.
- **Frozen-Scope Git Diff (`fyp1-pre-cleanup-checkpoint`):** Empty for `module 2 news sentiment analysis/` and `InvestOPak/backend/agents/`.

---

## 9. Remaining Documented Limitations

1. **Historical Adjusted Prices Unavailable:** Verified split/ex-dividend adjustment factors are absent (`remediation_v2_audit.json`), so unadjusted corporate-action jumps remain in raw historical series (`72` single-day jumps `>50%`).
2. **Continuous Regressor Diagnostic Only:** Production 20D regressor (`MAE 12.14%, RMSE 23.55%, R² -0.0681`) does not outperform constant zero (`MAE 11.76%, RMSE 23.02%`) and is not used by `recommendation_synthesizer.py`.
3. **Operational PostgreSQL Minor-Ticker Sync Lag:** Operational `market.price_bars` still retains un-stitched `4`-bar histories for ~27 minor tickers (`ZUMA`, `WAHDAT`, `BLUEX`), isolated from offline training/evaluation via `use_postgres=False`.
4. **Module 2 News Sparsity & Python Wheel Support:** Frozen news corpus is `99.4%` headline-only prior to FYP2 ingestion; `hmmlearn==0.3.3` requires Python `<=3.12` (or C++ build tools) on Windows.
5. **Live Browser Rendering Unverified via DevTools:** Static HTML serving (`TestClient`) and Node `v24.20.0` JS syntax passed, while interactive Chrome DevTools inspection was skipped due to absent `DevToolsActivePort`.
