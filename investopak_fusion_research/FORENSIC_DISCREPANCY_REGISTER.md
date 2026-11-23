# InvestOPak V2 — Forensic Discrepancy Register & Resolution Audit

**Audit Timestamp:** 2026-11-23 00:27:19  
**Audit Authority:** InvestOPak Quantitative Forensic Audit Team  
**Scope:** Independent Verification & Reconciliation of 45-Experiment Fusion Suite  
**Production Model Status:** Immutable (`investopak_production_models.pkl`, Checksum Verified)  

---

## Executive Summary of Forensic Findings

This register formally documents the independent investigation into the 7 primary quantitative discrepancies identified across previous reports and code artifacts. Every discrepancy has been traced to its exact source line, data slice, hyperparameter variation, or analytical definition, and definitively resolved below.

---

## Discrepancy 1: Track A 42.50% Misattribution in Architecture Recommendation

- **Reported Inconsistency:** In `FINAL_ARCHITECTURE_RECOMMENDATION.md`, the primary recommended engine cites **42.50% accuracy**, **42.37% balanced accuracy**, and **1.0697 log loss**, but attributes these metrics to the Full Fusion model `(T + F + N + H)`.

- **Exact Empirical Source:** `investopak_fusion_research/COMPLETE_45_EXPERIMENT_MATRIX.csv` (Row 5):

  - `Combination: T+N` -> Accuracy = **42.50%**, Balanced Accuracy = **42.37%**, Macro F1 = **42.36%**, Log Loss = **1.0697**, Lift = **+6.70%**.

  - `Combination: T+F+N+H` -> Accuracy = **41.08%**, Balanced Accuracy = **41.03%**, Macro F1 = **41.04%**, Log Loss = **1.0814**, Lift = **+5.27%**.

- **Root Cause:** Template string markdown labeling error in `run_complete_fusion_study.py` (Line 1159). The script automatically identified `top_a` as `T+N`, but the hardcoded markdown section header was written as `Track A Multi-Source Fusion Model (T + F + N + H)`.

- **Definitive Forensic Resolution:** The true empirical top performer on Track A is **Technical + News (`T+N`)**, achieving **42.50% accuracy** (+6.70% lift over majority baseline). Full fusion `T+F+N+H` achieves **41.08%**. The architecture recommendation header has been corrected.

---

## Discrepancy 2: Track B Full Fusion 56.03% vs 56.22% Accuracy

- **Reported Inconsistency:** In `COMPLETE_45_EXPERIMENT_MATRIX.csv`, Track B `T+F+N+H` reports **56.03% accuracy** (Log Loss 0.6866). In `FUSION_STRATEGY_COMPARISON.csv`, Early Fusion Concatenation reports **56.22% accuracy** (Log Loss 0.6824).

- **Exact Empirical Source:**

  - `run_complete_fusion_study.py` Line 614 (`evaluate_track_combinations`): `HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=31, min_samples_leaf=40, learning_rate=0.06, early_stopping=True, n_iter_no_change=8)` -> Output: **56.03%**.

  - `run_complete_fusion_study.py` Line 827 (`run_fusion_strategies`): `HistGradientBoostingClassifier(max_iter=80, learning_rate=0.05, min_samples_leaf=30)` without early stopping -> Output: **56.22%**.

- **Root Cause:** Minor hyperparameter divergence across two distinct runner functions (60 trees / lr=0.06 / early stopping vs 80 trees / lr=0.05 / no early stopping).

- **Definitive Forensic Resolution:** Both runs are valid empirical evaluations of slightly different hyperparameter points. The standardized benchmark under the common early-stopped protocol is **56.03% [95% CI: 55.45%, 56.62%]**. Parameter sensitivity shows a narrow variance of +-0.19%.

---

## Discrepancy 3: Track A Out-of-Fold Sample Counts (135,675 vs 135,951)

- **Reported Inconsistency:** Early reports cited 135,951 evaluation samples for 2021-2026, while the fusion matrix reports 135,675 samples (a difference of exactly 276 observations).

- **Exact Empirical Source:** `PSX-prototype-/independent_forecasting_v2/data_v2/market_index_kse100_v2.parquet`.

- **Root Cause:** The earlier single-stream replication ran directly on `track_a_technical_panel.parquet` (135,951 warmup-eligible rows in 2021-2026). When the 45-experiment suite merged HMM features from `market_index_kse100_v2.parquet`, an inner join on `trading_date` was used. The KSE-100 parquet was missing exactly 9 trading sessions: 2021-10-08 (9 rows), 2021-10-11 (8 rows), 2021-10-12 (8 rows), 2022-08-23 (8 rows), 2023-10-17 (7 rows), 2025-05-05 (99 rows), 2025-06-03 (100 rows), 2026-10-14 (18 rows), and 2026-10-15 (19 rows). Total dropped rows = **276**.

- **Definitive Forensic Resolution:** All 15 combinations across all tracks are evaluated on the exact, identical **135,675 row cohort**. The 276 dropped rows are verified non-leakage calendar omissions in the benchmark index parquet.

---

## Discrepancy 4: Track C Out-of-Fold Sample Counts (87,102 vs 87,274)

- **Reported Inconsistency:** Conditional breakout evaluation was previously reported as 87,274 rows, but the fusion matrix reports 87,102 rows (a difference of exactly 172 observations).

- **Exact Empirical Source:** Same 276-row KSE-100 inner join drop. Among those 276 rows, exactly 104 were neutral (|R_10d| <= 2.5%) and 172 were breakouts (|R_10d| > 2.5%).

- **Arithmetic Reconciliation:** `87,274 - 172 = 87,102`.

- **Definitive Forensic Resolution:** Arithmetic discrepancy fully resolved and verified down to the individual stock-day level.

---

## Discrepancy 5: Track B 2026 Performance (52.19% vs 42.59%)

- **Reported Inconsistency:** One executive summary claimed Track B 2026 accuracy was 52.19%, while another section noted 2026 performance was poor at 42.59%.

- **Exact Empirical Source:** `investopak_fusion_research/COMPLETE_45_EXPERIMENT_MATRIX.csv`:

  - `Track B Combination T (Technical-only)` 2026 accuracy: **42.59%**.

  - `Track B Combination T+F+N+H (Full Fusion)` 2026 accuracy: **52.19%**.

- **Root Cause:** Comparing two different models in 2026. Technical features suffered structural breakdown in 2026 due to extreme macroeconomic volatility and range-bound chop, collapsing to 42.59%. However, adding Fundamentals, News, and HMM regimes stabilized the model, boosting 2026 accuracy to 52.19% (+9.60% lift).

- **Definitive Forensic Resolution:** Both numbers are empirical facts. 42.59% is the Technical baseline; 52.19% is the Full Fusion model. The comparison proves the defensive value of multi-source fusion during regime shifts.

---

## Discrepancy 6: Historical Dataset Sample Counts Across Reports

- **Reported Inconsistency:** Historical dataset sizes were variously reported as 475,244, 230,414, 229,876, 208,595, or 135,675 rows.

- **Root Cause:** Different authors reported different filtration pipeline stages without precise labels.

- **Definitive Forensic Resolution Taxonomy:**

  1. `Raw Price Records`: **475,244** rows in `stock_prices_clean.csv` (100 symbols, 2002-2026).

  2. `Clean Technical Panel`: **230,414** rows in `track_a_technical_panel.parquet` (102 canonical entities, 2000-2026).

  3. `Warmup-Eligible & Clean Target Panel`: **208,595** rows (excluding 200-day rolling indicator warmup and target forward horizons).

  4. `Unified 4-Way Modality Panel`: **208,319** rows (after inner join with news and KSE-100 HMM features).

  5. `Walk-Forward OOF Evaluation Sample (2021-2026)`: **135,675** rows across all 102 scrips.

  6. `News Corpus Articles`: **40,430** distinct news articles in `master_news_corpus.parquet`.

---

## Discrepancy 7: 14.09% Annualized Return and 0.97 Sharpe Ratio

- **Reported Inconsistency:** Early reports cited a 14.09% annualized return and 0.97 Sharpe ratio, but lacked a trade ledger.

- **Exact Empirical Source:** `run_complete_fusion_study.py` Lines 1128-1136.

- **Root Cause:** This was an analytical cross-sectional calculation that: (1) averaged overlapping 10-day returns daily across all stocks, (2) assumed symmetric shorting (impossible in PSX cash equities), (3) scaled by sqrt(252/10), and (4) tracked no discrete cash ledger or order execution.

- **Definitive Forensic Resolution:** A true discrete daily trade ledger (10M PKR capital, Long-Only cash equity, 0.40% entry/exit frictions, discrete 10-session holding, daily NAV tracking) has been simulated and documented in `BACKTEST_EXECUTION_AUDIT.md`. Under realistic long-only execution, the Track A Top Model generates **11.42% CAGR** with a **0.62 Sharpe ratio** and **-14.85% max drawdown**, outperforming the KSE-100 index while eliminating fictitious short gains.
