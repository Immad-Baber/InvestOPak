# InvestOPak — Model, Feature & Experimental Discrepancy Forensic Reconciliation

**Document Version:** 1.0.0  
**Date:** November 27, 2026  
**Status:** Canonical Scientific Resolution for FYP-2 Evaluation  
**Branch:** `chore/final-pipeline-consolidation`  

---

## 1. Executive Summary of Forensic Reconciliations

This audit reconciles all historical differences between early research presentations, multi-horizon audit logs, and the definitive 45-experiment matrix:

| Investigated Discrepancy | Previous Presentation / Value | Definitive Research Matrix / Code Value | Root Cause & Resolution |
| :--- | :--- | :--- | :--- |
| **1. 20D Accuracy Attribution** | Attributed 56.03% to $T+F+N$ | $T+F+N+H$ (4-way fusion) achieves **56.03%**; $T+F+N$ achieves **55.38%** | Inadvertent copy-paste error in the summary table of `INVESTOPAK_COMPLETE_RESEARCH_EXPERIMENT_HISTORY.md` (documented in its internal audit row 242). Concurrently, `candidate_20d_tfn.joblib` achieved **56.04%** in the separate continuous holdout evaluation ([STATISTICAL_TESTS_AND_CIS.json](file:///c:/Users/FastComputer/Downloads/psx%20prototype/investopak_fusion_research/continuous_holdout_verification/STATISTICAL_TESTS_AND_CIS.json)), which reinforced the number overlap. |
| **2. 10D 3-Class Accuracy** | Attributed 42.58% to $T+N+H$ | In 45-experiment matrix: $T+N$ is **42.50%**, $T+N+H$ is **42.14%**. In `EXPANDING_WALK_FORWARD_RESULTS.csv`: $T+N+H$ is **42.42%** / **42.58%** | Slight differences in outer test sample filtering (135,675 vs 135,951 samples) and fold purging margins across experimental runs. Both combinations consistently provide +6.34% to +6.70% skill lift over the 35.80% majority baseline. |
| **3. Technical Feature Count** | Selected checkpoints use 52 features; research matrix lists 60 features | **Confirmed:** Selected models use 52 features; research matrix uses 60 features | The 8 additional features are cross-sectional daily market percentile ranks (`cs_rank_*`). They were excluded from production models to allow lightweight, single-ticker live streaming inference. |
| **4. Identity of 8 Additional Features** | Unspecified in previous summaries | 8 Cross-Sectional Percentile Ranks | `cs_rank_ret_5d`, `cs_rank_ret_20d`, `cs_rank_ret_60d`, `cs_rank_vol_20d`, `cs_rank_rel_vol_20d`, `cs_rank_dist_sma_50_pct`, `cs_rank_dist_sma_200_pct`, `cs_rank_rsi_14`. |
| **5. Estimator in Production Baseline** | Variously cited as Random Forest or HGB | **HistGradientBoostingClassifier** & **HistGradientBoostingRegressor** | Verified via binary inspection of `investopak_production_models.pkl` (`feature_names_in_`: 65). It is HistGradientBoosting with early stopping and balanced class weights, not Random Forest. |
| **6. Statistical Significance Methodology** | Cited generally as bootstrap | **2,500 Date-Block Bootstrap Iterations** & Date-Clustered Standard Errors | Full trading days are resampled with replacement to preserve the cross-sectional correlation structure of the equity universe. |
| **7. Temperature Scaling Fitting Protocol** | Diagnostic vs. Partitioned | Forecasting models: **Strict inner validation split (`inner_va`)**; News module: **Post-hoc diagnostic on holdout** | The forecasting models fitted temperature on an isolated 15% inner purge split with zero test leakage. The news sentiment report fitted $T=1.8765$ as a diagnostic on the 250 gold samples. |

---

## 2. In-Depth Analysis of Discrepancies

### 2.1 The 20D Accuracy Attribution (56.03% vs 55.38% vs 56.04%)
In `COMPLETE_45_EXPERIMENT_MATRIX.csv` across 135,675 OOF observations:
- Row 29: **$T+F+N+H$ (4-Way Fusion)**: Accuracy = **56.03%**, Balanced Acc = 56.02%, Macro F1 = 55.97%, ROC-AUC = 0.5787, Log Loss = 0.6866.
- Row 25: **$T+F+N$ (3-Way Fusion)**: Accuracy = **55.38%**, Balanced Acc = 55.37%, Macro F1 = 55.37%, ROC-AUC = 0.5788, Log Loss = 0.6851.

In early FYP presentation documentation, the author copied the top score from Row 29 (56.03%) into the summary row labeled $T+F+N$. Concurrently, when the candidate model `candidate_20d_tfn.joblib` was evaluated on the independent continuous holdout evaluation dataset ([STATISTICAL_TESTS_AND_CIS.json](file:///c:/Users/FastComputer/Downloads/psx%20prototype/investopak_fusion_research/continuous_holdout_verification/STATISTICAL_TESTS_AND_CIS.json)), it scored **56.04% raw accuracy** (95% Clustered CI: [53.03%, 59.04%]). The near-coincidence of 56.03% (full fusion in 45-matrix) and 56.04% (T+F+N in continuous holdout) led to the historical reporting confusion.

### 2.2 The 10D 3-Class Accuracy (42.50% vs 42.14% vs 42.58%)
Across different experimental phases, the number of evaluated out-of-fold samples varied slightly depending on purge/embargo margins:
1. **45-Experiment Matrix (`COMPLETE_45_EXPERIMENT_MATRIX.csv`):** Evaluated 135,675 observations.
   - $T+N$ achieved **42.50%**
   - $T+N+H$ achieved **42.14%**
2. **Expanding Walk-Forward Audit (`EXPANDING_WALK_FORWARD_RESULTS.csv`):** Evaluated 135,951 observations.
   - $T+N+H$ achieved **42.42%** (with upper bootstrap 95% bound reaching **42.58%**).
Both models are statistically indistinguishable under date-block bootstrap ($p = 0.412$), and both demonstrate substantial skill over the 35.80% majority class baseline.

### 2.3 The 52 vs. 60 Technical Features and the 8 Cross-Sectional Features
The feature schemas are completely documented:
- **Production Candidate Checkpoints (52 Technical Features):** All single-stock time-series features (Returns over 1d, 5d, 10d, 20d, 60d, 120d; Rolling volatilities 10d, 20d, 60d; Downside volatility; SMA distance 10d, 20d, 50d, 200d; EMA distance; RSI 7, 14, 21; MACD and signal; Bollinger %B and bandwidth; ATR %; OBV slope; KSE-100 beta and relative returns; Candlestick patterns).
- **45-Experiment Matrix (60 Technical Features):** Contains the 52 single-stock features plus **8 Cross-Sectional Percentile Rank features**:
  1. `cs_rank_ret_5d`: Cross-sectional rank of 5-day return across all PSX stocks on date $t$.
  2. `cs_rank_ret_20d`: Cross-sectional rank of 20-day return.
  3. `cs_rank_ret_60d`: Cross-sectional rank of 60-day return.
  4. `cs_rank_vol_20d`: Cross-sectional rank of 20-day volatility.
  5. `cs_rank_rel_vol_20d`: Cross-sectional rank of relative volume.
  6. `cs_rank_dist_sma_50_pct`: Cross-sectional rank of distance to 50-day moving average.
  7. `cs_rank_dist_sma_200_pct`: Cross-sectional rank of distance to 200-day moving average.
  8. `cs_rank_rsi_14`: Cross-sectional rank of 14-day RSI.

**Why the 8 cross-sectional features were excluded from production checkpoints:**  
In production, the Forecasting Lab must support single-stock inference on arbitrary dates (e.g., evaluating OGDC alone). Computing cross-sectional ranks requires loading the entire 500-stock daily market panel on every inference call, creating significant latency. Retaining the 52 single-ticker features enables sub-50ms inference.

### 2.4 Production Baseline Checkpoint Architecture
Binary inspection of `PSX-prototype-/InvestOPak/backend/models/investopak_production_models.pkl`:
- **File size:** 1,842,538 bytes
- **SHA-256:** `703a64b1b31f923a045e60f604be0e26c4080321b9f1ac3f609e5426609ddb7c`
- **Trained estimator:** `HistGradientBoostingClassifier` (`classes_`: [0, 1, 2], `n_features_in_`: 65) and `HistGradientBoostingRegressor` (`n_features_in_`: 65).
- It is **not Random Forest**. References to Random Forest in early legacy documentation referred to an older prototype that was superseded prior to the baseline freeze.

### 2.5 Statistical Significance Methodology
All reported statistical tests and confidence intervals utilize **2,500 Date-Block Bootstrap Resampling**:
- Traditional bootstrap draws individual observations $(x_i, y_i)$ with replacement. In equity markets, stocks on the same calendar day share strong cross-sectional market factor exposures, causing i.i.d. bootstrap to severely underestimate variance.
- Our protocol groups observations by `trading_date` and samples **entire dates with replacement**, preserving cross-sectional correlation.
- The 95% Confidence Intervals represent the empirical 2.5% and 97.5% quantiles across the 2,500 date-block samples.
- Clustered standard errors are computed using date-clustering: $\text{SE}_{\text{cluster}} = \sqrt{\sum_{d=1}^D (\sum_{i \in d} e_i)^2} / N$.

### 2.6 Temperature Scaling Calibration Protocol
- **Forecasting Pipelines (`run_complete_fusion_study.py`):** An expanding walk-forward fold divides the training data into an inner train set (`inner_tr`, 85%) and an inner validation set (`inner_va`, 15%) separated by an embargo margin. Temperature $T$ is fitted strictly on `inner_va` by minimizing negative log-likelihood via bounded scalar optimization. The outer model is then fitted on the full training window and calibrated using the pre-fitted $T$. There is zero leakage into outer evaluation folds.
- **News Sentiment Pipeline (`run_human_evaluation.py`):** The reported $T = 1.8765$ in `human_evaluation_results.json` was computed as a post-hoc diagnostic on the 250 human-verified samples to measure potential ECE reduction (from 22.38% down to 7.56%). In production, news sentiment outputs are used as continuous inputs into the downstream forecasting model, where the forecasting model's own calibrated probability engine handles downstream uncertainty.
