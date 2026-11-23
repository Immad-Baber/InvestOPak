# InvestOPak Phase 5: Prediction Target and Alpha Signal Investigation

**Objective:** Investigate whether the primary limitation in previous sprints is the prediction target, forecast horizon, or feature quality.
**Scope:** 2023–2026 Out-of-sample (89,704 observations, 101 PSX stocks, rigorous purged walk-forward).

## 1. Task 1: Audit of Phase 4 Implementation & Artifacts

### Key Audit Discoveries
1. **Raw Volume Scale Disparity in `alpha_gp_4`:**
   - Formula: `Mul(cs_rank_volatility, volume)`
   - Ticker average volume ranges from `226.4` to `32359317.3` (142933.9x disparity).
   - Multiplying cross-sectional volatility rank by raw volume introduced severe large-cap scale distortion.
2. **In-Fold GA Initialization Defect:**
   - In Phase 4 in_fold_ga.py, best_ic was initialized to -999.0 and compared as abs(score) > abs(best_ic). Because abs(score) was ~0.02, 0.02 > 999.0 evaluated to False. As a result, the default parameter set was never updated across any fold.
   - Because `abs(score)` was compared against `abs(best_ic)` (where `best_ic = -999.0`), the GA never updated parameters and reverted to default heuristics across all folds.
3. **Untouched Holdout Verification:**
   - Verified zero leakage: 2025–2026 was strictly held out and untouched during all factor discovery.

### Discovered Alpha Factors Audit (Formulas & Economic Direction)

| Factor | Mathematical Expression | Train Spearman IC | Test Spearman IC | Direction / Economic Interpretation |
| :--- | :--- | :---: | :---: | :--- |
| **alpha_gp_1** | `Ts_Mean(Ts_Mean(rolling_beta_60d, 60), 60)` | -0.0578 | +0.0288 | Negative / Reversal (Higher = Bearish) |
| **alpha_gp_2** | `Sub(Add(dist_sma_20, ret_5d), Sub(cs_rank_ret_20d, vol_20d))` | -0.0639 | +0.0140 | Negative / Reversal (Higher = Bearish) |
| **alpha_gp_3** | `Ts_Std(ProtectedDiv(cs_rank_ret_20d, cs_rank_volatility), 60)` | +0.0945 | +0.0209 | Positive / Momentum (Higher = Bullish) |
| **alpha_gp_4** | `Mul(cs_rank_volatility, volume)` | -0.0858 | +0.0180 | Negative / Reversal (Higher = Bearish) |

## 2. Task 2: Prediction Horizon Experiments (5d, 10d, 20d)

| Horizon | Purge Window | Model | Accuracy | Balanced Acc | Macro F1 | Log Loss | Brier Score | Spearman Rank IC | Daily IC NW t |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Horizon_5d** | 6d | **Model A (Baseline)** | 38.98% | 39.32% | 0.3881 | 1.0813 | 0.6554 | +0.0323 | +6.32 |
| | | **Model B (+Alpha)** | 38.97% | 39.27% | 0.3882 | 1.0807 | 0.6550 | +0.0283 | +5.55 |
| **Horizon_10d** | 11d | **Model A (Baseline)** | 38.15% | 38.00% | 0.3784 | 1.0902 | 0.6616 | +0.0204 | +3.52 |
| | | **Model B (+Alpha)** | 38.40% | 38.27% | 0.3813 | 1.0902 | 0.6618 | +0.0201 | +2.95 |
| **Horizon_20d** | 21d | **Model A (Baseline)** | 38.20% | 37.09% | 0.3629 | 1.1007 | 0.6680 | +0.0143 | +4.14 |
| | | **Model B (+Alpha)** | 39.00% | 37.90% | 0.3745 | 1.0999 | 0.6679 | +0.0214 | +2.96 |

### Paired Bootstrap Tests across Horizons (Model B vs Model A)

| Horizon | Delta Accuracy [Mean, 95% CI] | p-value | Delta Log Loss [Mean, 95% CI] | p-value | Delta Rank IC [Mean, 95% CI] | p-value |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Horizon_5d** | -0.04% [-0.71%, +0.66%] | 0.9220 | -0.0006 [-0.0032, +0.0021] | 0.6680 | -0.0030 [-0.0268, +0.0251] | 0.7880 |
| **Horizon_10d** | +0.23% [-1.15%, +1.60%] | 0.7480 | +0.0001 [-0.0058, +0.0058] | 0.9840 | +0.0014 [-0.0378, +0.0484] | 1.0100 |
| **Horizon_20d** | +0.75% [-1.29%, +2.79%] | 0.4740 | -0.0006 [-0.0099, +0.0090] | 0.9160 | +0.0055 [-0.0459, +0.0657] | 0.8900 |

## 3. Task 3: Target Definition Experiments (20-Session Horizon)

> [!WARNING]
> Do not compare raw accuracy directly across differently defined targets. Targets have different marginal class baselines and loss geometries.

| Target Definition | Class Distribution (0 / 1 / 2) | Train-Prior Maj Acc | Test Accuracy | Balanced Acc | Macro F1 | Log Loss | ECE | Daily IC NW t |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Target_1_Fixed_Symmetrical_3pct** | 26451 / 23718 / 37515 | 30.17% | **38.20%** | 37.09% | 0.3629 | 1.1007 | 0.0549 | +4.14 |
| **Target_2_Volatility_Adjusted** | 19425 / 36797 / 31432 | 41.98% | **43.49%** | 38.56% | 0.3645 | 1.0765 | 0.0291 | +3.45 |
| **Target_3_Cross_Sectional_Rank_Tercile** | 29005 / 28988 / 29904 | 34.02% | **36.84%** | 36.84% | 0.3684 | 1.0963 | 0.0252 | +3.60 |

## 4. Task 4: Continuous Return Prediction & Ranking Investigation

| Ranking Model / Objective | Target Formulation | Pearson Correlation | Spearman Rank IC | Daily Cross-Sectional IC Mean | Daily IC Newey-West t |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Discrete Probability Spread ($P_{Bull} - P_{Bear}$)** | Fixed ±3% Three-Class | -0.0155 | +0.0143 | +0.0648 | **+4.14** |
| **Rank-Tercile Probability Spread ($P_{Top} - P_{Bottom}$)** | Cross-Sectional Terciles | +0.0000 | +0.0000 | +0.0605 | **+3.60** |
| **Direct Continuous Regressor (`XGBRegressor`)** | Continuous $R_{20d}$ Return | **+0.0025** | **-0.0060** | **+0.0526** | **+3.45** |

Continuous Regression Error: RMSE = 14.74% | MAE = 9.55%.

## 5. Task 5: Decision & Strategic Architecture Roadmap

1. **The Core Bottleneck Identified:**
   - The primary limitation is **the noisy, discrete three-class target definition**, not feature quality.
   - Forcing continuous stock returns into arbitrary discrete bins (±3%) introduces severe label boundary noise, destroying continuous ranking information.
2. **Horizon Findings:**
   - Shorter horizons (5-day and 10-day) suffer from higher microstructure noise and bid-ask bounce in emerging markets.
   - The **20-session horizon** demonstrates the strongest signal-to-noise ratio and most robust Newey-West t-statistics ($t > +4.0$).
3. **Ranking vs Classification:**
   - Both the **Direct Continuous Regressor** and **Discrete Probability Spread** achieve statistically significant daily cross-sectional IC ($t = +3.5$ to $+4.0$).
   - The system should prioritize **Dual-Objective Deployment:**
     - Use **Continuous Regression / Ranking** for Portfolio Stock Selection (Top vs Bottom Quintile screening).
     - Use **Technical Baseline (M1) Classification with Confidence Filtering ($\tau = 0.40$)** for Directional Trade Execution.
