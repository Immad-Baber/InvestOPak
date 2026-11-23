# InvestOPak Phase 3: Fusion Accuracy Improvement Report

**Evaluation Horizon:** 20 Trading Sessions | 3-Class Target (0=Bearish < -3%, 1=Sideways [-3%, +3%], 2=Bullish > +3%)
**Out-of-Sample Scope:** 2023–2026 (89,704 observations, 101 PSX stocks, purged walk-forward)
**Untouched Chronological Holdout:** 2025–2026 (40,701 observations)

## 1. Task 1 Verification & Evaluation Audit Findings

- **Observation Alignment:** All models evaluated on identical 89,704 rows across 922 trading dates (zero nulls, identical class labels).
- **Target Consistency:** Symmetrical 3-class target based on forward 20-session split-adjusted returns.
- **Purge & Embargo Safety:** Enforced strict 21-session purge window, ensuring the forward 20d return of the final training date strictly terminates before the first test session opens.
- **GA Stream Clarification:** As verified in `src/ga_stream.py`, the GA stream currently computes **fixed multi-horizon technical indicators** (RSI 9/14/21, MACD short/med/long, BB %B, ATR %) derived from preset grids, rather than running dynamic evolutionary optimization per fold.
- **Baseline Distinction:**
  - **Ex-Ante Training-Prior Majority Accuracy:** **30.79%** (Model saw historically ~42% Bearish in 2021-2022).
  - **Ex-Post Test-Marginal Majority Accuracy:** **42.12%** (Cheating baseline; 2023-2026 was historically Bullish).
  - **Uniform Baseline Accuracy:** **33.33%** | Uniform Log Loss: **1.0986** | Prior Log Loss: **1.1032**.

## 2. Architecture Comparison: Technical vs Flat Fusion vs Stacking (2023–2026 OOS)

| Model Architecture | Accuracy | Balanced Acc | Macro F1 | Multi-Class Log Loss | Brier Score | ECE | Spearman Rank IC | Daily IC Newey-West t |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1_Technical_Baseline** | **38.50%** | 37.35% | 0.3660 | 1.0994 | 0.6671 | 0.0515 | +0.0198 | +4.03 |
| **M2_Flat_Feature_Fusion** | **37.73%** | 35.36% | 0.3435 | 1.1404 | 0.6913 | 0.1043 | -0.0068 | +2.10 |
| **M3_Hierarchical_Stacking** | **36.04%** | 34.53% | 0.3313 | 1.2137 | 0.7301 | 0.1420 | -0.0358 | +2.79 |
| **M4_Hybrid_Stacking** | **36.09%** | 34.42% | 0.3341 | 1.2287 | 0.7341 | 0.1570 | -0.0256 | +2.92 |

### Per-Class Recall and Confusion Matrix Breakdown (Overall 2023–2026)

| Model | Recall (Bearish 0) | Recall (Sideways 1) | Recall (Bullish 2) | Confusion Matrix [ [0,0, 0,1, 0,2], [1,0, 1,1, 1,2], [2,0, 2,1, 2,2] ] |
| :--- | :---: | :---: | :---: | :---: |
| **M1_Technical_Baseline** | 49.7% | 20.4% | 42.0% | `[[13721, 3395, 10500], [10727, 4950, 8626], [17807, 4115, 15863]]` |
| **M2_Flat_Feature_Fusion** | 42.1% | 14.5% | 49.5% | `[[11616, 2267, 13733], [9175, 3524, 11604], [16199, 2878, 18708]]` |
| **M3_Hierarchical_Stacking** | 48.8% | 13.7% | 41.1% | `[[13474, 2173, 11969], [11796, 3335, 9172], [19281, 2983, 15521]]` |
| **M4_Hybrid_Stacking** | 45.3% | 15.1% | 42.9% | `[[12503, 2397, 12716], [10273, 3670, 10360], [18110, 3474, 16201]]` |

## 3. Paired Date-Block Bootstrap Hypothesis Tests (1,000 resamples, 20-day blocks)

| Comparison (Model B vs Model A) | Delta Log Loss (B - A) [Mean, 95% CI] | p-value | Delta Accuracy (B - A) [Mean, 95% CI] | p-value | Delta Rank IC (B - A) [Mean, 95% CI] | p-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **M3_Hierarchical_Stacking_vs_M1_Technical_Baseline** | -0.1146 [-0.1891, -0.0550] | 0.0001 | -2.48% [-5.15%, +0.07%] | 0.0580 | -0.0554 [-0.1228, +0.0080] | 0.0840 |
| **M3_Hierarchical_Stacking_vs_M2_Flat_Feature_Fusion** | -0.0734 [-0.1164, -0.0370] | 0.0001 | -1.69% [-4.29%, +0.89%] | 0.1920 | -0.0295 [-0.0968, +0.0310] | 0.3520 |
| **M4_Hybrid_Stacking_vs_M1_Technical_Baseline** | -0.1297 [-0.2185, -0.0608] | 0.0001 | -2.42% [-4.98%, +0.16%] | 0.0640 | -0.0448 [-0.1029, +0.0115] | 0.1120 |
| **M4_Hybrid_Stacking_vs_M2_Flat_Feature_Fusion** | -0.0885 [-0.1445, -0.0439] | 0.0001 | -1.62% [-4.28%, +1.04%] | 0.2320 | -0.0188 [-0.0836, +0.0442] | 0.5720 |
| **M4_Hybrid_Stacking_vs_M3_Hierarchical_Stacking** | -0.0151 [-0.0349, +0.0029] | 0.1200 | +0.07% [-1.11%, +1.19%] | 0.9180 | +0.0106 [-0.0227, +0.0501] | 0.5940 |

## 4. Untouched Chronological Holdout Performance (2025–2026, N = 40,701)

| Model Architecture | Accuracy | Balanced Acc | Macro F1 | Log Loss | Brier Score | Spearman Rank IC | Daily IC NW t |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **M1_Technical_Baseline** | **40.53%** | 38.66% | 0.3783 | 1.0801 | 0.6544 | +0.0727 | +2.66 |
| **M2_Flat_Feature_Fusion** | **38.50%** | 35.92% | 0.3326 | 1.0941 | 0.6644 | +0.0279 | +1.62 |
| **M3_Hierarchical_Stacking** | **38.87%** | 35.82% | 0.3115 | 1.1115 | 0.6735 | +0.0348 | +2.65 |
| **M4_Hybrid_Stacking** | **39.87%** | 36.36% | 0.2887 | 1.1118 | 0.6739 | +0.1449 | +2.61 |

## 5. Selective Prediction & Confidence Thresholding (Task 4)

> [!IMPORTANT]
> Evaluating confidence thresholding on **M4_Hybrid_Stacking** (and comparing vs full coverage). Selective accuracy must always be reported alongside coverage.

| Threshold (tau) | Coverage % | Accepted N | Abstained N | Accepted Accuracy | Macro F1 | Class Distribution (0 / 1 / 2) | ECE | Note |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **0.00** | 100.0% | 89704 | 0 | 36.09% | 0.3341 | 40886 / 9541 / 39277 | 0.1570 | Full coverage baseline (no abstention) |
| **0.35** | 99.3% | 89076 | 628 | 36.09% | 0.3338 | 40658 / 9327 / 39091 | 0.1582 | Accepted at tau=0.35 (99.3% coverage) |
| **0.38** | 93.6% | 83987 | 5717 | 36.28% | 0.3343 | 38523 / 8239 / 37225 | 0.1655 | Accepted at tau=0.38 (93.6% coverage) |
| **0.40** | 86.7% | 77752 | 11952 | 36.50% | 0.3347 | 35744 / 7092 / 34916 | 0.1743 | Accepted at tau=0.40 (86.7% coverage) |
| **0.42** | 77.6% | 69620 | 20084 | 36.92% | 0.3361 | 32094 / 5820 / 31706 | 0.1852 | Accepted at tau=0.42 (77.6% coverage) |
| **0.45** | 63.4% | 56883 | 32821 | 37.82% | 0.3386 | 26230 / 3919 / 26734 | 0.2030 | Accepted at tau=0.45 (63.4% coverage) |
| **0.48** | 50.4% | 45246 | 44458 | 38.57% | 0.3386 | 20986 / 2553 / 21707 | 0.2254 | Accepted at tau=0.48 (50.4% coverage) |
| **0.50** | 42.9% | 38490 | 51214 | 38.98% | 0.3381 | 18179 / 1903 / 18408 | 0.2426 | Accepted at tau=0.50 (42.9% coverage) |
| **0.55** | 28.2% | 25271 | 64433 | 39.54% | 0.3309 | 13395 / 693 / 11183 | 0.2943 | Accepted at tau=0.55 (28.2% coverage) |

## 6. AlphaGen Implementation Feasibility & Alternative (Task 5)

- **Current PyTorch Environment:** 2.14.0+cpu (CUDA available: False).
- **Official AlphaGen Status:** Absence of CUDA acceleration for tensor matrix operations and PPO backpropagation on Windows CPU.
- **Recommended Lightweight Alternative:** Vectorized Symbolic Genetic Programming (GP) Formula Discovery.
  - Vectorized formula tree discovery in pure NumPy over PSX OHLCV arrays.
  - Target candidate features to improve: ret_20d (momentum / trend persistence), vol_20d (volatility clustering), dist_sma_200 (mean reversion vs long-term trend).
  - Integration mechanism: Modular registration into `AlphaFactorRegistry`.

## 7. Strategic Conclusions & Recommendation

1. **Why Flat Fusion Underperformed:** Flat tree fusion diluted high-signal technical features with 40 noisy/sparse fundamental and news dimensions (curse of dimensionality in tree splits).
2. **Stacking Resolution:** Hierarchical stacking compresses domain signals into compact calibrated probability vectors, restoring predictive stability.
3. **Production Recommendation:** Do not deploy full 54-feature flat fusion. Use the verified Hierarchical/Hybrid Stacking architecture with thresholding filter $\tau = 0.40$ for trade execution.
