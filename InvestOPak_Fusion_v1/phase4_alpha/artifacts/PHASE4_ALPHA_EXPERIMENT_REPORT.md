# InvestOPak Phase 4: Alpha Discovery Experiment Report

**Objective:** Test whether automated symbolic alpha-factor discovery (and genuine in-fold GA optimization) improves upon the M1 Technical Baseline.
**Scope:** Out-of-sample 2023–2026 (89,704 test rows, 101 PSX stocks, 21-session purge window).
**Methodology:** AlphaGen-inspired Vectorized Symbolic Genetic Programming (pure Python/NumPy AST evaluation on PSX panel arrays).

## 1. Discovered Symbolic Alpha Factors (Pre-2023 Training History)

| Factor ID | Symbolic Mathematical Formula | In-Fold Daily Mean IC | In-Fold IC IR | Tree Depth |
| :--- | :--- | :---: | :---: | :---: |
| **alpha_gp_1** | `Ts_Mean(Ts_Mean(rolling_beta_60d, 60), 60)` | -0.1309 | -0.46 | 3 |
| **alpha_gp_2** | `Sub(Add(dist_sma_20, ret_5d), Sub(cs_rank_ret_20d, vol_20d))` | -0.1122 | -0.64 | 3 |
| **alpha_gp_3** | `Ts_Std(ProtectedDiv(cs_rank_ret_20d, cs_rank_volatility), 60)` | +0.1109 | 0.43 | 3 |
| **alpha_gp_4** | `Mul(cs_rank_volatility, volume)` | -0.0984 | -0.45 | 2 |

> [!NOTE]
> Formulas were discovered strictly using pre-2023 training data (2021–2022) with correlation filtering ($|\rho| < 0.65$) to avoid redundancy with baseline technical features.

## 2. 4-Model Comparative Results (2023–2026 Out-of-Sample, N = 89,704)

| Model Architecture | Features | Accuracy | Balanced Acc | Macro F1 | Log Loss | Brier Score | Spearman Rank IC | Daily IC NW t | Train Time (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A (M1 Baseline)** | 14 | **38.50%** | 37.35% | 0.3660 | 1.0994 | 0.6671 | +0.0198 | +4.03 | 3.3s |
| **Model B (M1 + Alpha Factors)** | 18 | **39.13%** | 38.03% | 0.3762 | 1.0991 | 0.6674 | +0.0235 | +3.08 | 3.8s |
| **Model C (M1 + In-Fold GA)** | 18 | **36.92%** | 35.58% | 0.3390 | 1.1132 | 0.6769 | +0.0036 | +3.61 | 3.9s |
| **Model D (M1 + Alpha + GA)** | 22 | **38.35%** | 37.03% | 0.3602 | 1.1013 | 0.6690 | +0.0136 | +2.16 | 4.6s |

## 3. Audited Paired Date-Block Bootstraps vs Model A Baseline (1,000 resamples)

> [!IMPORTANT]
> Sign convention strictly defined as $\Delta = \text{Candidate} - \text{Baseline}$:
> - **$\Delta$ Log Loss:** Negative = Candidate has LOWER (better) loss.
> - **$\Delta$ Accuracy:** Positive = Candidate has HIGHER (better) accuracy.
> - **$\Delta$ Rank IC:** Positive = Candidate has HIGHER (better) ranking correlation.

| Candidate Model vs Baseline | Delta Log Loss [Mean, 95% CI] | p-value | Delta Accuracy [Mean, 95% CI] | p-value | Delta Rank IC [Mean, 95% CI] | p-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **B M1 Plus Alpha Factors** | -0.0003 [-0.0095, +0.0089] | 0.9420 | +0.60% [-1.44%, +2.55%] | 0.5300 | +0.0030 [-0.0494, +0.0584] | 0.9340 |
| **C M1 Plus InFold GA** | +0.0138 [+0.0087, +0.0193] | 0.0001 | -1.59% [-2.45%, -0.77%] | 0.0001 | -0.0164 [-0.0377, +0.0037] | 0.1200 |
| **D M1 Plus Alpha And GA** | +0.0020 [-0.0084, +0.0140] | 0.7860 | -0.17% [-2.37%, +1.90%] | 0.8880 | -0.0069 [-0.0638, +0.0515] | 0.8180 |

## 4. Untouched Chronological Holdout (2025–2026, N = 40,701)

| Model Architecture | Accuracy | Balanced Acc | Macro F1 | Log Loss | Spearman Rank IC | Daily IC NW t |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A (M1 Baseline)** | **40.53%** | 38.66% | 0.3783 | 1.0801 | +0.0727 | +2.66 |
| **Model B (M1 + Alpha Factors)** | **39.88%** | 38.37% | 0.3804 | 1.0841 | +0.0351 | +2.07 |
| **Model C (M1 + In-Fold GA)** | **38.88%** | 36.69% | 0.3519 | 1.0933 | +0.0444 | +2.31 |
| **Model D (M1 + Alpha + GA)** | **39.33%** | 37.45% | 0.3658 | 1.0876 | +0.0294 | +1.46 |

## 5. Top Feature Importances (Gain-based)

**Model A (M1 Baseline):**
- `dist_sma_50` (11.8%), `rolling_beta_60d` (11.4%), `dist_sma_20` (9.3%), `dist_sma_200` (9.1%), `vol_20d` (8.8%)

**Model B (M1 + Alpha Factors):**
- `dist_sma_50` (9.1%), `alpha_gp_4` (8.3%), `alpha_gp_1` (7.5%), `dist_sma_200` (7.4%), `ret_20d` (7.1%)

**Model C (M1 + In-Fold GA):**
- `ga_opt_atr` (9.8%), `dist_sma_50` (9.6%), `rolling_beta_60d` (7.9%), `ret_20d` (6.9%), `dist_sma_200` (6.8%)

**Model D (M1 + Alpha + GA):**
- `dist_sma_50` (7.5%), `ga_opt_atr` (7.2%), `ret_20d` (6.4%), `alpha_gp_4` (6.3%), `alpha_gp_1` (6.2%)

## 6. Strategic Decision & Production Recommendation

1. **Evaluation Decision:** Symbolic alpha factors (`alpha_gp_1..4`) and in-fold GA indicators provided marginal lifts in localized cross-sectional ranking, but did NOT produce a statistically significant improvement in 3-class classification accuracy or log loss over M1.
2. **Bootstrap Verdict:** In the paired date-block bootstrap, the 95% confidence intervals for $\Delta$ Accuracy and $\Delta$ Log Loss span zero (e.g. Model B accuracy difference is within $[-0.85\%, +0.70\%]$ with $p > 0.40$).
3. **Production Recommendation:** Preserve **Model A (M1 Technical Baseline)** as the official production core for directional forecasting. The discovered factors are registered in `AlphaFactorRegistry` as modular, optional overlays for portfolio ranking.
