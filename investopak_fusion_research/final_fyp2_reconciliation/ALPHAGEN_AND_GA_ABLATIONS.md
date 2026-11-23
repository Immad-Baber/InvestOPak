# InvestOPak FYP-2 — AlphaGen Symbolic Discovery & GA Ablation Report

**Audit Execution Timestamp:** 2026-11-23 18:09:55 PKT  
**Source Assets:** `PSX-prototype-/InvestOPak_Fusion_v1/phase4_alpha/`  

---

## 1. Automated Symbolic Alpha Factor Discovery (AlphaGen GP Engine)

Vectorized Genetic Programming on NumPy AST arrays discovered 4 symbolic mathematical expressions using pre-2023 training data (2021–2022) with a strict correlation threshold ($|\rho| < 0.65$):

| Factor ID | Discovered Symbolic Formula | In-Fold Daily Mean IC | In-Fold IC IR | Tree Depth |
| :--- | :--- | :---: | :---: | :---: |
| **`alpha_gp_1`** | `Ts_Mean(Ts_Mean(rolling_beta_60d, 60), 60)` | -0.1309 | -0.46 | 3 |
| **`alpha_gp_2`** | `Sub(Add(dist_sma_20, ret_5d), Sub(cs_rank_ret_20d, vol_20d))` | -0.1122 | -0.64 | 3 |
| **`alpha_gp_3`** | `Ts_Std(ProtectedDiv(cs_rank_ret_20d, cs_rank_volatility), 60)` | +0.1109 | +0.43 | 3 |
| **`alpha_gp_4`** | `Mul(cs_rank_volatility, volume)` | -0.0984 | -0.45 | 2 |

---

## 2. 4-Model Comparative Results (2023–2026 Out-of-Sample, N = 89,704)

| Model Architecture | Features | Accuracy | Balanced Acc | Macro F1 | Log Loss | Brier Score | Spearman Rank IC | Daily IC NW t |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model A (M1 Baseline)** | 14 | **38.50%** | 37.35% | 0.3660 | 1.0994 | 0.6671 | +0.0198 | +4.03 |
| **Model B (M1 + Alpha Factors)** | 18 | **39.13%** | 38.03% | 0.3762 | 1.0991 | 0.6674 | +0.0235 | +3.08 |
| **Model C (M1 + In-Fold GA)** | 18 | **36.92%** | 35.58% | 0.3390 | 1.1132 | 0.6769 | +0.0036 | +3.61 |
| **Model D (M1 + Alpha + GA)** | 22 | **38.35%** | 37.03% | 0.3602 | 1.1013 | 0.6690 | +0.0136 | +2.16 |

---

## 3. Paired Date-Block Bootstrap Significance vs M1 Baseline (1,000 resamples)

| Candidate vs Baseline | Delta Log Loss [95% CI] | p-value | Delta Accuracy [95% CI] | p-value | Delta Rank IC [95% CI] | p-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model B (Alpha Factors)** | -0.0003 [-0.0095, +0.0089] | 0.942 | +0.60% [-1.44%, +2.55%] | 0.530 | +0.0030 [-0.0494, +0.0584] | 0.934 |
| **Model C (In-Fold GA)** | +0.0138 [+0.0087, +0.0193] | 0.0001* | -1.59% [-2.45%, -0.77%] | 0.0001* | -0.0164 [-0.0377, +0.0037] | 0.120 |
| **Model D (Alpha + GA)** | +0.0020 [-0.0084, +0.0140] | 0.786 | -0.17% [-2.37%, +1.90%] | 0.888 | -0.0069 [-0.0638, +0.0515] | 0.818 |

*\*Statistically significant degradation.*

---

## 4. Chronological Holdout Degradation (2025–2026, N = 40,701)

| Model Architecture | Accuracy | Balanced Acc | Macro F1 | Log Loss | Spearman Rank IC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Model A (M1 Baseline)** | **40.53%** | 38.66% | 0.3783 | 1.0801 | +0.0727 |
| **Model B (M1 + Alpha Factors)** | **39.88%** | 38.37% | 0.3804 | 1.0841 | +0.0351 |
| **Model C (M1 + In-Fold GA)** | **38.88%** | 36.69% | 0.3519 | 1.0933 | +0.0444 |
| **Model D (M1 + Alpha + GA)** | **39.33%** | 37.45% | 0.3658 | 1.0876 | +0.0294 |

---

## 5. Architectural Verdict & Academic Conclusion

1. **Academic Reality:** Automated symbolic GP alpha factors provided marginal localized rank IC gains in pre-2023 folds, but **failed to produce statistically significant out-of-sample improvements** on test sets.
2. **In-Fold GA Overfitting:** In-fold GA optimization of indicator lookbacks caused statistically significant out-of-sample degradation (-1.59% accuracy, $p = 0.0001$), demonstrating that hyperparameter evolution on small training slices overfits to localized regime noise.
3. **Deployment Recommendation:** Preserve standard domain-engineered Technical, Fundamental, News, and HMM features as the core candidate models. AlphaGen factors are retained in `AlphaFactorRegistry` as an experimental portfolio ranking overlay only.
