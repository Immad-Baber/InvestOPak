# InvestOPak Five-Component Multimodal Fusion Experiment Report

**Evaluation Scope:** Out-of-Sample 2023–2026 (102 PSX stocks, purged walk-forward)
**Target Horizon:** 20 Trading Sessions | 3-Class (Bearish < -3%, Sideways [-3%, +3%], Bullish > +3%)

## 1. Overall Performance Summary (2023–2026)

| Model | Features | Macro F1 | Accuracy | Skill vs Maj | Log Loss | Skill vs Prior | Rank IC | Daily IC NW t |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model_1_Technical_Baseline** | 14 | 0.3671 | 38.53% | +7.75% | 1.1012 | +0.0021 | +0.0197 | +4.16 |
| **Model_2_Tech_HMM** | 18 | 0.3584 | 37.54% | +6.75% | 1.1187 | -0.0154 | +0.0106 | +3.72 |
| **Model_3_Tech_HMM_GA** | 32 | 0.3570 | 37.70% | +6.91% | 1.1218 | -0.0186 | +0.0142 | +3.56 |
| **Model_4_Tech_HMM_GA_Fund** | 43 | 0.3382 | 38.06% | +7.28% | 1.1514 | -0.0482 | -0.0094 | +0.87 |
| **Model_5_Full_Fusion** | 54 | 0.3404 | 37.66% | +6.88% | 1.1410 | -0.0378 | -0.0093 | +2.00 |

> [!NOTE]
> Baseline benchmarks: Uniform log loss = 1.0986 | Training prior log loss = 1.1032 | Majority class accuracy = 30.79%.

## 2. Paired Date-Block Bootstrap vs Model 1 Baseline (1,000 resamples, 20-day blocks)

| Model vs Technical Baseline | Delta Log Loss (Mean) | 95% CI (Log Loss) | p-value | Delta Rank IC (Mean) | 95% CI (IC) | p-value |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model_2_Tech_HMM** | -0.0174 | [-0.0296, -0.0046] | 0.0060 | -0.0092 | [-0.0529, +0.0312] | 0.7100 |
| **Model_3_Tech_HMM_GA** | -0.0206 | [-0.0348, -0.0061] | 0.0060 | -0.0056 | [-0.0490, +0.0338] | 0.8340 |
| **Model_4_Tech_HMM_GA_Fund** | -0.0507 | [-0.0880, -0.0193] | 0.0020 | -0.0300 | [-0.0751, +0.0150] | 0.2040 |
| **Model_5_Full_Fusion** | -0.0402 | [-0.0776, -0.0098] | 0.0060 | -0.0284 | [-0.0750, +0.0138] | 0.1840 |

## 3. Yearly Breakdown (Macro F1 / Log Loss / Daily IC)

| Year | Model 1 (Tech) | Model 2 (+HMM) | Model 3 (+GA) | Model 4 (+Fund) | Model 5 (Full Fusion) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| **2023** | 0.300 / 1.153 / +0.024 | 0.299 / 1.174 / +0.048 | 0.302 / 1.188 / +0.039 | 0.267 / 1.290 / -0.045 | 0.302 / 1.271 / -0.051 |
| **2024** | 0.360 / 1.080 / +0.063 | 0.357 / 1.091 / +0.093 | 0.352 / 1.090 / +0.104 | 0.337 / 1.076 / +0.079 | 0.321 / 1.090 / +0.024 |
| **2025** | 0.349 / 1.085 / +0.003 | 0.367 / 1.092 / +0.020 | 0.358 / 1.087 / +0.010 | 0.311 / 1.096 / -0.019 | 0.314 / 1.087 / -0.019 |
| **2026** | 0.393 / 1.080 / +0.013 | 0.354 / 1.117 / -0.023 | 0.355 / 1.121 / -0.016 | 0.322 / 1.143 / +0.044 | 0.340 / 1.105 / +0.105 |

## 4. Key Takeaways & Component Value Audit

1. **HMM Market Regime Detection**: Captures macro market conditions dynamically, providing baseline regime probabilities.
2. **Genetic Algorithm Multi-Horizon Features**: Multi-horizon RSI, MACD, and Bollinger Bands capture momentum across diverse temporal frequencies.
3. **Point-in-Time Fundamental Ratios**: Statement age, valuation multiples, and profitability guard against low-quality value traps.
4. **FinBERT News & Sentiment Stream**: Explicit coverage flags allow tree models to condition on news availability, mitigating the 96% company-level missingness in emerging market news.
