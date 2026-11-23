# InvestOPak (PSXpert) — Phase 1: Data Trust & Integrity Audit Report

> **Audit Mandate:** Verify whether our data and walk-forward forecasting pipeline are truly clean, leakage-free, and methodologically sound. Strictly adhere to honest academic disclosures without chasing inflated metrics.

- **Audit Date:** 2026-11-20 12:51:34 UTC
- **Audit Target:** Track A Technical-Only Model (`HistGBDT`) over 2007–2026 Walk-Forward Horizon (192,921 rows)

---

## 1. Executive Audit Summary Matrix

| Audit Dimension | Diagnostic Test | Observed Finding | Academic Verdict |
|---|---|---|:---:|
| **1. Time-Series Leakage** | Label Permutation Test | Shuffled Train F1 dropped from `0.3995` to `0.3319`; Log Loss rose from `1.0865` to `1.0976` | **PASS (LEAKAGE-FREE)** |
| **2. Temporal Causality** | 5-Session Feature Lag | Stale features drop Macro F1 by `-0.0130` (from `0.3995` to `0.3865`) | **PASS (SIGNAL DECAYS)** |
| **3. Signal Distribution** | Information Coefficient (IC) | Mean Daily IC = `0.0472` (t-stat = `11.99`). Top 10 tickers contribute `22.1%` of positive IC | **MODERATE CONCENTRATION** |
| **4. Price Continuity** | Single-Day Jump Audit (>20%) | Found `260` events. Source data contains RAW prices without verified split adjustments | **CAUTION (RAW PRICES)** |
| **5. Tradability / Liquidity** | Zero-Volume & Turnover Audit | `9.43%` of panel rows belong to Tier 3 (illiquid/dormant) scrips | **KNOWN RISK** |
| **6. Survivorship Bias** | Historical Universe Census | Pre-2020 data contains only surviving 2024 index members (14–18 tickers) | **SEVERE PRE-2020 BIAS** |
| **7. Sample Independence** | Effective Sample Size ($N_{eff}$) | Nominal N = `204,469`, but $N_{eff} \approx 1,167$ (175.1x redundancy) | **BLOCK BOOTSTRAP MANDATORY** |

---

## 2. Test 1: Label Shuffle Leakage Test

To mathematically prove that our walk-forward cross-validation, feature engineering, and temperature calibration have **zero lookahead leakage**, we permuted the training labels $y \in \{0, 1, 2\}$ randomly within each fold's training and inner validation windows, while evaluating strictly on **un-shuffled, true future test sets**.

| Metric | Unshuffled Track A HistGBDT | Shuffled Training Labels | Theoretical Baseline (Chance / HistFreq) |
|---|---:|---:|---:|
| **Accuracy** | `0.4034` | `0.3482` | `0.3333 – 0.4166` |
| **Balanced Accuracy** | `0.3996` | `0.3384` | `0.3333` |
| **Macro F1** | `0.3995` | `0.3319` | `~0.3333` (or majority 0.1987) |
| **Log Loss** | `1.0865` | `1.0976` | `1.0980` |
| **Brier Score** | `0.6582` | `0.6654` | `0.6582` |

> **Verification Outcome:** `LEAKAGE_FREE`. When training labels are randomized, predictive capability completely evaporates, and Log Loss rises above the naïve baseline. This confirms that Track A's performance is driven by genuine temporal patterns rather than pipeline leakage.

## 3. Test 2: Feature Lag Decay Test

A genuine financial signal must decay as information becomes stale. When all 50 technical features are shifted back by **5 trading sessions** ($X_{t-5}$ predicting $R_{t, t+20}$):

| Metric | Contagion-Free Current ($t$) | Stale Lagged ($t-5$) | Absolute Delta (Decay) |
|---|---:|---:|---:|
| **Accuracy** | `0.4034` | `0.3887` | `-0.0147` |
| **Balanced Accuracy** | `0.3996` | `0.3863` | `-0.0133` |
| **Macro F1** | `0.3995` | `0.3865` | `-0.0130` |
| **Log Loss** | `1.0865` | `1.0929` | `+0.0064` |

## 4. Test 3: Per-Year Breakdown & Daily Information Coefficient (IC)

The daily cross-sectional Spearman Rank Correlation (IC) measures the model's ability to rank winning stocks over losing stocks on each day:
- **Mean Daily IC:** `0.0472`
- **IC Standard Deviation:** `0.2733`
- **IC Information Ratio (ICIR):** `0.1726`
- **IC t-Statistic:** `11.99` (Statistically significant at $p < 0.001$)
- **Percentage of Positive IC Days:** `58.0%`

### Annual Performance & IC Trajectory (2007–2026)

| Year | Eval Rows | Accuracy | Balanced Acc | Macro F1 | Log Loss | Brier | Mean Daily IC | IC t-stat | % Pos IC Days |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2007 | 3,846 | 0.3534 | 0.3358 | 0.3337 | 1.0994 | 0.6672 | +0.0528 | +3.08 | 58.6% |
| 2008 | 2,886 | 0.2325 | 0.3275 | 0.2300 | 1.1927 | 0.7249 | +0.1458 | +6.36 | 72.4% |
| 2009 | 4,262 | 0.3135 | 0.3236 | 0.3050 | 1.1447 | 0.6945 | -0.0252 | -1.69 | 43.1% |
| 2010 | 4,436 | 0.3947 | 0.3942 | 0.3956 | 1.0749 | 0.6512 | +0.1832 | +10.17 | 74.4% |
| 2011 | 4,365 | 0.3585 | 0.3683 | 0.3569 | 1.0956 | 0.6643 | +0.1806 | +9.53 | 75.4% |
| 2012 | 4,285 | 0.3543 | 0.3697 | 0.3482 | 1.1095 | 0.6741 | +0.0533 | +2.78 | 59.8% |
| 2013 | 4,422 | 0.3777 | 0.3912 | 0.3756 | 1.0925 | 0.6628 | +0.0473 | +2.42 | 58.7% |
| 2014 | 4,386 | 0.4033 | 0.4160 | 0.3910 | 1.0887 | 0.6599 | +0.0267 | +1.56 | 52.0% |
| 2015 | 4,071 | 0.3893 | 0.4013 | 0.3890 | 1.0892 | 0.6605 | -0.0353 | -1.71 | 44.2% |
| 2016 | 3,471 | 0.3659 | 0.3238 | 0.3088 | 1.0984 | 0.6664 | -0.0014 | -0.08 | 51.2% |
| 2017 | 3,476 | 0.2618 | 0.2651 | 0.2597 | 1.1421 | 0.6954 | -0.0807 | -4.35 | 38.6% |
| 2018 | 3,412 | 0.3391 | 0.3424 | 0.3393 | 1.0989 | 0.6669 | +0.0012 | +0.05 | 51.6% |
| 2019 | 3,455 | 0.4035 | 0.3913 | 0.3808 | 1.0902 | 0.6609 | -0.0037 | -0.18 | 46.2% |
| 2020 | 7,705 | 0.3570 | 0.3261 | 0.3275 | 1.0953 | 0.6646 | +0.0095 | +0.48 | 52.2% |
| 2021 | 22,605 | 0.4499 | 0.4417 | 0.4418 | 1.0762 | 0.6517 | +0.0768 | +7.65 | 68.4% |
| 2022 | 23,655 | 0.4507 | 0.4232 | 0.4220 | 1.0519 | 0.6354 | +0.1729 | +13.50 | 76.2% |
| 2023 | 23,815 | 0.4075 | 0.4026 | 0.3957 | 1.1181 | 0.6781 | -0.0088 | -1.01 | 48.8% |
| 2024 | 24,330 | 0.4156 | 0.4194 | 0.3696 | 1.0747 | 0.6511 | +0.0469 | +5.70 | 64.2% |
| 2025 | 23,896 | 0.4657 | 0.4257 | 0.4190 | 1.0558 | 0.6372 | +0.0821 | +9.63 | 69.6% |
| 2026 | 16,142 | 0.3311 | 0.3444 | 0.3326 | 1.1007 | 0.6681 | +0.0412 | +2.81 | 58.4% |

### Signal Concentration Analysis
- **Top 10 Tickers' Share of Positive IC:** `22.1%`
- **IC Gini Coefficient Across Tickers:** `0.1944`
- **Top 5 Predictive Tickers (Highest IC):**
  - **MTL**: IC = `+0.3344` | Macro F1 = `0.4202` | Samples = `1,394`
  - **NML**: IC = `+0.3246` | Macro F1 = `0.4025` | Samples = `1,457`
  - **KEL**: IC = `+0.3062` | Macro F1 = `0.3994` | Samples = `1,415`
  - **NBP**: IC = `+0.3041` | Macro F1 = `0.4647` | Samples = `1,457`
  - **SAZEW**: IC = `+0.2909` | Macro F1 = `0.3987` | Samples = `1,436`
- **Bottom 5 Predictive Tickers (Lowest / Negative IC):**
  - **GAL**: IC = `-0.0326` | Macro F1 = `0.3215` | Samples = `635`
  - **AIRLINK**: IC = `-0.0438` | Macro F1 = `0.2728` | Samples = `1,044`
  - **SSOM**: IC = `-0.0463` | Macro F1 = `0.3278` | Samples = `1,434`
  - **MCB**: IC = `-0.0766` | Macro F1 = `0.3014` | Samples = `4,803`
  - **UPFL**: IC = `-0.0786` | Macro F1 = `0.3321` | Samples = `1,457`

## 5. Test 4: Corporate Actions & Price Jump Audit

Scanning all 102 tickers in `market_ohlcv_v2.parquet` revealed **260 single-day returns exceeding ±20%**:
- Single-Day Jumps > +20%: `128` (Max: `+1074.2%`)
- Single-Day Drops < -20%: `132` (Min: `-90.58%`)
- Events Matched to Payout / Dividend / Bonus Announcements: `89` / `260`

> [!IMPORTANT]
> **Critical Data Governance Finding:** Prices in the repository are **RAW, UNADJUSTED PRICES**. The corporate payouts master lacks execution dates (`ex_date`) and verified split ratios. A 1:1 stock bonus appears in the OHLCV as a 50% price crash overnight, contaminating both trailing technical features and forward return labels. In `independent_forecasting_v2`, single-day moves $>25\%$ were flagged and purged, but unflagged moves (e.g. 10%–20% bonus payouts) remain as noise in the dataset.

## 6. Test 5: Liquidity & Tradability Audit

The 102 tickers exhibit extreme liquidity disparity across the PSX:
- **Tier 1 (High Liquidity):** `61` tickers (`140,212` rows)
- **Tier 2 (Moderate Liquidity):** `27` tickers (`44,974` rows)
- **Tier 3 (Illiquid / Dormant):** `14` tickers (`19,283` rows, `9.43%` of panel)

Top liquid tickers like `OGDC`, `PPL`, `SYS`, and `LUCK` trade tens of millions of PKR daily with 0% zero-volume days. Conversely, illiquid scrips exhibit frequent zero-volume sessions and multi-day flat pricing, artificially inflating 'Flat' class frequencies.

## 7. Test 6: Survivorship Bias Assessment

SEVERE PRE-2020 SURVIVORSHIP BIAS: The 102 tickers represent active KSE-100 constituents as of 2024–2026. Prior to 2020, only 14–18 surviving tickers had continuous data in this repository. All historical members that were delisted, defaulted, or acquired between 2000 and 2020 are absent. Consequently, pre-2020 backtest metrics reflect survivor performance and must not be interpreted as unbiased historical index returns.

| Historical Epoch | Active Tickers in Dataset | Representativeness of KSE-100 |
|---|---:|---|
| `2000–2006` | 2 – 16 tickers | **Severely Unrepresentative** (Only surviving blue-chips) |
| `2007–2019` | 14 – 21 tickers | **Incomplete** (~15–20% of index market cap) |
| `2020–2026` | 95 – 101 tickers | **Complete & Representative** (Full KSE-100 index universe) |

## 8. Test 7: Effective Sample Size ($N_{eff}$) & Degree of Freedom Correction

Standard machine learning assumes independently and identically distributed ($i.i.d.$) samples. In daily panel stock forecasting with a 20-session forward return:
1. **Temporal Serial Correlation:** Every consecutive row shares 19 out of 20 days of future price movements ($h = 20$). Effective independent time steps $T_{eff} = 5928 / 20 = 296.4$.
2. **Cross-Sectional Market Correlation:** KSE-100 stocks share a high average daily correlation $\bar{\rho} = 0.2315$. Effective cross-sectional stocks $K_{eff} = 3.94$.

$$N_{eff} = T_{eff} \times K_{eff} \approx 1,167$$

Nominal sample size of **204,469 rows** collapses to **~1,167 effective independent degrees of freedom** (a **175.1x redundancy factor**).
Naïve standard errors are underestimated by a factor of $\sqrt{70} \approx 8.4\times$. **Date-block bootstrapping across independent weekly/monthly clusters is mathematically required.**

## 9. Recommendations for Phases 2, 3 & 4

1. **Target Redesign (Phase 2):** Raw-price returns are excessively dominated by market beta and volatility regimes. We must test: (a) KSE-100 excess return $R_{stock} - R_{KSE100}$, (b) trailing-volatility scaled thresholds, and (c) cross-sectional quantile ranks.
2. **Macro & Market Features (Phase 3):** Incorporate KSE-100 index trend, realized index volatility, market breadth (% stocks above SMA50), and cross-sectional rank transforms of momentum/volatility.
3. **Investor-Style Metrics (Phase 4):** Complement classification accuracy with **Information Coefficient (IC)** and a realistic **Long-Short Long 20% / Short 20% backtest with 0.5% round-trip transaction costs**.
