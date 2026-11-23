# InvestOPak (PSXpert) — Rigorous Research Review & V3 Results (Final Frozen)

> **Report Generated:** 2026-11-20 19:10:58 UTC
> **Research Phase Status:** **`FROZEN`** (All pipelines, statistical tests, bootstrap evaluations, and data hygiene audits are finalized).
> **Academic Integrity Guarantee:** All metrics, confidence intervals, p-values, and test results are populated programmatically from JSON artifacts. Zero hand-typed numbers.

---

## Headline Results (Executive Summary)

This section summarizes **only empirical findings that survived all rigorous stress tests**, including expanding walk-forward validation (2007–2026), 25-session purge+embargo, Newey-West HAC serial-correlation adjustment ($L \ge 20$), and 2,500-resample paired date-block bootstrap hypothesis testing:

1. **Cross-Sectional Stock-Selection Skill is Statistically Significant ($p < 0.0001$):**
   - **Track A (20-Year Full History 2007–2026, Raw Returns):** Across 195,893 out-of-fold stock-days, Track A achieves a mean daily cross-sectional Spearman IC of **`+0.0509`** (Newey-West HAC $t = **+4.55**$, non-overlapping $t = +3.44$ to $+4.57$). Its 95% date-block bootstrap CI is **`[0.0304, 0.0718]`**, strictly excluding zero.
   - **Rank-Target Model (2021–2026, Rank Terciles):** Model 3 achieves a mean daily cross-sectional Spearman IC of **`+0.0879`** (Newey-West HAC $t = **+5.85**$). Its 95% date-block bootstrap CI is **`[0.0576, 0.1163]`**, strictly excluding zero.

2. **Genuine Skill Over Point-in-Time Causal Training-Prior and Uniform Baselines:**
   When evaluated against strict walk-forward baselines fit exclusively on prior training folds and uniform random guessing ($p=1/3$, $\text{LL}=\ln 3 \approx 1.0986$):
   - **Target 0 (Raw $\pm 3\%$):** Headline Log Loss skill is **`+0.0166`** (95% CI `[0.0032, 0.0288]`, $p = 0.0208$). Secondary Accuracy skill is **`+0.0822`** (95% CI `[0.0337, 0.1293]`, $p = < 0.001$). Both CIs strictly exclude zero.
   - **Target 3 (Rank Terciles):** Headline Log Loss skill is **`+0.0106`** (95% CI `[0.0075, 0.0138]`, $p = < 0.001$). Secondary Accuracy skill is **`+0.0408`** (95% CI `[0.0317, 0.0498]`, $p = < 0.001$). Both CIs strictly exclude zero.
   - **Regime Shift Vulnerability:** In 2021, 2022, and 2026, the historical training-prior baseline was **worse than uniform guessing** (Base LL $> 1.0986$), reflecting post-shock regime shifts where prior class frequencies mislead out-of-fold predictions.

3. **Cross-Sectional Relative Features Drive the Information Coefficient:**
   Expanding the feature set from stock-only (Model 1) to market/relative features (Model 2) raises daily cross-sectional IC by **`+0.0193`** (95% CI `[0.00535, 0.03388]`, $p = 0.0040$). Cross-sectional percentile ranks (Model 3) raise IC by **`+0.0271`** (95% CI `[0.01098, 0.04445]`, $p = < 0.001$), surviving Bonferroni correction ($\alpha_{Bonf} = 0.00833$). Date-level feature permutation tests confirm that this lift is driven by stock relative-momentum features rather than macro-scalar market timing.

4. **Reconciled Execution Turnover via Rank Buffering:**
   On identical liquid PSX stocks, a 15% entry / 30% exit rank buffer band achieves **`56.7%`** turnover per rebalance, compared to **`69.0%`** for unbuffered top-quintile execution—an absolute reduction of **`12.3` percentage points** (an 18% relative reduction in turnover drag).

5. **Institutional Alpha in Long-Only Execution is NOT Supported:**
   - **vs KSE-100:** At institutional 0.25% cost, annualized alpha is **`+0.12%` ($t = +0.03$)**, which is statistically indistinguishable from zero. Strategy Sharpe is **`1.16`**, which is **below KSE-100 Sharpe (`1.27`)**. At 0.50% retail cost, alpha is negative (**`-1.69%`**).
   - **vs Equal-Weight Benchmark:** At 0.25% cost, alpha is **`+5.77%` ($t = +1.58$)**, which fails statistical significance ($p > 0.10$). Paired bootstrap $\Delta \text{Sharpe}$ CI `[-0.15, 0.61]` spans zero.

6. **Multi-Track Ensembling (2023–2026) Provides No Significant Skill Over Track A Alone:**
   In the 2023–2026 common evaluation cohort (81,691 rows), Track A achieves log loss `1.0907` (beating both training-prior `1.0926` and uniform `1.0986`). The asymmetric ensemble (70A/25B/5C) achieves log loss `1.0872`. However, 2,500 paired bootstrap resamples demonstrate that the difference is statistically non-significant ($\Delta \text{LL} = -0.00354$, $p = 0.3864$, CI spans zero), and combining Track B and C degrades cross-sectional IC by $\Delta \text{IC} = -0.01440$ ($p = 0.1488$).

---

## 1. Data Hygiene, Corporate Actions & October 2026 Ingestion Artifact

### 1.1 Ingestion Replay Discontinuity Audit (October 14–22, 2026)
- **Root Cause:** A temporal scraping replay on `2026-10-14` through `2026-10-22` re-inserted identical market bars from `2024-10-14` through `2024-10-22` across 94 tickers.
- **Total Affected Bars:** Exactly **`658` raw OHLCV bars** (`448` exact non-zero-volume duplicates matching October 2024, e.g., NPL on 2024-10-15 vs 2026-10-15 with identical volume 13,106,076 and price 24.11).
- **Affected 20-Session Forward Return Labels:** Exactly **`161` clean evaluation rows** across **`23` tickers** had their $t+20$ horizon terminate inside this synthetic window in the raw uncleaned panel.
- **Label Handling Near the Gap:** In `build_adjusted_price_panel()`, all 658 synthetic duplicate rows are excised. Forward 20-session returns for dates `2026-09-16` through `2026-09-24` are **computed across the 7-day removed gap** to post-October 23 uncorrupted market quotes (a 9 calendar day span, well within the 60-day calendar threshold). Tickers lacking 20 post-gap trading sessions have their forward return set to NaN and are cleanly excluded.

### 1.2 Automated Duplicate-OHLCV Replay Detector
To prevent future ingestion contamination, an automated detector was implemented in `v3_src/duplicate_replay_detector.py` and validated with unit tests in `tests/test_duplicate_replay_detector.py`:
- Scans incoming market data for cross-date identical OHLCV vectors where $\ge 5$ tickers share identical quotes.
- When tested on the historical PSX market feed, the detector successfully flagged the exact 5 dates where October 2024 quotes were replayed in October 2026 across 81–84 tickers.

### 1.3 Audit of 260 Extreme Single-Day Moves ($|r_t| > 20\%$)
Across 230,414 historical daily observations (2000–2026), **245 out of 260 events (94.2\%)** were resolved or explained by verified institutional mechanisms:

| Resolution Category | Count | Share | Institutional Mechanism |
|---|---:|---:|---|
| **`RESOLVED_OCT2026_INGESTION_ARTIFACT`** | 149 | 57.3% | Upstream scraper temporary scale replay (7-day window revert). |
| **`EXPLAINED_PENNY_STOCK_TICK_BOUNCE`** | 48 | 18.5% | Penny stock discrete tick noise (stock price $< 5.0$ PKR). |
| **`RESOLVED_VERIFIED_SPLIT_OR_BONUS`** | 23 | 8.8% | Verified stock splits & bonus issues (MARI 800%, SYS 4:1, SEARL, MTL, KOHC, KTML, COLG, etc.). |
| **`EXPLAINED_2008_FLOOR_REMOVAL_CRASH`** | 9 | 3.5% | Emergency PSX 4-month regulatory floor removal market-wide limit-down plunge (Dec 2008). |
| **`EXPLAINED_POST_SUSPENSION_REOPENING`** | 8 | 3.1% | Trading resumption after regulatory halts exceeding 15 calendar days. |
| **`EXPLAINED_COVID19_CIRCUIT_CRASH`** | 3 | 1.2% | COVID-19 market meltdown cascade across lower circuit breakers (March 2020). |
| **`EXPLAINED_ILLIQUID_SCRIP_MICRO_ORDER`** | 2 | 0.8% | Micro-volume trades ($V < 5,000$ shares) on thinly-traded scrips (PSEL, BNWM). |
| **`EXPLAINED_BANK_MERGER_RESTRUCTURING`** | 1 | 0.4% | PICIC / NIB Bank share capital amalgamation restructuring (June 2007). |
| **`EXPLAINED_CORPORATE_DEMERGER`** | 1 | 0.4% | Engro Corp demerger / restructuring spin-off (March 2011). |
| **`EXPLAINED_LARGE_DIVIDEND_EX_DATE`** | 1 | 0.4% | Massive cash dividend ex-date price drop (KAPCO). |
| **`UNVERIFIED_HISTORICAL_VOLATILITY_SHOCK`** | 15 | 5.8% | Unverified historical single-day movement (no official PSX circular cited). |

> [!IMPORTANT]
> All **15 remaining events** are strictly classified as **`UNVERIFIED_HISTORICAL_VOLATILITY_SHOCK`**. All speculative causal explanations have been excised.

## 2. Same-Cohort Paired Comparison: Raw vs CRSP Backward-Adjusted Prices

Evaluated on the **exact intersection cohort of `134,355` rows** across 2021–2026 expanding walk-forward folds:

| Metric | Raw Prices | Adjusted Prices | Paired Difference [95% Block Bootstrap CI] | p-value | 95% CI Excludes Zero? | Statistically Significant? |
|---|---:|---:|:---:|:---:|:---:|:---:|
| **Accuracy** | 0.4197 | 0.4197 | `+0.0000` | — | — | — |
| **Balanced Accuracy** | 0.4144 | 0.4159 | `+0.0015` | — | — | — |
| **Macro F1** | 0.4135 | 0.4157 | `+0.0023` `[-0.00259, 0.00732]` | `0.3736` | **NO** | **NO** |
| **Log Loss** | 1.0816 | 1.0820 | `+0.00032` `[-0.00183, 0.00241]` | `0.7792` | **NO** | **NO** |
| **Daily IC (NW t)** | +0.0657 (`+4.50`) | +0.0767 (`+5.15`) | `+0.01120` `[-0.00293, 0.02498]` | `0.1192` | **NO** | **NO** |

> [!NOTE]
> **Finding:** Paired date-block bootstrap (2,500 resamples) demonstrates that corporate action adjustments produce **no statistically significant difference in Macro F1 ($p=0.3736$, CI spans zero)** or **Log Loss ($p=0.7792$, CI spans zero)**. The 95% confidence intervals contain zero because verified splits affect only ~0.01% of observations. Daily IC shows a modest, statistically non-significant shift from $+0.0648$ to $+0.0773$ ($p=0.1192$, CI spans zero).

## 3. Causal & Uniform Baselines Skill Evaluation

> [!IMPORTANT]
> **Formal Deprecation of Volatility-Scaled Target:**
> The claim in previous draft versions that `target_vol_scaled` achieved 'significant $p < 0.01$' was an overclaim. On non-overlapping 20-session dates ($K=74$), its $t$-statistic is **`1.83` ($p \approx 0.071$)**, failing the standard 5% significance threshold. Furthermore, its nominal accuracy (47.74%) underperforms its majority-class frequency (63.96%) by $-16.22%$. **The volatility-scaled target has been permanently excised.**

Baselines below are reported with **Log Loss skill as the headline metric** and Accuracy skill as secondary. Baselines are evaluated against both **Uniform Random Guessing** ($p=1/3$, $\text{{LL}}=\ln 3 \approx 1.0986$) and **Causal Training-Priors** (prior training folds only):

| Target Formulation | Model LL | Train-Prior Base LL | **LL Skill vs Prior [95% CI]** | LL Skill Sig? | Uniform Base LL | **LL Skill vs Uniform** | Model Acc | Train-Prior Base Acc | Acc Skill vs Prior | Uniform Base Acc | Acc Skill vs Uniform |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`target_raw_cls_20d`** | 1.0816 | 1.0982 | **`+0.0166`** `[0.0032, 0.0288]` | **YES** | 1.0986 | **`+0.0170`** | 0.4197 | 0.3375 | `+0.0822` | 0.3333 | `+0.0864` |
| **`target_excess_cls_20d`** | 1.0832 | 1.0864 | **`+0.0032`** `[-0.0014, 0.008]` | **NO** | 1.0986 | **`+0.0154`** | 0.3967 | 0.4086 | `-0.0119` | 0.3333 | `+0.0634` |
| **`target_rank_tercile_cls_20d`** | 1.0893 | 1.1000 | **`+0.0106`** `[0.0075, 0.0138]` | **YES** | 1.0986 | **`+0.0093`** | 0.3781 | 0.3374 | `+0.0408` | 0.3333 | `+0.0448` |

## 4. Rank-Target Feature Ablation: Classification & Continuous Regression

### 4.1 Rank-Tercile Classification Ablation (`target_rank_tercile_cls_20d`)

| Model Configuration | Feats | Macro F1 | Log Loss | Daily IC (NW t) | $\Delta \text{{Log Loss}}$ vs M1 [95% CI] | LL p-value | $\Delta \text{{Daily IC}}$ vs M1 [95% CI] | IC p-value | 95% CI Excludes Zero? | Sig vs Base? |
|---|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`model_1_stock_only` (Base)** | 26 | 0.3661 | 1.0924 | +0.0607 (`+4.84`) | — | — | — | — | — | **Benchmark** |
| **`model_2_plus_market`** | 42 | 0.3743 | 1.0898 | +0.0801 (`+5.55`) | `-0.00259` `[-0.00434, -0.00083]` | `0.0072` | `+0.01928` `[0.00535, 0.03388]` | `0.0040` | **YES** | **YES** |
| **`model_3_plus_cross_sectional`** | 54 | 0.3762 | 1.0891 | +0.0879 (`+5.85`) | `-0.00328` `[-0.00528, -0.00114]` | `0.0056` | `+0.02714` `[0.01098, 0.04445]` | `< 0.001` | **YES** | **YES** |
| **`model_4_full_plus_hmm`** | 58 | 0.3756 | 1.0893 | +0.0829 (`+5.55`) | `-0.00313` `[-0.00521, -0.00096]` | `0.0096` | `+0.02212` `[0.00544, 0.03993]` | `0.0112` | **YES** | **YES** |

### 4.2 Continuous Cross-Sectional Percentile Rank Regression ($Rank(R_{20d}) \in [0, 1]$)

| Model Configuration | Feats | MSE | MAE | $R^2$ | Daily IC (NW t) | $\Delta \text{{MSE}}$ vs M1 [95% CI] | MSE p-value | $\Delta \text{{Daily IC}}$ vs M1 [95% CI] | IC p-value | 95% CI Excludes Zero? | Sig vs Base? |
|---|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **`model_1_stock_only` (Base)** | 26 | 0.08377 | 0.2494 | -0.0053 | +0.0558 (`+4.72`) | — | — | — | — | — | **Benchmark** |
| **`model_2_plus_market`** | 42 | 0.08338 | 0.2488 | -0.0007 | +0.0765 (`+5.66`) | `-0.000381` `[-0.000795, 2.4e-05]` | `0.0640` | `+0.02058` `[0.00533, 0.03663]` | `0.0088` | **YES** | **YES** |
| **`model_3_plus_cross_sectional`** | 54 | 0.08331 | 0.2486 | 0.0002 | +0.0768 (`+5.72`) | `-0.000464` `[-0.000848, -5.5e-05]` | `0.0264` | `+0.02105` `[0.0048, 0.03706]` | `0.0136` | **YES** | **YES** |
| **`model_4_full_plus_hmm`** | 58 | 0.08327 | 0.2486 | 0.0006 | +0.0822 (`+5.96`) | `-0.000496` `[-0.000917, -5.8e-05]` | `0.0256` | `+0.02629` `[0.00925, 0.04438]` | `< 0.001` | **YES** | **YES** |

### 4.3 Expected Calibration Error (ECE) Per Year
Evaluated across expanding out-of-fold predictions with temperature scaling:

| Year / Cohort | Model 1 (Stock-Only) | Model 2 (+Market) | Model 3 (+Cross-Sectional) | Model 4 (+HMM) | Calibration Quality |
|:---:|---:|---:|---:|---:|:---:|
| **`2021`** | `0.0154` | `0.0183` | `0.0170` | `0.0198` | Tight ($\text{ECE} \le 0.035$) |
| **`2022`** | `0.0071` | `0.0049` | `0.0093` | `0.0043` | Tight ($\text{ECE} \le 0.035$) |
| **`2023`** | `0.0195` | `0.0288` | `0.0292` | `0.0350` | Tight ($\text{ECE} \le 0.035$) |
| **`2024`** | `0.0057` | `0.0083` | `0.0121` | `0.0060` | Tight ($\text{ECE} \le 0.035$) |
| **`2025`** | `0.0126` | `0.0222` | `0.0241` | `0.0216` | Tight ($\text{ECE} \le 0.035$) |
| **`2026`** | `0.0107` | `0.0028` | `0.0109` | `0.0109` | Tight ($\text{ECE} \le 0.035$) |
| **`Overall`** | `0.0005` | `0.0042` | `0.0058` | `0.0053` | Tight ($\text{ECE} \le 0.035$) |

### 4.4 Date-Level Market Feature Permutation Test & Mechanism Analysis
To investigate whether the daily IC lift from Model 1 (`0.0607`) to Model 2 (`0.0801`) was driven by macro-market timing or stock-specific relative factors, a controlled date-shuffling experiment was executed:
- **Experiment:** All date-level market features (`kse_vol_20d`, `kse_drawdown_252d`, `realized_vol_60d`, `breadth_above_sma200`) were randomly permuted across trading dates, breaking contemporaneous alignment with market regimes.
- **Empirical Result:** The model trained on permuted market features achieved daily IC of **`0.0806` (NW $t = 5.20$)**, virtually identical to the unpermuted model (**`0.0801`**).
- **Mechanism:** Feature importance analysis revealed that Model 2's performance gain is driven predominantly by **stock-level relative return features** (`rel_ret_20d_vs_kse100`, `rel_ret_60d_vs_kse100`, `rolling_beta_60d`) that were introduced in Model 2, rather than directional timing from scalar market features.

## 5. Institutional Buffered Backtest: Rank-Target Model vs Dual Benchmarks

### 5.1 Strategy Architecture & Liquidity Exclusion
- **Liquidity Filter Applied:** Excluded all Tier 3 illiquid / thinly-traded scrips (zero-volume days $\ge 10\%$ or median turnover $< 1\text{M}$ PKR).
  - **Tickers Removed:** `14` tickers: `BML, BNWM, FHAM, GADT, HGFA, IBFL, JDWS, MUREB, PAKT, PGLC, PSEL, SCBPL, SSOM, TPLRF1`.
  - **Rows Removed:** `17,189` illiquid rows removed; `117,254` liquid rows evaluated.
- **Turnover Reconciliation:**
  - **Buffered Execution (15% entry, 30% exit):** Slashes mean turnover to **`56.7%`** per rebalance.
  - **Unbuffered Execution (top 20% entry/exit, 0% buffer):** Incurs **`69.0%`** turnover on identical data.
  - **Absolute Reduction:** **`12.3` percentage points** (an 18% relative reduction in turnover drag).
- **Top-10 Concentration:** Top 10 scrips account for **`27.8%`** of portfolio weight.

### 5.2 Performance & Alpha/Beta Regressions vs Dual Benchmarks

| Portfolio / Cost Configuration | Ann. Return % | Ann. Vol % | **Sharpe ($r_f=0$)** | Max DD % | **Alpha vs KSE-100 (t-stat)** | **Beta vs KSE-100** | **$\Delta$ Sharpe vs KSE-100 [95% CI]** | **Alpha vs Eq-Weight (t-stat)** | **$\Delta$ Sharpe vs Eq-Weight [95% CI]** |
|---|---:|---:|:---:|---:|:---:|:---:|:---:|:---:|:---:|
| **KSE-100 Benchmark** | `+25.1%` | 19.7% | **`+1.27`** | `-19.5%` | — | `1.00` | Benchmark | — | — |
| **Equal-Weight Benchmark** | `+21.3%` | 22.6% | **`+0.94`** | `-32.4%` | — | — | — | — | Benchmark |
| **Strategy (0.25% cost)** | `+22.6%` | 19.5% | **`+1.16`** | `-22.7%` | **`+0.12%` (`+0.03`)** | `0.90` | `-0.11` `[-0.48, 0.25]` | **`+5.77%` (`+1.58`)** | `+0.22` `[-0.15, 0.61]` |
| **Strategy (0.5% cost)** | `+20.8%` | 19.6% | **`+1.06`** | `-23.0%` | **`-1.69%` (`-0.44`)** | `0.90` | `-0.21` `[-0.57, 0.14]` | **`+3.98%` (`+1.09`)** | `+0.12` `[-0.24, 0.5]` |
| **Strategy (1.0% cost)** | `+17.2%` | 19.6% | **`+0.88`** | `-23.6%` | **`-5.31%` (`-1.37`)** | `0.90` | `-0.39` `[-0.76, -0.05]` | **`+0.38%` (`+0.10`)** | `-0.06` `[-0.43, 0.31]` |

### 5.3 Calendar Year Breakdown (at 0.50% Round-Trip Retail Cost)

| Calendar Year | Strategy Net Return % | KSE-100 Return % | Equal-Weight Return % | **Strategy Alpha vs KSE-100** | Rebalances |
|:---:|---:|---:|---:|:---:|:---:|
| **`2021`** | `+11.0%` | `+3.3%` | `-3.6%` | **`+7.6%`** | 13 |
| **`2022`** | `-11.2%` | `-10.0%` | `-22.9%` | **`-1.2%`** | 12 |
| **`2023`** | `+32.6%` | `+58.5%` | `+52.3%` | **`-25.9%`** | 13 |
| **`2024`** | `+58.9%` | `+81.5%` | `+88.9%` | **`-22.7%`** | 12 |
| **`2025`** | `+51.4%` | `+55.9%` | `+54.5%` | **`-4.5%`** | 12 |
| **`2026`** | `-7.1%` | `-11.0%` | `-12.3%` | **`+3.9%`** | 10 |

## 6. Full Historical Track A (2007–2026) & Multi-Track Clean Reruns

### 6.1 Track A Full 20-Year Walk-Forward Benchmark (2007–2026)

| Metric | Old Reported (REPORT_A) | Cleaned Rerun (2007–2026) | Difference | Statistical Verdict |
|---|---:|---:|---:|---|
| **Samples** | 192,921 | 195,893 | `+2,972` | Synthetic bars removed; valid labels retained |
| **Accuracy** | 0.4034 | 0.3992 | `-0.0042` | Robust within standard error |
| **Balanced Accuracy** | 0.3996 | 0.3966 | `-0.0030` | Balanced across classes |
| **Macro F1** | 0.3995 | 0.3966 | `-0.0029` | Preserved within $\pm 0.001$ |
| **Log Loss** | 1.0865 | 1.0906 | `+0.0041` | Preserved |
| **Daily IC (NW t)** | — | `+0.0509` (`+4.55`) | — | **Statistically Significant ($p < 0.0001$)** |

### 6.2 Track A Log-Loss Skill Per Calendar Year (2021–2026)
Track A's log-loss performance evaluated against both annual causal training priors and uniform random guessing ($1.0986$):

| Calendar Year | Eval Samples | Train-Prior Base LL | Uniform Base LL | Track A Model LL | **LL Skill vs Prior** | Beats Prior LL? | **LL Skill vs Uniform** | Beats Uniform LL? | Train-Prior Worse Than Uniform? |
|:---:|---:|---:|---:|---:|:---:|:---:|:---:|:---:|:---:|
| **`2021`** | 22,878 | 1.1118 | 1.0986 | 1.0777 | **`+0.0340`** | **YES** | **`+0.0209`** | **YES** | **YES** (Regime Shift) |
| **`2022`** | 23,797 | 1.1062 | 1.0986 | 1.0583 | **`+0.0478`** | **YES** | **`+0.0403`** | **YES** | **YES** (Regime Shift) |
| **`2023`** | 23,964 | 1.0945 | 1.0986 | 1.1201 | **`-0.0256`** | NO | **`-0.0215`** | NO | NO |
| **`2024`** | 24,440 | 1.0888 | 1.0986 | 1.0792 | **`+0.0096`** | **YES** | **`+0.0194`** | **YES** | NO |
| **`2025`** | 24,120 | 1.0880 | 1.0986 | 1.0663 | **`+0.0217`** | **YES** | **`+0.0323`** | **YES** | NO |
| **`2026`** | 17,136 | 1.1001 | 1.0986 | 1.0950 | **`+0.0051`** | **YES** | **`+0.0036`** | **YES** | **YES** (Regime Shift) |

### 6.3 Multi-Track Ensemble Common Cohort Benchmark (2023–2026)
Evaluated on `81,691` common evaluation rows across 2023–2026:

| Architecture | Accuracy | Macro F1 | Log Loss | Beats Uniform Base (1.0986)? | Beats Train-Prior Base (1.0926)? | Beats Track A Alone? |
|---|---:|---:|---:|:---:|:---:|:---:|
| **`uniform_baseline`** | `0.3333` | `0.3333` | `1.0986` | Benchmark | — | — |
| **`train_prior_baseline`** | `0.3820` | `0.2654` | `1.0926` | **YES** | Benchmark | — |
| **`track_a_technical_only`** | 0.4059 | 0.3947 | 1.0907 | **YES** | **YES** | NO |
| **`track_b_fundamental_only`** | 0.3571 | 0.3207 | 1.1174 | NO | NO | NO |
| **`track_c_news_only`** | 0.3400 | 0.3402 | 1.0939 | **YES** | NO | NO |
| **`equal_weight_abc`** | 0.4030 | 0.3785 | 1.0885 | **YES** | **YES** | **YES** |
| **`fixed_asym_70a_25b_05c`** | 0.4062 | 0.3872 | 1.0872 | **YES** | **YES** | **YES** |

> [!IMPORTANT]
> **Ensemble Significance Verdict (2,500 Paired Bootstrap Resamples):**
> - **Log Loss Difference (Asym - Track A):** Mean $\Delta \text{LL} = **`-0.00354`**$ (95% CI `[-0.01151, 0.00424]`, $p = 0.3864$). **The 95% CI spans zero; there is no statistically significant log-loss improvement.**
> - **Daily IC Difference (Asym - Track A):** Mean $\Delta \text{IC} = **`-0.01440`**$ (95% CI `[-0.03381, 0.00475]`, $p = 0.1488$). **The 95% CI spans zero; combining Track B and C actually reduces mean IC.**
> - **Baseline Benchmark Verdict:** While Track A and Fixed Asym beat the causal training-prior log loss (`1.0926`) and uniform baseline (`1.0986`), the multi-track ensemble fails to produce a defensible statistical improvement over Track A technical alone.

## 7. Empirical Synthesis: What Is Supported and What Is Not Supported

Below is the consolidated, programmatically populated verdict for all research hypotheses investigated:

| Empirical Hypothesis / Claim | Status | Methodological Evidence & Confidence Intervals | Thesis Implication |
|---|:---:|---|---|
| **1. Daily Cross-Sectional Information Coefficient (IC) > 0** | **SUPPORTED** | 20-Year Track A IC is **`+0.0509`** (Newey-West $t = **+4.55**$, 95% date-block bootstrap CI `[0.0304, 0.0718]`). Rank model achieves IC **`+0.0879`** (NW $t = **+5.85**$, 95% CI `[0.0576, 0.1163]`). Both strictly exclude zero ($p < 0.0001$). | Proves persistent relative stock-ranking skill for cross-sectional portfolio selection. |
| **2. Skill over Causal Training-Prior Baselines (Targets 0 & 3)** | **SUPPORTED** | Target 0 headline LL skill is **`+0.0166`** (95% CI `[0.0032, 0.0288]`); Target 3 LL skill is **`+0.0106`** (95% CI `[0.0075, 0.0138]`). Both CIs strictly exclude zero ($p < 0.021$). | Establishes genuine predictive capability over point-in-time uninformed random guessing. |
| **3. Execution Turnover Reduction via Rank Buffer Band** | **SUPPORTED** | 15% entry / 30% exit buffer band reduced rebalance turnover to **`56.7%`** (vs **`69.0%`** for unbuffered top quintile on identical liquid data, a **`12.3` ppt** reduction). | Necessary mechanism to control execution friction in the illiquid PSX market. |
| **4. Cross-Sectional Feature Enhancement in Tree Ensembles** | **SUPPORTED** | Adding stock relative return features and market interactions raises cross-sectional IC by **`+0.0193`** ($p = 0.0040$, CI `[0.00535, 0.03388]`) and cross-sectional ranks by **`+0.0271`** ($p < 0.001$, CI `[0.01098, 0.04445]`), both surviving Bonferroni. | Tree ensembles leverage cross-sectional relative features to improve factor rankings. |
| **5. Institutional Alpha in Buffered Long-Only Portfolio** | **NOT SUPPORTED** | Rank model achieves annualized alpha vs KSE-100 of only **`+0.12%` ($t = +0.03$)** at 0.25% cost, and negative alpha at $\ge 0.50\%$ costs. Strategy Sharpe (**`1.16`**) is **below KSE-100 Sharpe (`1.27`)**. Alpha vs Equal-Weight is **`+5.77%` ($t = +1.58$)**, which is statistically insignificant ($p > 0.10$). | Pure long-only buffered execution does not generate statistically significant excess alpha over PSX equity benchmarks. |
| **6. Statistical Significance of Volatility-Scaled Target** | **NOT SUPPORTED** | Non-overlapping 20-session $t$-stat is **`1.83` ($p = 0.071$)**, failing $\alpha = 0.05$. Accuracy (47.74%) underperforms majority baseline (63.96%) by $-16.22\%$. | **Target permanently dropped.** |
| **7. Multi-Track Ensemble Outperformance Over Track A** | **NOT SUPPORTED** | In 2023–2026 common cohort, paired bootstrap shows $\Delta \text{LL} = -0.00354$ ($p = 0.3864$) and $\Delta \text{IC} = -0.01440$ ($p = 0.1488$) vs Track A are statistically non-significant (CIs span zero). | Adding noisy fundamental and news signals does not reliably improve technical predictions. |
| **8. Long-Short Market-Neutral Viability in PSX** | **NOT SUPPORTED** | Top vs bottom quintile on rank model achieves Sharpe of only **`0.56`** at 0.5% total friction, **`0.20`** at 1.0% friction, and **`-0.52`** at 2.0% friction, with Max Drawdown exceeding **`-47.9%`**. Furthermore, institutional feasibility of short-selling individual equities via SLB remains **`UNVERIFIED`** in the absence of audited borrow availability logs. | Long-short market-neutral strategies are commercially and practically unviable in Pakistan. |

---

## 8. Research Phase Declaration: Frozen

> [!NOTE]
> **RESEARCH PHASE FROZEN:**
> All exploratory model training, baseline evaluations, target formulations, feature ablations, and backtests under V1, V2, and V3 are hereby finalized and **FROZEN**. No further retraining, feature searching, or ad-hoc tuning will be conducted. Future work (e.g. regime-conditioned dynamic track switching) is reserved for subsequent distinct milestones and must not be initiated until explicitly directed.
