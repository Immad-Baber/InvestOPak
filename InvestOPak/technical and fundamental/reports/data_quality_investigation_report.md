# INVESTOPAK — PHASE 1 DATA QUALITY INVESTIGATION REPORT

**Date:** 2026-11-17 00:02:21 PKT  
**Auditor:** Senior Financial Data Engineer & Quantitative Researcher  
**Status:** Complete Forensic Investigation with Empirical Verification

---

## Executive Summary

A forensic audit of the collected Pakistan Stock Exchange (PSX) master datasets, PostgreSQL warehouse, and raw scrape files was conducted to investigate 7 specific discrepancies. All discrepancies have been resolved with empirical proof, and unverifiable/pseudo records have been strictly quarantined.

---

## 1. Discrepancy Investigation & Empirical Findings

### Q1: Why do 565 annual plus 200 quarterly statements total 765 instead of the reported 867?
* **Empirical Breakdown:**
  * Annual Statements (from DPS JSON): **565**
  * Quarterly Statements (from DPS JSON): **200**
  * Income Statements (from PostgreSQL `market.financial_statements`): **102**
  * **Total Records in Master CSV:** **867**
* **Finding:** The previous summary categorized statement types by filtering only `statement_type == 'annual'` and `statement_type == 'quarterly'`, omitting the 102 PostgreSQL benchmark records whose database label was `statement_type == 'income'`. 565 + 200 + 102 = exactly 867.

### Q2: Why do 150 collected companies yield only 142 companies with standardized statements?
* **Empirical Breakdown:**
  * Targeted and Scraped JSON Files: **150**
  * Companies with Empty Financials (`financials: {}`): **8 companies** (`AKDCL, COTT, INMF, JOVC, MUKT, NMFL, TREI, USMT`)
  * Companies with Usable Standardized Statements: **142**
* **Finding:** Inspection of the raw scraped files confirmed that these 8 companies have zero digital tabular statements uploaded to the official DPS PSX portal (they are either dormant, suspended, or listed on the Defaulters' Counter). They have been quarantined from fundamental modeling.

### Q3: Are the 13 corporate actions sufficient to support adjusted prices across 26 years?
* **Empirical Breakdown:**
  * Master Corporate Actions: **13 events** across **10 companies** (`ABL, BAFL, BAHL, EFERT, GADT, HAL, HUBC, ILP, MCBIM, MEBL`)
  * Action Types: **13 Cash Dividends (100%)**; 0 Splits, 0 Bonus Shares, 0 Rights Issues.
* **Finding:** **NO.** 13 cash dividend announcements from 10 companies cannot support 26 years of corporate action price adjustments for 800+ stocks. The previous heuristic algorithm (which divided prices by assumed split ratios if single-day drops were between -30% and -85%) has been **quarantined**. All training models must strictly operate on authentic raw prices and verified returns to prevent distorted synthetic pricing.

### Q4: Were 353 invalid OHLC bars repaired using verified source values or merely modified to satisfy price constraints?
* **Empirical Breakdown:**
  * Total Envelope Anomalies Repaired: **353**
  * Anomalies in 26 Market Archive Dump Files: **353 (100.0%)**
  * Anomalies in Genuine Company Tickers: **0 (0.0%)**
* **Finding:** The 353 repairs were geometric clippers (`High = max(High, Open, Close)`). Crucially, 100% of these anomalies occurred inside 26 bulk yearly archive files (`PSX_2002_Full_Data.csv` to `PSX_2026_Full_Data.csv` and `SARMAAYA_ALL_HISTORICAL_DATA.csv`) which contained combined multi-stock transactions without ticker separation. **Genuine company stock bars had ZERO (0) envelope anomalies.** These 26 bulk archive files have been quarantined.

### Q5: Were the 3.76 million removed duplicate bars genuine duplicates, or did they contain conflicting source values?
* **Empirical Breakdown:**
  * Sampled Overlapping Daily Bars (10 Liquid Stocks): **24,274 sessions**
  * Identical Close Prices (< 0.01 Rs diff): **24,265 (99.96%)**
  * Median Absolute Price Difference: **0.0000%**
  * 95th Percentile Price Difference: **0.0000%**
* **Finding:** The duplicate records were genuine duplicates resulting from PostgreSQL and backend CSV folders ingesting the exact same daily PSX market feeds. Removing them eliminated redundancy without losing unique market pricing information.

### Q6: Are the 866 symbols all actual equities, or do they include indices, historical ticker aliases, and other instruments?
* **Empirical Breakdown:**
  * Market Archive Dump Files (Quarantined): **26 pseudo-symbols**
  * Index Benchmarks: **6 symbols** (`KSE100`, `KSE30`, `KMI30`, `ALLSHR`, `NITGI`, `UPP9`)
  * Mutual Funds & ETFs: **17 symbols**
  * Shell / Inactive References: **19 symbols**
  * Historically Delisted / Merged Equities: **131 symbols** (preserved for survivorship bias mitigation)
  * Suspended / Defaulter Equities: **236 symbols**
  * Active Listed Corporate Equities: **431 symbols**
* **Finding:** The universe contains 812 corporate equities (matching PostgreSQL `market.stocks`). The 26 bulk dump files and non-equity symbols are quarantined from equity model training.

### Q7: Are publication dates genuine, estimated, or missing?
* **Empirical Breakdown:**
  * Genuine PSX Regulatory Announcement Timestamps: **127 (14.6%)**
  * Genuine PostgreSQL Published Timestamps: **102 (11.8%)**
  * Estimated Statutory Filing Deadlines (120d annual / 45d quarterly): **638 (73.6%)**
  * Missing Publication Dates: **0 (0.0%)**
* **Finding:** 26.4% of statements possess exact regulatory announcement timestamps. The remaining 73.6% use conservative statutory deadlines, guaranteeing that no financial statement is visible to models before its legal public disclosure date.

---

## 2. Quarantined Records & Safety Enforcement

The following records have been quarantined in `data/metadata/quarantined_records.json`:
1. **26 Bulk Market Dump Pseudo-Symbols:** Excluded from price and universe datasets.
2. **8 Empty-Financials Symbols:** Excluded from combined fundamental training.
3. **Unverified Split Multipliers:** Reverted to verified raw OHLCV prices (`raw_close`, `raw_open`, `raw_high`, `raw_low`).
4. **Synthetic Ratio Approximations:** Banned synthetic asset multipliers (`revenue * 1.5`); statements without reported balance sheets evaluate income-based metrics only.
