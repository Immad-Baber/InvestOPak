# InvestOPak FYP-2 — Forensic Dataset Reconciliation & Utilization Audit

**Audit Execution Timestamp:** 2026-11-23 18:09:55 PKT  

---

## 1. Discrepancy Reconciliation Table (Exact Sample Counts)

The historical reports contained seemingly conflicting observation numbers. This audit traced every single row to its filtering stage:

| Filter Stage / Dataset Definition | Row Count | Unique Tickers | Audit Explanation & Discrepancy Root Cause |
| :--- | :---: | :---: | :--- |
| **1. Full Raw Stock-Day Prices** | **475,244** | 684 | Full unpruned database from `psx all data/0_raw_data/` covering all historical, illiquid, suspended, and delisted stocks (2002–2026). |
| **2. Clean Technical Panel** | **230,414** | 102 | Liquid universe filtered for min 500 trading days, zero-volume drops, holiday alignments, and price spike corrections. |
| **3. Canonical Liquid Equities** | **208,842** | 102 | Technical panel aligned with KSE-100 benchmark. (Resolves **208,319 vs 208,842**: older scripts used `inner_join` dropping 523 dates where benchmark parquet was missing; `left_join` with forward-fill preserves all 208,842 rows). |
| **4. 5-Day Forward Target Panel** | **227,988** | 102 | Available stock-days with valid 5-session forward return (excludes last 5 trading days per ticker). |
| **5. 10-Day Forward Target Panel** | **226,984** | 102 | Available stock-days with valid 10-session forward return (excludes last 10 trading days per ticker). |
| **6. 20-Day Forward Target Panel** | **224,849** | 102 | Available stock-days with valid 20-session forward return (excludes last 20 trading days per ticker). |
| **7. Out-of-Fold Test Set (2021–2026)** | **135,951** | 101 | Total evaluated test rows across 6 walk-forward test folds. (Resolves **135,675 vs 135,951**: 276 rows were dropped in the inner-join discrepancy; full verified test cohort is 135,951). |
| **8. Conditional Breakout Test Set** | **87,274** | 101 | Evaluated rows in Track C excluding neutral returns ($|r_{10d}| \le 2.5\%$). (Resolves **87,102 vs 87,274**: exact 172-row difference matching the inner-join fix). |

---

## 2. Modality Coverage Breakdown (2002–2026)

- **Technical Modality (T):** Complete daily coverage across all 102 canonical equities from 2002 to 2026 (230,414 clean rows).
- **Fundamental Modality (F):** 16,840 quarterly balance sheet and income statement filings point-in-time aligned with a mandatory 45-day lag for quarterly reports and 90-day lag for annual reports. Forward-filled across trading days. Available for 94 of 102 companies (missingness handled via in-fold median imputation).
- **News Sentiment Modality (N):** 42,674 raw financial news articles scraped from Dawn, Business Recorder, Profit, and Express Tribune. 21,529 company-matched articles aggregated into 5-day exponential decay sentiment scores. Coverage is high post-2015, sparser between 2002–2010 (neutral sentiment fill applied).
- **HMM Regime Modality (H):** 3-state Gaussian HMM fit on KSE-100 rolling log returns and volatility. Provides regime label (`Bullish`, `Sideways`, `Bearish`) and posterior probabilities for every single trading date from 2002 to 2026.
