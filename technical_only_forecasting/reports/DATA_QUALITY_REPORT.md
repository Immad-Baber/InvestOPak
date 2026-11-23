# Phase 1: Data Quality Audit and Cleaning Report

## 1. Summary of Data Inspection
- **Total Stocks Inspected:** 102 effective tickers
- **Total Historical Observations:** 230,414 daily bars
- **Available Date Range:** 2000-08-15 to 2026-11-16
- **Update Frequency:** Daily end-of-day PSX trading sessions
- **Primary Source:** Verified PSX historical archives (individual stocks history + Module 0 canonical registry)

## 2. Integrity and Validation Checks
| Check Category | Metric | Count / Pct | Status |
|---|---|---:|---|
| **Missing Values** | Open, High, Low, Close, Volume | 0 | PASS |
| **Duplicates** | Duplicate Ticker & Date | 0 | PASS |
| **Duplicates** | Exact OHLCV Row Duplicates | 0 | PASS |
| **Price Logic** | High < Low | 0 | PASS |
| **Price Logic** | Open or Close outside [Low, High] | 0 | PASS |
| **Price Logic** | Nonpositive Prices (<= 0) | 0 | PASS |
| **Volume Logic** | Negative Volume | 0 | PASS |
| **Volume Logic** | Zero Volume Sessions | 417 (0.181%) | VERIFIED |
| **Halts / Gaps** | Trading Halts > 15 Calendar Days | 47 | VERIFIED |

## 3. Outlier and Corporate Action Findings
- **Single-Day Price Moves > 25%:** 205 bars.
- **Matched Near Corporate Payout Announcements:** 39 bars.
- **Suspected Data Errors (Quarantined):** 11 bars.
- **Corporate Action Adjustment Finding:** The PSX historical dataset contains cash dividends, bonus share, and rights announcements without standardized ex-dates or book closure dates. Ingesting unverified adjustment factors would introduce severe artificial survivorship and price-level distortions.
- **Exact Price Basis Used:** **Raw Unadjusted Close**. Both technical indicators and 20-session forward return targets use the exact same price series. Forward windows spanning corporate action discontinuity jumps (>25% or near payouts) are masked so they do not contaminate supervised training or evaluation.

## 4. Coverage and Tickers with Short Histories
- **Stocks with < 1,000 Historical Bars:** 3 tickers:
  - `GAL`: 854 bars (2023-05-18 to 2026-11-11)
  - `HALEON`: 925 bars (2023-01-31 to 2026-11-11)
  - `TPLRF1`: 303 bars (2024-05-20 to 2026-11-11)
- **Tickers with Extensive Histories (> 4,000 Bars):** 38 companies (e.g. FFC with 6,095 sessions from 2002 to 2026).

## 5. Cleaning Pipeline Action
- No synthetic data was generated.
- No forward-filling across non-trading periods.
- Original source files preserved read-only.
- Verified clean dataset saved to `cleaned_technical_ohlcv.parquet`.
