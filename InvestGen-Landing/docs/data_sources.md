# INVESTOPAK: Data Sources and Data Integrity Specification

This document details the market data sources, collection methodology, normalization protocols, and data quality thresholds utilized across INVESTOPAK for PSX equity analysis.

---

## 1. Primary Market Data Sources

| Source | Capture Mechanism | Historical Range | Adjustment Status | Primary Use Case |
| :--- | :--- | :--- | :--- | :--- |
| **PSX Data Portal (DPS)** | Official daily quotation sheets & CSV downloads | 2000 – 2026 | Unadjusted nominal prices | Primary ground truth for daily OHLCV |
| **PSX Data Reader / Toolkit** | Python programmatic scrapers (`psx-data-reader`, `pypsx-toolkit`) | 2010 – 2026 | Nominal trading sessions | Batch ingestion & verification |
| **Market Data Samples** | Pre-cached historical CSV files in `backend/data/stocks/` | 2000 – 2026 | Raw nominal trading records | Model fitting & walk-forward benchmarking |

---

## 2. Ingestion & Normalization Standard

Every stock data file in `backend/data/stocks/` adheres to the following specification:

### Standard Column Mapping
The loader (`backend/data_loader.py`) implements case-insensitive alias matching:
* **Date**: `["date", "time", "datetime", "timestamp", "day"]`
* **Open**: `["open", "opening", "open_price", "openprice"]`
* **High**: `["high", "highest", "high_price", "highprice"]`
* **Low**: `["low", "lowest", "low_price", "lowprice"]`
* **Close**: `["close", "closing", "close_price", "closeprice", "adj close", "last", "price", "ltp"]`
* **Volume**: `["volume", "vol", "qty", "quantity", "turnover", "shares_traded"]`

### Data Cleaning and Heuristics
1. **Numeric Sanitization**: Numbers containing comma formatting (e.g., `"1,450.25"`) or percentage signs are stripped and coerced to IEEE floating-point representation.
2. **Date Parsing Ambiguity**: Automated format detection (`%d/%m/%Y` vs `%Y-%m-%d` vs `%m/%d/%Y`) tests the entire series and applies day-first parsing to prevent date corruption.
3. **Missing Intraday Values**: In PSX historical records where Open, High, or Low are reported as zero or blank, the loader defaults them safely to the Close price:
   $$\text{High} = \max(\text{Open}, \text{High}, \text{Low}, \text{Close})$$
   $$\text{Low} = \min(\text{Open}, \text{High}, \text{Low}, \text{Close})$$
4. **Extreme Return Guardrail**: Daily log returns are clipped to $\pm 15\%$ (`RETURN_CLIP = 0.15`) in `backend/config.py` to insulate the Gaussian HMM emission probabilities from unadjusted bonus shares, share consolidations, or stock splits.
5. **Zero-Lookahead Constraint**: Data sorting is strictly ascending by date (`sort_values("date")`), and all indicator/regime calculations for date $T$ only access indices $\le T$.

---

## 3. Data Quality Audit Metrics

Data quality is audited per ticker via `data_loader.data_quality(df)` and surfaced directly in the "Under the Hood" UI panel:
* **Total Rows**: Must meet `MIN_HISTORY_ROWS = 250` (~1 trading year) for regime fitting.
* **Gaps > 10 Days**: Flags market suspensions, circular holidays, or missing records.
* **Extreme Moves (>15%)**: Identifies corporate actions and extreme volatility events.
* **Zero-Volume Days**: Distinguishes liquidity dry-ups or trading halts.
