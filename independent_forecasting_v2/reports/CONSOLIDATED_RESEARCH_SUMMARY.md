# Consolidated Independent Research Summary (`independent_forecasting_v2`)

> **Strict Research Policy:** No combined Technical + Fundamental + News + HMM forecasting engine was trained or deployed in this phase. Each track below was trained, tuned, and evaluated independently on its own genuinely available historical coverage — do **not** treat different evaluation date ranges or cohorts as directly identical.

## Independent Track Summary (Primary 20-Session `±3%` Raw-Price Return Benchmark)

| Independent Track | Eval Period | Eligible Cohort | Best Family | Accuracy | Bal. Acc | Pooled Macro F1 | Pooled Log Loss | HistFreq Log Loss | Beats HistFreq LL? |
|---|---|---|---|---:|---:|---:|---:|---:|:---:|
| **Track A: Technical-Only** | `2007–2026` | `192,921` rows (`102` tickers) | `hist_gbdt` | 0.4034 | 0.3996 | 0.3995 | 1.0865 | 1.0980 | YES |
| **Track B: Fundamental-Only** | `2023–2026` | `81,990` rows (`97` tickers, `884` distinct filings) | `hist_gbdt` | 0.3566 | 0.3268 | 0.3204 | 1.1174 | 1.1185 | YES |
| **Track C: News-Only** | `2023–2026` | `88,780` rows (only `3.89%` company-covered) | `xgboost` | 0.3386 | 0.3470 | 0.3387 | 1.0943 | 1.0902 | NO |

## Year-by-Year Historical Data Coverage Matrix (2000–2026)

| Year | Tickers | Sessions | OHLCV Obs | >25% Jumps | Unique PIT Filings Pub | Carried PIT Obs | News Articles | Ticker-Linked News Days |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2000 | 2 | 90 | 118 | 0 | 0 | 0 | 0 | 0 |
| 2001 | 2 | 224 | 338 | 1 | 0 | 0 | 0 | 0 |
| 2002 | 10 | 249 | 2,064 | 0 | 0 | 0 | 261 | 16 |
| 2003 | 12 | 248 | 2,328 | 4 | 0 | 0 | 89 | 1 |
| 2004 | 14 | 249 | 2,995 | 2 | 0 | 0 | 59 | 23 |
| 2005 | 16 | 250 | 3,578 | 0 | 0 | 0 | 17 | 0 |
| 2006 | 16 | 241 | 3,822 | 0 | 0 | 0 | 95 | 12 |
| 2007 | 17 | 244 | 3,950 | 1 | 0 | 0 | 91 | 1 |
| 2008 | 18 | 248 | 3,580 | 9 | 0 | 0 | 88 | 1 |
| 2009 | 18 | 246 | 4,394 | 1 | 0 | 0 | 18 | 0 |
| 2010 | 18 | 250 | 4,499 | 1 | 0 | 0 | 317 | 12 |
| 2011 | 18 | 248 | 4,449 | 2 | 0 | 0 | 471 | 18 |
| 2012 | 18 | 249 | 4,455 | 6 | 0 | 0 | 989 | 30 |
| 2013 | 18 | 247 | 4,443 | 0 | 0 | 0 | 823 | 18 |
| 2014 | 19 | 246 | 4,648 | 3 | 1 | 0 | 791 | 20 |
| 2015 | 21 | 249 | 4,422 | 0 | 1 | 0 | 1,004 | 18 |
| 2016 | 14 | 248 | 3,471 | 0 | 3 | 98 | 795 | 27 |
| 2017 | 14 | 249 | 3,476 | 0 | 5 | 174 | 1,295 | 53 |
| 2018 | 14 | 246 | 3,433 | 0 | 1 | 0 | 805 | 23 |
| 2019 | 14 | 247 | 3,455 | 0 | 1 | 0 | 1,295 | 41 |
| 2020 | 95 | 251 | 22,548 | 7 | 2 | 0 | 1,303 | 37 |
| 2021 | 98 | 247 | 23,457 | 5 | 55 | 4,036 | 779 | 7 |
| 2022 | 98 | 248 | 24,109 | 2 | 94 | 19,849 | 421 | 7 |
| 2023 | 100 | 246 | 24,319 | 6 | 123 | 22,148 | 1,277 | 18 |
| 2024 | 101 | 246 | 24,704 | 4 | 128 | 22,714 | 2,070 | 18 |
| 2025 | 100 | 250 | 24,310 | 9 | 279 | 22,638 | 9,022 | 167 |
| 2026 | 100 | 207 | 19,049 | 142 | 344 | 18,296 | 16,321 | 712 |

## Key Blockers & Governance Notes
1. **Zero Macroeconomic Time Series:** No SBP policy rate, CPI, KIBOR, or PKR/USD series exist in the repository.
2. **No Verified Corporate-Action Adjusted Prices:** `kse100_corporate_payouts_2001_2026.csv` lacks ex-dates and split ratios; all returns remain `RAW_PRICE_RETURN`.
3. **Human News Evaluation Pending:** `0` human-verified sentiment labels have been submitted in Module 2; FinBERT sentiment quality remains unverified against human annotators.
4. **Previously Examined Historical Data:** All 2023–2026 historical results are research evidence; an append-only forward paper-trading ledger has been initialized under `artifacts/paper_trading_ledger/` for genuinely unseen post-`2026-10-01` PSX sessions.
