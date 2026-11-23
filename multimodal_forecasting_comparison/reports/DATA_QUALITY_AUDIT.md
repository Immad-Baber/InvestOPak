# Phase 1 & Phase 3: Financial & News Data Quality Audit Report

## 1. Executive Summary
This audit validates the integrity, point-in-time availability, and historical coverage of financial accounting statements and financial news sentiment for stocks listed on the Pakistan Stock Exchange (PSX).

- **Total Historical Panel:** 230,414 company-trading sessions (`2000–2026`) across 102 tickers.
- **Common Evaluation Cohort (`2023–2026`):** **88,183** identical observations across **101** tickers.

---

## 2. Phase 1: Financial Data Audit & PIT Availability
- **Point-in-Time Availability:** Quarterly financial statements are indexed strictly by their verified public filing timestamp (`fund_available_from_timestamp`), guaranteeing zero lookahead bias.
- **Historical Coverage Constraint:**
  - Audited quarterly statements with verified publication timestamps exist from **2021 to 2026** (84,769 observations).
  - Prior to 2021, standardized quarterly publication timestamps do not exist in the PSX archive.
- **Handling of Financial Distress & Missing Data:**
  - **Negative Equity:** 61,199 observations flagged via `fund_is_negative_equity_v2 = 1.0`.
  - **Loss-Making Quarters:** 5,276 observations flagged via `fund_is_loss_making = 1.0`.
  - **Missing Cash Flows / Ratios:** Explicitly tracked with binary indicator flags (`fund_missing_ocf`, `fund_missing_rev_growth`, etc.) and imputed using strictly training-fitted medians.

### Financial Coverage By Year:
| Year | Total Sessions | Populated PIT Filings | Coverage (%) |
|---|---:|---:|---:|
| 2020 | 22,548 | 0 | 0.0% |
| 2021 | 23,457 | 3,262 | 13.9% |
| 2022 | 24,109 | 17,116 | 71.0% |
| 2023 | 24,319 | 18,132 | 74.6% |
| 2024 | 24,704 | 15,617 | 63.2% |
| 2025 | 24,310 | 18,232 | 75.0% |
| 2026 | 19,049 | 12,410 | 65.2% |

---

## 3. Phase 3: News Sentiment Audit & Deduplication
- **News Corpus:** 40,662 cleaned and deduplicated articles mapped to PSX tickers via canonical company registries.
- **Publication Timestamp Rule:** Every article is timestamped to the minute. A prediction made at date $T$ uses only articles published strictly before $T$.
- **Handling Days with No News:**
  - The absence of news is **NOT** treated as neutral sentiment.
  - Days without news are explicitly flagged with `news_comp_has_coverage_7d = 0.0`, `news_comp_has_coverage_30d = 0.0`, and `news_comp_days_since_article`, allowing gradient-boosted trees to separate "uncovered stocks" from "neutral news".

### News Coverage By Year (Trailing 30-Day Window):
| Year | Total Sessions | Sessions with Company News | Coverage (%) |
|---|---:|---:|---:|
| 2020 | 22,548 | 435 | 1.9% |
| 2021 | 23,457 | 72 | 0.3% |
| 2022 | 24,109 | 131 | 0.5% |
| 2023 | 24,319 | 133 | 0.6% |
| 2024 | 24,704 | 195 | 0.8% |
| 2025 | 24,310 | 1,189 | 4.9% |
| 2026 | 19,049 | 4,919 | 25.8% |

---

## 4. Common Evaluation Dataset (`2023–2026`)
To satisfy the mandate for a 100% fair, leakage-free comparison on identical test observations:
- **Test Observations:** 88,183
- **Distinct Tickers:** 101
- **Date Range:** 2023-01-02 to 2026-10-01
- **Evaluation Folds:** 4 annual expanding walk-forward rounds (2023, 2024, 2025, 2026).
