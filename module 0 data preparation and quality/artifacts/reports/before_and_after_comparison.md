# InvestOPak Module 0 — Before-and-After Data Quality Report

## 1. Quality Gate Scorecards

> **Gate Policy**: Critical integrity or point-in-time leakage failures ALWAYS force `FAIL` regardless of aggregate numeric score.

| Dataset | Gate | Score (/100) | Completeness | Validity | Uniqueness | Consistency | Timeliness | Ref. Integrity | PIT Eligibility |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `market_ohlcv_kse100_cleaned` | **WARN** | 99.98 | 100.00% | 100.00% | 100.00% | 99.90% | 100.00% | 100.00% | 100.00% |
| `technical_features_cleaned` | **WARN** | 99.78 | 98.54% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| `fundamentals_statements_cleaned` | **WARN** | 82.45 | 82.27% | 100.00% | 100.00% | 93.23% | 95.00% | 100.00% | 10.82% |
| `news_cleaned` | **WARN** | 99.94 | 100.00% | 100.00% | 99.59% | 100.00% | 100.00% | 100.00% | 100.00% |
| `aligned_pit_feature_view` | **WARN** | 99.92 | 99.45% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |

### Critical Failures & Warnings

- **`market_ohlcv_kse100_cleaned` [WARN]**: 4785 cross-source close discrepancies >2% vs stock_prices_clean.csv logged in conflicts table.
- **`technical_features_cleaned` [WARN]**: Existing source `psx_technical_indicators_dataset.csv` had warm-up violations {'sma_20': 380, 'sma_50': 980, 'sma_200': 3980, 'rsi_14': 0, 'atr_14': 0}; remediated in Module 0 recomputed table.
- **`fundamentals_statements_cleaned` [WARN]**: Only 318/2939 statement rows have verified publication timestamps; unverified rows excluded from strict PIT features.; Quarantined 262 erroneous rows (SBP entity mismatches & empty shells).
- **`news_cleaned` [WARN]**: 99.26% of articles are HEADLINE_ONLY (body text unavailable in scraped sitemap archives).
- **`aligned_pit_feature_view` [WARN]**: Verified PIT fundamental features cover 6,510/235,849 market-day rows until additional official filing dates are verified.

## 2. Before-and-After Comparison Tables (Actual Measured Counts)

### Category A — Historical PSX Market OHLCV (KSE-100 True OHLCV)

| Metric | Before | After | Disposition |
|---|---:|---:|---|
| Total rows | 249,767 | 235,849 | Standardized & validated |
| Exact duplicate rows | 0 | 0 | Deduplicated (1 canonical kept) |
| Invalid OHLCV / filename-symbol rows | 0 | 0 | Quarantined with source & reason |
| Conflicting ticker-date rows | 13,918 | 0 | Quarantined to conflicts table |
| Flagged market anomalies | 4,735 | {'VERIFIED_VALID': 2442, 'NEEDS_REVIEW': 1820, 'SUSPECTED_ERROR': 473} | Classified, NOT blindly deleted |
| Point-in-time eligible rows | Timezone-naive | 235,849 | Tagged POST_CLOSE (+05:00) |

### Category B — Technical Indicators

| Metric | Before | After | Disposition |
|---|---:|---:|---|
| Warm-up NaN violations (SMA20/50/200) | {'sma_20': 380, 'sma_50': 980, 'sma_200': 3980, 'rsi_14': 0, 'atr_14': 0} | {'sma_20': 0, 'sma_50': 0, 'sma_200': 0, 'rsi_14': 0, 'atr_14': 0} | Corrected in Module 0 recomputed table |
| Infinite values | 0 | 0 | Verified zero infinities |
| Future-price leakage test | Unverified | PASSED=True | Perturbation-verified strictly causal |

### Category C — Fundamental Financial Statements

| Metric | Before | After | Disposition |
|---|---:|---:|---|
| Total statement rows | 3,206 | 2,939 | Standardized to PKR_MILLIONS |
| Duplicate statement rows | 5 | 0 | Deduplicated keeping verified provenance |
| Invalid / SBP-misattributed / empty shells | 262 | 0 | Quarantined (e.g. ABL vs S.G. Allied Businesses) |
| Point-in-time eligible (verified pub date) | Mixed / unseparated | 318 | Isolated into strict PIT feature table |

### Category D — Financial News Corpus

| Metric | Before | After | Disposition |
|---|---:|---:|---|
| Total raw news rows | 40,721 | 40,662 | Cleaned preserving financial tokens |
| Invalid / boilerplate / empty rows | 59 | 0 | Quarantined |
| Exact + near-duplicate syndicated rows | 166 | 40,496 canonical clusters | Mapped in news_duplicate_mapping.parquet |
| Point-in-time eligible rows | Mixed / naive dates | 40,662 | Normalized to PKT (+05:00) |

