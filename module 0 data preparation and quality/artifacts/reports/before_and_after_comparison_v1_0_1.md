# InvestOPak Module 0 — Before-and-After Data Quality Report

## 1. Quality Gate Scorecards

> **Gate Policy**: Critical integrity or point-in-time leakage failures ALWAYS force `FAIL` regardless of aggregate numeric score.

| Dataset | Gate | Score (/100) | Completeness | Validity | Uniqueness | Consistency | Timeliness | Ref. Integrity | PIT Eligibility |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `market_ohlcv_kse100_cleaned_v101` | **WARN** | 99.98 | 100.00% | 100.00% | 100.00% | 99.89% | 100.00% | 100.00% | 100.00% |
| `technical_features_cleaned_v101` | **PASS** | 99.77 | 98.48% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| `fundamentals_statements_cleaned_v101` | **WARN** | 89.41 | 82.40% | 100.00% | 100.00% | 100.00% | 98.00% | 100.00% | 48.36% |
| `news_cleaned_v101` | **WARN** | 99.94 | 100.00% | 100.00% | 99.59% | 100.00% | 100.00% | 100.00% | 100.00% |
| `aligned_pit_feature_view_v101` | **WARN** | 99.91 | 99.42% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |

### Critical Failures & Warnings

- **`market_ohlcv_kse100_cleaned_v101` [WARN]**: Residual 745 postgresql-vs-sarmaaya close diffs >2% logged (down from 4,785).
- **`technical_features_cleaned_v101` [PASS]**: All quality gates passed.
- **`fundamentals_statements_cleaned_v101` [WARN]**: PIT-verified rows expanded from 318 to 1,426 (1,037 canonical unique); 1,172 pre-2015/unmatched statements remain UNKNOWN (excluded from strict PIT ML).
- **`news_cleaned_v101` [WARN]**: 99.26% of articles remain HEADLINE_ONLY.
- **`aligned_pit_feature_view_v101` [WARN]**: Market-day rows with verified PIT fundamentals expanded from 6,510 to 109,953.

## 2. Before-and-After Comparison Tables (Actual Measured Counts)

