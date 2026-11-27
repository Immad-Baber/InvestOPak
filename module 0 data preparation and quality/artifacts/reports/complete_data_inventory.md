# InvestOPak Module 0 — Complete Repository Data Inventory

**Generated (UTC)**: `2026-11-18T08:53:43.606739+00:00`  
**Access Mode**: Strictly Read-Only (zero source mutations)

## 1. Executive Totals
- **Individual Data Files Discovered**: 255
- **Multi-File Collection Folders Discovered**: 14
- **Core Datasets Deeply Profiled**: 62
- **Database Tables Inspected**: 41 (SQLite: 3, PostgreSQL: 38)

## 2. Summary by Dataset Category

| Category | Profiled Datasets | Total Rows | Total Size (MB) |
|---|---:|---:|---:|
| Category A — Historical PSX Market Data | 9 | 3,006,014 | 124.02 |
| Category B — Technical Analysis Data | 1 | 110,816 | 29.35 |
| Category C — Fundamental Financial Data | 12 | 11,001 | 20.18 |
| Category C/E — Exchange Announcements & Filings | 5 | 50,638 | 5.68 |
| Category D — Financial News Data | 13 | 109,238 | 27.43 |
| Category E — Company Reference Data | 13 | 4,509 | 0.50 |
| Category F — Existing Derived Datasets | 9 | 169,087 | 56.40 |

## 3. Deeply Profiled Datasets

| Dataset | Category | Stage | Format | Rows | Cols | Date Range | Tickers | Missing % | Dups | TZ-Aware | Historical ML Safety |
|---|---|---|---|---:|---:|---|---:|---:|---:|---|---|
| `stock_prices_clean.csv` | Category A | DERIVED | `.csv` | 475,244 | 8 | 2002-01-01 → 2026-10-13 | 100 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `stock_price_history.csv.gz` | Category A | UNKNOWN | `.csv.gz` | 477,642 | 11 | 2002-01-01 → 2026-11-17 | 100 | 27.27 | 0 | Yes | `YES_WITH_VALIDATION` |
| `kse100_stocks_historical_2002_2026.csv` | Category A | UNKNOWN | `.csv` | 475,244 | 6 | 2002-01-01 → 2026-10-13 | 100 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `market_indices_clean.csv` | Category A | DERIVED | `.csv` | 6,127 | 9 | 2002-01-01 → 2026-10-13 | 1 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `kse100_index_history_2002_2026.csv` | Category A | UNKNOWN | `.csv` | 6,127 | 5 | 2002-01-01 → 2026-10-13 | 1 | 0.01 | 0 | No | `YES_WITH_VALIDATION` |
| `Sarmaaya_All_Historical_Data.csv` | Category A | RAW | `.csv` | 1,561,554 | 6 | 2002-01-01 → 2006-12-04 | 0 | 0.0 | 474 | No | `NO_MISSING_TICKER_IDENTIFIER` |
| `corporate_payouts_clean.csv` | Category A | DERIVED | `.csv` | 1,727 | 7 | 2001-01-01 → 2026-10-22 | 93 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `kse100_corporate_payouts_2001_2026.csv` | Category A | UNKNOWN | `.csv` | 2,336 | 9 | 2001-01-01 → 2026-10-22 | 93 | 0.0 | 609 | No | `YES_WITH_VALIDATION` |
| `corporate_actions_master.csv` | Category A | UNKNOWN | `.csv` | 13 | 6 | 2019-11-04 → 2026-11-12 | 10 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `psx_technical_indicators_dataset.csv` | Category B | DERIVED | `.csv` | 110,816 | 35 | 2000-08-15 → 2026-10-13 | 20 | 0.06 | 0 | No | `NO_WARMUP_DISTORTION` |
| `kse100_fundamentals_historical_2005_2026.csv` | Category C | UNKNOWN | `.csv` | 1,397 | 49 | 2005-06-30 → 2026-06-30 | 88 | 28.32 | 0 | No | `NO_UNVERIFIED_PUBLICATION_DATES` |
| `company_financials_clean.csv` | Category C | DERIVED | `.csv` | 1,397 | 49 | 2005-06-30 → 2026-06-30 | 88 | 28.32 | 0 | No | `NO_UNVERIFIED_PUBLICATION_DATES` |
| `financial_statements_audited_timestamps.csv` | Category C | UNKNOWN | `.csv` | 867 | 23 | 2010-06-30 → 2027-09-30 | 142 | 35.1 | 0 | No | `PARTIAL_VERIFIED_ROWS_ONLY` |
| `financial_statements_master.csv` | Category C | UNKNOWN | `.csv` | 867 | 17 | 2010-06-30 → 2027-09-30 | 142 | 47.49 | 0 | No | `YES_WITH_VALIDATION` |
| `kse100_financial_ratios.csv` | Category C | UNKNOWN | `.csv` | 543 | 24 | N/A | 99 | 51.14 | 0 | No | `NO_UNVERIFIED_PUBLICATION_DATES` |
| `kse100_fundamentals_annual.csv` | Category C | UNKNOWN | `.csv` | 543 | 28 | 2021-06-30 → 2026-06-30 | 99 | 7.81 | 0 | No | `NO_UNVERIFIED_PUBLICATION_DATES` |
| `kse100_fundamentals_quarterly.csv` | Category C | UNKNOWN | `.csv` | 399 | 18 | 2022-09-30 → 2026-06-30 | 100 | 9.52 | 0 | No | `NO_UNVERIFIED_PUBLICATION_DATES` |
| `sarmaya_daily_universe.parquet` | Category C | DERIVED | `.parquet` | 4,988 | 6 | 2026-11-02 → 2026-11-16 | 505 | 0.0 | 0 | No | `NO_UNVERIFIED_PUBLICATION_DATES` |
| `master_news_corpus_complete.csv` | Category D | UNKNOWN | `.csv` | 40,430 | 19 | 2002-01-15 → 2026-11-17 | 7 | 24.82 | 0 | No | `YES_WITH_VALIDATION` |
| `news_articles_clean.csv` | Category D | DERIVED | `.csv` | 184 | 7 | 2002-06-14 → 2026-10-16 | 0 | 3.26 | 0 | Yes | `YES_WITH_VALIDATION` |
| `financial_news.csv` | Category D | UNKNOWN | `.csv` | 184 | 8 | 2002-06-15 → 2026-10-13 | 0 | 2.85 | 0 | No | `YES_WITH_VALIDATION` |
| `financial_news_historical_2002_2026.csv` | Category D | UNKNOWN | `.csv` | 64 | 8 | 2002-06-15 → 2024-06-15 | 0 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `live_news_cache.json` | Category D | CACHED | `.json` | 43 | 18 | 2026-11-13 → 2026-11-16 | 0 | 0.0 | 0 | Yes | `YES_WITH_VALIDATION` |
| `companies_clean.csv` | Category E | DERIVED | `.csv` | 100 | 8 | N/A | 100 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `psx_companies_directory.csv` | Category E | UNKNOWN | `.csv` | 100 | 13 | N/A | 100 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `kse100_constituents.csv` | Category E | UNKNOWN | `.csv` | 100 | 7 | 2026-10-13 → 2026-10-13 | 100 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `stock_sectors.json` | Category D | UNKNOWN | `.json` | 508 | 2 | N/A | 0 | N/A | N/A | No | `REFERENCE_OR_CACHE_ONLY` |
| `v3_verified_universe_dataset.parquet` | Category F | DERIVED | `.parquet` | 128,647 | 58 | 2020-09-30 → 2026-10-05 | 111 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `combined_universe_dataset.parquet` | Category F | DERIVED | `.parquet` | 37,418 | 66 | 2000-08-15 → 2026-10-02 | 7 | 2.6 | 0 | No | `YES_WITH_VALIDATION` |
| `processed_articles.parquet` | Category F | DERIVED | `.parquet` | 3,000 | 21 | 2002-03-19 → 2026-11-16 | 0 | 0.0 | 0 | Yes | `YES_WITH_VALIDATION` |
| `market_data.json` | Category F | UNKNOWN | `.json` | 4 | 2 | N/A | 0 | N/A | N/A | No | `REFERENCE_OR_CACHE_ONLY` |
| `poc_results.json` | Category F | DERIVED | `.json` | 4 | 2 | N/A | 0 | N/A | N/A | No | `REFERENCE_OR_CACHE_ONLY` |
| `metric_comparison_results.json` | Category F | UNKNOWN | `.json` | 4 | 2 | N/A | 0 | N/A | N/A | No | `REFERENCE_OR_CACHE_ONLY` |
| `corporate_announcements_clean.csv` | Category C/E | DERIVED | `.csv` | 20,884 | 7 | N/A | 100 | 8.53 | 0 | No | `NO_UNVERIFIED_PUBLICATION_DATES` |
| `sbp_fsa_archive_2005_2023.xlsx` | Category C | RAW | `.xlsx` | 0 | 0 | N/A | 0 | N/A | N/A | No | `NO_RAW_EXCEL_NEEDS_EXTRACTION_AND_PIT_AUDIT` |
| `sbp_fsa_financial_sector_2021_2025.xlsx` | Category C | RAW | `.xlsx` | 0 | 0 | N/A | 0 | N/A | N/A | No | `NO_RAW_EXCEL_NEEDS_EXTRACTION_AND_PIT_AUDIT` |
| `sbp_fsa_nfc_fy20_fy25.xlsx` | Category C | RAW | `.xlsx` | 0 | 0 | N/A | 0 | N/A | N/A | No | `NO_RAW_EXCEL_NEEDS_EXTRACTION_AND_PIT_AUDIT` |
| `sbp_fsaq_mar_26.xlsx` | Category C | RAW | `.xlsx` | 0 | 0 | N/A | 0 | N/A | N/A | No | `NO_RAW_EXCEL_NEEDS_EXTRACTION_AND_PIT_AUDIT` |
| `investify_announcements.csv.gz` | Category C/E | UNKNOWN | `.csv.gz` | 3,909 | 20 | N/A | 100 | 18.93 | 0 | No | `NO_UNVERIFIED_PUBLICATION_DATES` |
| `sarmaaya_announcements.csv.gz` | Category C/E | UNKNOWN | `.csv.gz` | 21,525 | 7 | N/A | 100 | 0.0 | 0 | No | `NO_UNVERIFIED_PUBLICATION_DATES` |
| `filing_document_links.csv.gz` | Category C/E | UNKNOWN | `.csv.gz` | 3,909 | 11 | N/A | 100 | 1.45 | 0 | No | `NO_UNVERIFIED_PUBLICATION_DATES` |
| `original_document_index.csv` | Category C/E | UNKNOWN | `.csv` | 411 | 14 | N/A | 100 | 10.71 | 0 | No | `NO_UNVERIFIED_PUBLICATION_DATES` |
| `master_news_corpus.parquet` | Category D | UNKNOWN | `.parquet` | 40,430 | 19 | 2002-01-15 → 2026-11-17 | 8 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `news_entities_clean.csv` | Category D | DERIVED | `.csv` | 708 | 4 | N/A | 0 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `psx_sector_and_stock_news.parquet` | Category D | UNKNOWN | `.parquet` | 7,928 | 19 | 2002-01-29 → 2026-11-17 | 8 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `psx_sector_and_stock_news_complete.csv` | Category D | UNKNOWN | `.csv` | 7,928 | 19 | 2002-01-29 → 2026-11-17 | 7 | 20.05 | 0 | No | `YES_WITH_VALIDATION` |
| `sector_sentiment_daily.csv` | Category D | UNKNOWN | `.csv` | 1,849 | 9 | 2002-03-20 → 2026-11-17 | 0 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `sector_sentiment_daily.parquet` | Category D | UNKNOWN | `.parquet` | 4,491 | 9 | 2002-01-29 → 2026-11-17 | 0 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `sector_sentiment_daily_complete.csv` | Category D | UNKNOWN | `.csv` | 4,491 | 9 | 2002-01-29 → 2026-11-17 | 0 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `corporate_action_coverage.csv` | Category E | UNKNOWN | `.csv` | 10 | 2 | N/A | 10 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `financial_statement_coverage.csv` | Category E | UNKNOWN | `.csv` | 150 | 7 | N/A | 150 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `historical_price_coverage.csv` | Category E | UNKNOWN | `.csv` | 847 | 9 | N/A | 847 | 0.39 | 0 | No | `YES_WITH_VALIDATION` |
| `missing_data_inventory.csv` | Category E | UNKNOWN | `.csv` | 998 | 4 | N/A | 599 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `psx_initial_audit_matrix.csv` | Category E | UNKNOWN | `.csv` | 866 | 18 | N/A | 866 | 45.41 | 0 | No | `YES_WITH_VALIDATION` |
| `psx_universe_coverage.csv` | Category E | DERIVED | `.csv` | 866 | 17 | N/A | 866 | 1.6 | 0 | No | `YES_WITH_VALIDATION` |
| `source_comparison.csv` | Category E | UNKNOWN | `.csv` | 20 | 13 | N/A | 20 | 23.08 | 0 | No | `YES_WITH_VALIDATION` |
| `source_provenance.csv` | Category E | UNKNOWN | `.csv` | 5 | 8 | N/A | 0 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `v3_daily_portfolio_equity.csv` | Category E | UNKNOWN | `.csv` | 297 | 9 | 2025-07-28 → 2026-10-02 | 0 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `v3_trade_ledger.csv` | Category E | UNKNOWN | `.csv` | 150 | 15 | N/A | 47 | 0.0 | 0 | No | `YES_WITH_VALIDATION` |
| `paper_equity_curve.csv` | Category F | UNKNOWN | `.csv` | 0 | 8 | N/A | 0 | N/A | N/A | No | `EMPTY` |
| `paper_trade_ledger.csv` | Category F | UNKNOWN | `.csv` | 0 | 13 | N/A | 0 | N/A | N/A | No | `EMPTY` |
| `prediction_ledger.csv` | Category F | UNKNOWN | `.csv` | 10 | 14 | N/A | 10 | 28.57 | 0 | No | `YES_WITH_VALIDATION` |

## 4. Critical Audit Notes & ML Safety Flags

- **`stock_prices_clean.csv`** (`YES_WITH_VALIDATION`): 100.0% of rows are flat O=H=L=C bars (close-only source; unsuitable for ATR/intraday range indicators).
- **`market_indices_clean.csv`** (`YES_WITH_VALIDATION`): 100.0% of rows are flat O=H=L=C bars (close-only source; unsuitable for ATR/intraday range indicators).
- **`Sarmaaya_All_Historical_Data.csv`** (`NO_MISSING_TICKER_IDENTIFIER`): Deep stats profiled on first 200,000 of 1,561,554 rows. | No ticker/symbol column present; cannot attribute rows to individual PSX stocks.
- **`psx_technical_indicators_dataset.csv`** (`NO_WARMUP_DISTORTION`): sma_200 is non-NaN on row 0 (min_periods=1 distortion during warm-up period).
- **`kse100_fundamentals_historical_2005_2026.csv`** (`NO_UNVERIFIED_PUBLICATION_DATES`): Contains period_end_date only without verified publication timestamp; unsafe for strict PIT ML.
- **`company_financials_clean.csv`** (`NO_UNVERIFIED_PUBLICATION_DATES`): Contains period_end_date only without verified publication timestamp; unsafe for strict PIT ML.
- **`financial_statements_audited_timestamps.csv`** (`PARTIAL_VERIFIED_ROWS_ONLY`): Contains 332/867 verified publication timestamps; unverified rows must be excluded from strict PIT ML.
- **`kse100_financial_ratios.csv`** (`NO_UNVERIFIED_PUBLICATION_DATES`): Contains period_end_date only without verified publication timestamp; unsafe for strict PIT ML.
- **`kse100_fundamentals_annual.csv`** (`NO_UNVERIFIED_PUBLICATION_DATES`): Contains period_end_date only without verified publication timestamp; unsafe for strict PIT ML.
- **`kse100_fundamentals_quarterly.csv`** (`NO_UNVERIFIED_PUBLICATION_DATES`): Contains period_end_date only without verified publication timestamp; unsafe for strict PIT ML.
- **`sarmaya_daily_universe.parquet`** (`NO_UNVERIFIED_PUBLICATION_DATES`): Contains period_end_date only without verified publication timestamp; unsafe for strict PIT ML.
- **`master_news_corpus_complete.csv`** (`YES_WITH_VALIDATION`): Pre-existing sentiment_label is rule/model-generated, NOT human-verified ground truth. | Publication dates are date-only / timezone-naive; normalize to Asia/Karachi (+05:00).
- **`financial_news.csv`** (`YES_WITH_VALIDATION`): Publication dates are date-only / timezone-naive; normalize to Asia/Karachi (+05:00).
- **`financial_news_historical_2002_2026.csv`** (`YES_WITH_VALIDATION`): Publication dates are date-only / timezone-naive; normalize to Asia/Karachi (+05:00).
- **`v3_verified_universe_dataset.parquet`** (`YES_WITH_VALIDATION`): Derived/model-generated dataset; audit lineage and leakage before reuse.
- **`combined_universe_dataset.parquet`** (`YES_WITH_VALIDATION`): Derived/model-generated dataset; audit lineage and leakage before reuse.
- **`processed_articles.parquet`** (`YES_WITH_VALIDATION`): Derived/model-generated dataset; audit lineage and leakage before reuse.
- **`corporate_announcements_clean.csv`** (`NO_UNVERIFIED_PUBLICATION_DATES`): Contains period_end_date only without verified publication timestamp; unsafe for strict PIT ML.
- **`sbp_fsa_archive_2005_2023.xlsx`** (`NO_RAW_EXCEL_NEEDS_EXTRACTION_AND_PIT_AUDIT`): Raw multi-sheet Excel archive; lacks verified publication timestamps.
- **`sbp_fsa_financial_sector_2021_2025.xlsx`** (`NO_RAW_EXCEL_NEEDS_EXTRACTION_AND_PIT_AUDIT`): Raw multi-sheet Excel archive; lacks verified publication timestamps.
- **`sbp_fsa_nfc_fy20_fy25.xlsx`** (`NO_RAW_EXCEL_NEEDS_EXTRACTION_AND_PIT_AUDIT`): Raw multi-sheet Excel archive; lacks verified publication timestamps.
- **`sbp_fsaq_mar_26.xlsx`** (`NO_RAW_EXCEL_NEEDS_EXTRACTION_AND_PIT_AUDIT`): Raw multi-sheet Excel archive; lacks verified publication timestamps.
- **`investify_announcements.csv.gz`** (`NO_UNVERIFIED_PUBLICATION_DATES`): Contains period_end_date only without verified publication timestamp; unsafe for strict PIT ML.
- **`sarmaaya_announcements.csv.gz`** (`NO_UNVERIFIED_PUBLICATION_DATES`): Contains period_end_date only without verified publication timestamp; unsafe for strict PIT ML.
- **`filing_document_links.csv.gz`** (`NO_UNVERIFIED_PUBLICATION_DATES`): Contains period_end_date only without verified publication timestamp; unsafe for strict PIT ML.
- **`original_document_index.csv`** (`NO_UNVERIFIED_PUBLICATION_DATES`): Contains period_end_date only without verified publication timestamp; unsafe for strict PIT ML.
- **`master_news_corpus.parquet`** (`YES_WITH_VALIDATION`): Pre-existing sentiment_label is rule/model-generated, NOT human-verified ground truth. | Publication dates are date-only / timezone-naive; normalize to Asia/Karachi (+05:00).
- **`news_entities_clean.csv`** (`YES_WITH_VALIDATION`): Publication dates are date-only / timezone-naive; normalize to Asia/Karachi (+05:00).
- **`psx_sector_and_stock_news.parquet`** (`YES_WITH_VALIDATION`): Pre-existing sentiment_label is rule/model-generated, NOT human-verified ground truth. | Publication dates are date-only / timezone-naive; normalize to Asia/Karachi (+05:00).
- **`psx_sector_and_stock_news_complete.csv`** (`YES_WITH_VALIDATION`): Pre-existing sentiment_label is rule/model-generated, NOT human-verified ground truth. | Publication dates are date-only / timezone-naive; normalize to Asia/Karachi (+05:00).
- **`sector_sentiment_daily.csv`** (`YES_WITH_VALIDATION`): Publication dates are date-only / timezone-naive; normalize to Asia/Karachi (+05:00).
- **`sector_sentiment_daily.parquet`** (`YES_WITH_VALIDATION`): Publication dates are date-only / timezone-naive; normalize to Asia/Karachi (+05:00).
- **`sector_sentiment_daily_complete.csv`** (`YES_WITH_VALIDATION`): Publication dates are date-only / timezone-naive; normalize to Asia/Karachi (+05:00).
- **`prediction_ledger.csv`** (`YES_WITH_VALIDATION`): Derived/model-generated dataset; audit lineage and leakage before reuse.

## 5. Multi-File Collection Folders

| Folder | Category | Files | Size (MB) | Provenance |
|---|---|---:|---:|---|
| `stocks` | Category A | 537 | 167.41 | UNKNOWN |
| `prices` | Category A | 847 | 160.57 | InvestOPak Module 1 Feature Pipeline |
| `prices` | Category A | 847 | 160.57 | InvestOPak Module 1 Feature Pipeline |
| `individual_stocks_history` | Category A | 822 | 159.82 | UNKNOWN |
| `pypsx_ohlcv` | Category A | 21 | 1.55 | PyPSX Exchange API |
| `yearly_market_dumps` | Category A | 25 | 0.76 | UNKNOWN |
| `sarmaya_company_profiles` | Category C | 50 | 0.01 | Sarmaaya.pk API / Historical Dump |
| `psx_dps_announcements` | Category C/E | 150 | 0.32 | PSX Data Portal (dps.psx.com.pk) |
| `original_documents` | Category C/E | 368 | 1177.26 | UNKNOWN |
| `raw_scraped_archives` | Category D | 10 | 11.44 | UNKNOWN |
| `psx_portal` | Category F | 150 | 0.32 | PSX Data Portal (dps.psx.com.pk) |
| `sarmaya` | Category F | 52 | 1.04 | Sarmaaya.pk API / Historical Dump |
| `psx_portal` | Category F | 150 | 0.32 | PSX Data Portal (dps.psx.com.pk) |
| `sarmaya` | Category F | 52 | 1.04 | Sarmaaya.pk API / Historical Dump |
