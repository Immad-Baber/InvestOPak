# Phase 1 — Repository & News Dataset Audit Report

**Generated (UTC)**: `2026-11-17T19:42:52.597195+00:00`  
**Access Mode**: Strictly Read-Only (zero modifications to existing files or databases)

## 1. High-Level Metrics

| Metric | Value |
|---|---|
| Total Articles Loaded | **40,721** |
| Exact Unique Articles | **40,579** |
| Exact Duplicates Detected | 142 |
| Date Coverage | `2002-01-15T00:00:00+00:00` → `2026-11-17T00:00:00+00:00` (25 years) |
| Missing Full Article Body | 40,518 (99.5%) |
| Headline-Only Articles | 40,422 (99.27%) |
| Missing Publication Timestamps | 0 (0.0%) |
| Already Linked to PSX Tickers | 44 |
| Verified Human Sentiment Labels | **0** (Fine-tuning blocked until human annotation) |
| Unverified Lexicon/Rule Labels | 40,473 (Excluded from ground truth) |
| PSX Company Metadata Registry | 510 tickers (100 KSE-100, 100 named) |

## 2. Text Coverage Breakdown

- **HEADLINE_ONLY**: 40,422
- **FULL_TEXT**: 203
- **HEADLINE_AND_SUMMARY**: 96

## 3. Articles per News Source

| Source | Count |
|---|---|
| The Express Tribune | 26,605 |
| Profit by Pakistan Today | 12,994 |
| DAWN | 692 |
| Business Recorder | 212 |
| Dawn | 133 |
| Mettis Global | 55 |
| Dawn Business | 30 |

## 4. Articles per Year

| Year | Count |
|---|---|
| 2002 | 269 |
| 2003 | 97 |
| 2004 | 64 |
| 2005 | 20 |
| 2006 | 102 |
| 2007 | 93 |
| 2008 | 88 |
| 2009 | 18 |
| 2010 | 317 |
| 2011 | 475 |
| 2012 | 991 |
| 2013 | 823 |
| 2014 | 794 |
| 2015 | 1,009 |
| 2016 | 795 |
| 2017 | 1,304 |
| 2018 | 815 |
| 2019 | 1,304 |
| 2020 | 1,311 |
| 2021 | 786 |
| 2022 | 422 |
| 2023 | 1,293 |
| 2024 | 2,089 |
| 2025 | 9,067 |
| 2026 | 16,375 |

## 5. Preliminary Language Breakdown

- `en`: 40,721

## 6. Key Findings & Architectural Implications

- Discovered 40,721 total news rows across 4 primary read-only files (40,579 exact-unique).
- 99.27% of corpus rows are HEADLINE_ONLY (primarily sitemap-derived headlines); 203 rows contain full article body text. Module 2 explicitly tracks `text_coverage` to separate FULL_TEXT from HEADLINE_ONLY inference.
- 0 human-verified ground-truth sentiment labels exist in the raw repository (existing `sentiment_label` columns are unverified keyword/rule predictions and MUST NOT be treated as ground truth).
- Only 44 raw records contain explicit ticker symbols; Module 2's PSX Company & Ticker Linking engine will dramatically expand verified ticker coverage using the 510-ticker PSX registry.
- PostgreSQL (`investopak`) is reachable in read-only mode with 0 tables; SQLite (`investopak.db`) contains only `predictions` and `decisions` tables (no news tables). All real news resides in the read-only CSV/JSON/JSONL datasets.
