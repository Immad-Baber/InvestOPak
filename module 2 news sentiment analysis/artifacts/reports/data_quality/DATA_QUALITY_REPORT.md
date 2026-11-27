# Module 2 news corpus: EDA and data-quality report

Generated 2026-11-27 16:34 UTC from `processed_articles.parquet` (40,496 articles, 2002-01-15 to 2026-11-17).

## Checks

| Check | Value | Status |
|---|---|---|
| Time balance (share of articles in the last 2 years) | 62.6% | WARN |
| Years with < 100 articles | 2003, 2004, 2005, 2006, 2007, 2008, 2009 | WARN |
| Source names that differ only by case/suffix (e.g. DAWN vs Dawn) | 2 | WARN |
| Articles with full body text | 0.3% | FAIL |
| Headlines that look rebuilt from URL slugs | 96.9% | FAIL |
| Headlines with encoding debris (%e2, â€) | 342 | FAIL |
| Duplicate headlines after de-duplication | 0 | PASS |
| Headlines with <= 4 words (often truncated slugs) | 2.9% | PASS |
| Timestamps with no time of day (date only) | 99.3% | WARN |
| Missing publication timestamps | 0 | PASS |
| Timestamps in the future (would break point-in-time rules) | 0 | PASS |
| Articles not about the PSX / economy (scope OTHER) | 76.0% | FAIL |
| Articles linked to at least one PSX ticker | 3.0% | INFO |
| eval_v101_adjudication_master.csv: second annotator present | no | WARN |
| psx_300_training_labeling_sheet.csv: rows that are also in the 250 holdout | 10 | FAIL |
| psx_300_training_labeling_sheet.csv: labels identical to model labels | 100% | FAIL |

## Label sets

| File | Labelled rows | Class counts | Overlap with holdout | Agreement with model label | Two annotators |
|---|---|---|---|---|---|
| eval_v101_adjudication_master.csv | 250 | {'POSITIVE': 89, 'NEUTRAL': 88, 'NEGATIVE': 73} | 0 |  | no |
| psx_fresh_test_300_labeling_sheet.csv | 0 | {} | 0 |  |  |
| psx_300_training_labeling_sheet.csv | 300 | {'NEUTRAL': 100, 'NEGATIVE': 100, 'POSITIVE': 100} | 10 | 100% |  |

## Charts

### Articles per year

![Articles per year](articles_per_year.png)

### Articles by source

![Articles by source](articles_by_source.png)

### Text coverage

![Text coverage](text_coverage.png)

### Headline length

![Headline length](headline_length.png)

### Top linked tickers

![Top linked tickers](top_tickers.png)

### Sentiment over time

![Sentiment over time](sentiment_over_time.png)
