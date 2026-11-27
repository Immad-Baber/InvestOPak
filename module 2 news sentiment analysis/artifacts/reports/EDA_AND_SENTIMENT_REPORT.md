# PSX News Data — Unified EDA & Sentiment Analysis Report

## 1. Unified Dataset Summary
- **Canonical Deduplicated Corpus**: `40,496` articles (from `40,721` raw rows across 4 primary sources)
- **Unified CSV Export**: `unified_news_corpus.csv` (`40,496` rows)
- **Date Range (UTC)**: `2002-01-14 19:00:00+00:00` to `2026-11-16 19:04:30+00:00`
- **Languages**: `{'en': np.int64(40493), 'UNKNOWN': np.int64(3)}`
- **Distinct PSX Tickers Linked**: `132`

## 2. Exploratory Data Analysis (EDA)
### 2.1 Headline Length Statistics
- **Character length**: mean=`58.7`, median=`57.0`, min=`15`, max=`180`
- **Word count**: mean=`9.4`, median=`9.0`, min=`3`, max=`34`

### 2.2 Text Coverage & Scope
| Text Coverage | Articles | Share | Mean Confidence |
|---|---:|---:|---:|
| `FULL_TEXT` | 139 | 0.34% | 0.7890 |
| `HEADLINE_AND_SUMMARY` | 96 | 0.24% | 0.8565 |
| `HEADLINE_ONLY` | 40,261 | 99.42% | 0.7954 |

| Article Scope | Articles | Share |
|---|---:|---:|
| `OTHER` | 30,767 | 75.98% |
| `MARKET_WIDE` | 6,670 | 16.47% |
| `SECTOR_WIDE` | 1,840 | 4.54% |
| `COMPANY_SPECIFIC` | 1,219 | 3.01% |

### 2.3 Source Distribution & Sentiment
| Source | Total | Positive | Neutral | Negative |
|---|---:|---:|---:|---:|
| The Express Tribune | 26,477 | 4,980 | 12,852 | 8,645 |
| Profit by Pakistan Today | 12,968 | 3,904 | 5,651 | 3,413 |
| DAWN | 692 | 43 | 428 | 221 |
| Business Recorder | 205 | 64 | 59 | 82 |
| Dawn | 69 | 17 | 23 | 29 |
| Mettis Global | 55 | 19 | 22 | 14 |
| Dawn Business | 30 | 7 | 11 | 12 |

## 3. Full-Corpus FinBERT Sentiment Analysis
- **Model**: `ProsusAI/finbert` (`finbert_prosusai_v1`)
- **Mean Confidence**: `0.7955` (median: `0.8389`)
- **Overall Sentiment**: `NEUTRAL`=19,046 (47.0%), `NEGATIVE`=12,416 (30.7%), `POSITIVE`=9,034 (22.3%)

### 3.1 Top 15 PSX Tickers by Coverage
| Ticker | Total Articles | 30d Rolling Sentiment | 30d Pos | 30d Neg | 30d Neu |
|---|---:|---:|---:|---:|---:|
| `OGDC` | 146 | 0.3657 | 2 | 0 | 3 |
| `PIAA` | 138 | 0.3829 | 2 | 1 | 1 |
| `SYS` | 131 | -0.0892 | 2 | 2 | 3 |
| `KEL` | 94 | 0.3354 | 1 | 0 | 1 |
| `SNGP` | 49 | -0.1783 | 1 | 1 | 0 |
| `PTC` | 40 | -0.0737 | 1 | 1 | 0 |
| `MARI` | 34 | 0.7465 | 2 | 0 | 1 |
| `AHCL` | 27 | 0.0000 | 0 | 0 | 0 |
| `BOP` | 20 | 0.2319 | 1 | 0 | 3 |
| `BAFL` | 20 | -0.0235 | 0 | 0 | 2 |
| `LUCK` | 19 | 0.3636 | 1 | 1 | 1 |
| `ATRL` | 17 | -0.6833 | 1 | 2 | 0 |
| `PSX` | 17 | 0.3718 | 7 | 1 | 5 |
| `PPL` | 17 | 0.0000 | 0 | 0 | 0 |
| `INDU` | 15 | -0.8171 | 0 | 1 | 0 |

### 3.2 Top Event Categories
| Event Category | Count |
|---|---:|
| `OTHER_UNKNOWN` | 35,396 |
| `GOVERNMENT_POLICY` | 1,254 |
| `SECTOR_WIDE_DEVELOPMENT` | 898 |
| `REGULATORY_DEVELOPMENT` | 871 |
| `EARNINGS_ANNOUNCEMENT` | 463 |
| `GENERAL_MARKET_NEWS` | 455 |
| `MERGER_ACQUISITION` | 423 |
| `DEBT_FINANCING` | 375 |
| `LITIGATION_LEGAL_RISK` | 323 |
| `INTEREST_RATE_MONETARY_POLICY` | 146 |
| `CONTRACT_PROJECT` | 118 |
| `PROFIT_INCREASE` | 75 |
| `DIVIDEND_ANNOUNCEMENT` | 48 |
| `PROFIT_DECLINE` | 27 |
| `MANAGEMENT_CHANGE` | 16 |

## 4. 250-Article Manual Labeling & Evaluation Status
- **250-Article Blind Annotation Sheet**: `eval_v101_annotator_1.csv` (`250` rows)
- **Currently Labeled**: `0` / `250`
- **Interactive CLI Labeling Helper**: Run `label_cli.py` to label articles one-by-one with instant auto-save after every entry.
- **Evaluation Status**: `WAITING_FOR_HUMAN_ANNOTATIONS` (model predictions are NOT treated as human ground truth).

## 5. Generated Charts
- `eda_charts/articles_by_year.png`
- `eda_charts/articles_by_source.png`
- `eda_charts/sentiment_overview.png`
- `eda_charts/top_psx_tickers_sentiment.png`
