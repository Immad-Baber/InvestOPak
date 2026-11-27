# InvestOPak Module 2 — Pipeline Execution & Evaluation Report

**Generated (UTC)**: `2026-11-27T17:46:16.804341+00:00`  
**Model Used**: `finbert_prosusai_v1` (`ProsusAI/finbert`) + `psx_financial_lexicon_v1` baseline  
**Fine-Tuning Status**: `BLOCKED_INSUFFICIENT_VERIFIED_LABELS` — Verified label file not found: D:\psx prototype\PSX-prototype-\module 2 news sentiment analysis\artifacts\labels\psx_training_verified_labels.csv

## 1. Corpus & Preprocessing Summary
- Total raw articles loaded (read-only): **40,721**
- Valid articles: **40,670** (invalid/boilerplate filtered: 51)
- Exact duplicates detected: **82**
- Near-duplicate syndicated copies clustered: **96**
- Unique canonical story clusters: **40,492**
- Languages detected: `{'en': 40651, 'UNKNOWN': 19}`

## 2. PSX Company Linking & Coverage
- Distinct PSX tickers matched across full corpus: **132**
- Scope distribution: `{'MARKET_WIDE': 6676, 'OTHER': 30888, 'SECTOR_WIDE': 1842, 'COMPANY_SPECIFIC': 1086}`
- Companies with point-in-time aggregated sentiment: **132**

## 3. FinBERT Batch Sentiment Results
- Articles processed by `ProsusAI/finbert`: **40,492** (failed: 0)
- Sentiment distribution: `{'NEGATIVE': 12417, 'POSITIVE': 9034, 'NEUTRAL': 19041}`
- By text coverage: `{'FULL_TEXT': {'count': 139, 'sentiment_dist': {'NEGATIVE': 59, 'POSITIVE': 39, 'NEUTRAL': 41}, 'mean_confidence': 0.789}, 'HEADLINE_AND_SUMMARY': {'count': 84, 'sentiment_dist': {'NEUTRAL': 16, 'POSITIVE': 30, 'NEGATIVE': 38}, 'mean_confidence': 0.862}, 'HEADLINE_ONLY': {'count': 40269, 'sentiment_dist': {'NEGATIVE': 12320, 'POSITIVE': 8965, 'NEUTRAL': 18984}, 'mean_confidence': 0.7954}}`

## 4. Event Classification Distribution (Processed Slice)

| Event Category | Count |
|---|---|
| `OTHER_UNKNOWN` | 35,394 |
| `GOVERNMENT_POLICY` | 1,254 |
| `SECTOR_WIDE_DEVELOPMENT` | 898 |
| `REGULATORY_DEVELOPMENT` | 871 |
| `EARNINGS_ANNOUNCEMENT` | 463 |
| `GENERAL_MARKET_NEWS` | 454 |
| `MERGER_ACQUISITION` | 423 |
| `DEBT_FINANCING` | 374 |
| `LITIGATION_LEGAL_RISK` | 323 |
| `INTEREST_RATE_MONETARY_POLICY` | 146 |
| `CONTRACT_PROJECT` | 118 |
| `PROFIT_INCREASE` | 75 |
| `DIVIDEND_ANNOUNCEMENT` | 48 |
| `PROFIT_DECLINE` | 27 |
| `MANAGEMENT_CHANGE` | 16 |

## 5. Evaluation Status & Scientific Integrity Notice
- **Human-Verified PSX Ground Truth**: `0` verified labels exist in the raw repository.
- **Blind Evaluation Sample Prepared**: `250` stratified articles exported to `D:\psx prototype\PSX-prototype-\module 2 news sentiment analysis\artifacts\labels\psx_evaluation_holdout_annotation_template.csv` (model predictions strictly hidden from annotators).
- **Unlabelled Cross-Model Agreement (FinBERT vs Lexicon Baseline)**: agreement=`0.5126`, Cohen's Kappa=`0.104` (diagnostic only — NOT reported as ground-truth accuracy).
- **Top Disagreement Categories**: `{'ambiguous_impact': 15712, 'financial_terminology': 3077, 'negation': 611, 'mixed_sentiment': 476, 'neutral_reporting': 349, 'figurative_or_sarcasm': 194, 'multiple_company': 29}`
- **Point-in-Time Leakage Check (`2025-06-30`)**: `passed=True` (`0` future leakage violations).
