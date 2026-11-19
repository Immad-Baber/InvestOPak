# InvestOPak Module 2 — Pipeline Execution & Evaluation Report

**Generated (UTC)**: `2026-11-17T19:56:08.113819+00:00`  
**Model Used**: `finbert_prosusai_v1` (`ProsusAI/finbert`) + `psx_financial_lexicon_v1` baseline  
**Fine-Tuning Status**: `BLOCKED_INSUFFICIENT_VERIFIED_LABELS` — Verified label file not found: C:\Users\FastComputer\Downloads\psx prototype\PSX-prototype-\module 2 news sentiment analysis\artifacts\labels\psx_training_verified_labels.csv

## 1. Corpus & Preprocessing Summary
- Total raw articles loaded (read-only): **40,721**
- Valid articles: **40,671** (invalid/boilerplate filtered: 50)
- Exact duplicates detected: **79**
- Near-duplicate syndicated copies clustered: **87**
- Unique canonical story clusters: **40,505**
- Languages detected: `{'en': 40652, 'UNKNOWN': 19}`

## 2. PSX Company Linking & Coverage
- Distinct PSX tickers matched across full corpus: **132**
- Scope distribution: `{'MARKET_WIDE': 6670, 'OTHER': 30775, 'SECTOR_WIDE': 1840, 'COMPANY_SPECIFIC': 1220}`
- Companies with point-in-time aggregated sentiment: **132**

## 3. FinBERT Batch Sentiment Results
- Articles processed by `ProsusAI/finbert`: **3,000** (failed: 0)
- Sentiment distribution: `{'NEGATIVE': 778, 'POSITIVE': 785, 'NEUTRAL': 1437}`
- By text coverage: `{'FULL_TEXT': {'count': 139, 'sentiment_dist': {'NEGATIVE': 59, 'POSITIVE': 39, 'NEUTRAL': 41}, 'mean_confidence': 0.789}, 'HEADLINE_AND_SUMMARY': {'count': 93, 'sentiment_dist': {'NEUTRAL': 26, 'POSITIVE': 31, 'NEGATIVE': 36}, 'mean_confidence': 0.8606}, 'HEADLINE_ONLY': {'count': 2768, 'sentiment_dist': {'NEGATIVE': 683, 'POSITIVE': 715, 'NEUTRAL': 1370}, 'mean_confidence': 0.8035}}`

## 4. Event Classification Distribution (Processed Slice)

| Event Category | Count |
|---|---|
| `OTHER_UNKNOWN` | 2,330 |
| `MERGER_ACQUISITION` | 149 |
| `SECTOR_WIDE_DEVELOPMENT` | 111 |
| `REGULATORY_DEVELOPMENT` | 93 |
| `GOVERNMENT_POLICY` | 91 |
| `DEBT_FINANCING` | 85 |
| `EARNINGS_ANNOUNCEMENT` | 68 |
| `GENERAL_MARKET_NEWS` | 58 |
| `CONTRACT_PROJECT` | 44 |
| `LITIGATION_LEGAL_RISK` | 29 |
| `INTEREST_RATE_MONETARY_POLICY` | 24 |
| `PROFIT_INCREASE` | 19 |
| `DIVIDEND_ANNOUNCEMENT` | 10 |
| `MANAGEMENT_CHANGE` | 6 |
| `PROFIT_DECLINE` | 5 |

## 5. Evaluation Status & Scientific Integrity Notice
- **Human-Verified PSX Ground Truth**: `0` verified labels exist in the raw repository.
- **Blind Evaluation Sample Prepared**: `250` stratified articles exported to `C:\Users\FastComputer\Downloads\psx prototype\PSX-prototype-\module 2 news sentiment analysis\artifacts\labels\psx_evaluation_holdout_annotation_template.csv` (model predictions strictly hidden from annotators).
- **Unlabelled Cross-Model Agreement (FinBERT vs Lexicon Baseline)**: agreement=`0.5173`, Cohen's Kappa=`0.1034` (diagnostic only — NOT reported as ground-truth accuracy).
- **Top Disagreement Categories**: `{'ambiguous_impact': 1120, 'financial_terminology': 213, 'neutral_reporting': 44, 'negation': 42, 'mixed_sentiment': 38, 'multiple_company': 30, 'figurative_or_sarcasm': 20}`
- **Point-in-Time Leakage Check (`2025-06-30`)**: `passed=True` (`0` future leakage violations).
