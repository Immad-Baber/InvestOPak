# Report C — Independent News-Only Sentiment Audit & Forecasting (`independent_forecasting_v2`)

- **Module 2 Corpus Audited:** `40,496` canonical FinBERT-scored articles (`0` duplicates), `2002-01-15` to `2026-11-17`, `132` distinct PSX tickers linked.
- **Text Coverage Limitation:** **`99.42%` HEADLINE_ONLY** (`40,261` / `40,496`); only `139` full-text articles.
- **Company-Linked Panel Coverage:** Only **`3.89%`** (`8,934` / `229,876`) of stock-days in the news era have >=1 company-linked article in the trailing 30 days. Missing company news is kept explicitly distinct (`has_coverage=0`, `NaN` sentiment) from neutral sentiment (`0.0`).
- **Human Sentiment Evaluation Status:** **`WAITING_FOR_HUMAN_ANNOTATIONS`** (`verified_human_labels_count = 0`). No human labels were invented; FinBERT sentiment accuracy/Macro-F1/IAA remain honestly incomplete pending human annotator submission.

## 1. News-Only 20-Session Forecasting vs Baselines

| Model Family | Samples | Accuracy | Bal. Acc | Pooled Macro F1 | Mean Yr F1 | Pooled Log Loss |
|---|---:|---:|---:|---:|---:|---:|
| `majority` | 88,780 | 0.3812 | 0.3250 | 0.2667 | 0.1799 | 8.5493 |
| `hist_freq` | 88,780 | 0.3812 | 0.3250 | 0.2667 | 0.1799 | 1.0902 |
| `logistic` | 88,780 | 0.3281 | 0.3172 | 0.3165 | 0.2723 | 1.1002 |
| `xgboost` | 88,780 | 0.3386 | 0.3470 | 0.3387 | 0.3146 | 1.0943 |
| `hist_gbdt` | 88,780 | 0.3520 | 0.3551 | 0.3382 | 0.3014 | 1.0955 |

## 2. Multi-Horizon News Forecasting (`1d`, `5d`, `10d`, `20d` — Horizon-Specific Purging)

| Horizon | Thresholds (%) | Purge+Embargo | Samples | Model Macro F1 | HistFreq F1 | Model Log Loss | HistFreq Log Loss |
|---|---|---:|---:|---:|---:|---:|---:|
| `1d` | `[-1.0, 1.0]` | 3 | 91,906 | 0.3373 | 0.2139 | 1.0939 | 1.0575 |
| `5d` | `[-2.0, 2.0]` | 10 | 90,820 | 0.3375 | 0.1885 | 1.0992 | 1.0914 |
| `10d` | `[-2.5, 2.5]` | 15 | 90,101 | 0.3419 | 0.1700 | 1.0965 | 1.0989 |
| `20d` | `[-3.0, 3.0]` | 25 | 88,780 | 0.3387 | 0.2667 | 1.0943 | 1.0902 |

## 3. News Feature-Group Ablations (20-Session Horizon)

| Feature Group | Features | Accuracy | Bal. Acc | Pooled Macro F1 | Pooled Log Loss |
|---|---:|---:|---:|---:|---:|
| `1_sentiment_only` | 19 | 0.3573 | 0.3561 | 0.3527 | 1.0957 |
| `2_sentiment_plus_frequency` | 26 | 0.3514 | 0.3537 | 0.3495 | 1.0945 |
| `3_sentiment_plus_novelty` | 22 | 0.3350 | 0.3491 | 0.3335 | 1.0953 |
| `4_company_news_only` | 19 | 0.3126 | 0.3444 | 0.2972 | 1.0992 |
| `5_market_news_only` | 11 | 0.3436 | 0.3558 | 0.3367 | 1.0948 |
| `6_all_news_features` | 30 | 0.3386 | 0.3470 | 0.3387 | 1.0943 |

## 4. Company-Covered vs Market-News-Only Subsets (`best_family_20d`)
- **With company news in trailing 30d (`n = 5,497`):** Acc `0.3202`, Macro F1 `0.3115`, Log Loss `1.0881`
- **Without company news (`market news only`, `n = 83,283`):** Acc `0.3398`, Macro F1 `0.3397`, Log Loss `1.0947`
