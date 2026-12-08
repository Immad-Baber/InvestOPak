# News pipeline fixes: what changed, what you must run, and results

All 30 review items, in the review's order of execution. **Status** says where each item stands:
*Done* = fixed and run here; *Code ready* = fixed and tested, but needs your machine (internet or GPU);
*Needs people* = needs human annotation.

## Why some steps must run on your machine

The development workspace could not reach the news sites, psx.com.pk or HuggingFace. Scraping,
downloading FinBERT and training it therefore run on your machine. Everything else ran here.

## Status by review item

### 1. Data scraping and preprocessing

| # | Issue | What changed | Status |
|---|---|---|---|
| 1 | 96.9% of headlines rebuilt from URL slugs | `refetch_real_headlines.py` now re-fetches every record without real text and keeps the real headline, description and body | Code ready |
| 2 | ~76% of news not financial | `article_extraction.financial_relevance()` runs before sentiment; corpus and panel builders tag `NON_FINANCIAL` and exclude it from all sentiment features | Done |
| 3 | 0.3% full text | Trafilatura main-content extraction with publisher CSS fallbacks; `text_coverage` says what was obtained | Code ready |
| 4 | Few publishers | Official PSX announcements are already collected by the fundamental module (`technical and fundamental/collectors/psx_portal_collector.py`, 20,884 announcements used as document-event features in `combined_v3/document_events.py`), so no separate news collector is added. More newspaper history (Business Recorder, Mettis) is the remaining gap | Already in repo |
| 5 | Missing / inaccurate timestamps | Page publication time (meta, JSON-LD, `<time>`) kept beside the listing date; `published_at_precision` = DATETIME or DATE; `ingested_at` stored separately | Code ready |
| 6 | Headline de-dup removes recurring news | Canonical URL, then text similarity within 2 days (same day for headline-only). "PSX closes higher" on different days is kept | Done |
| 7 | Wrong company mappings | See section 2 below | Done |
| 8 | No failure recovery | `RobustFetcher`: exponential backoff with jitter, honours `Retry-After`, never retries 404/403, per-site delay, `refetch_failures.jsonl` log, resumable cache | Code ready |

### 2. Sentiment analysis and model training

| # | Issue | What changed | Status |
|---|---|---|---|
| 9 | Training labels from FinBERT itself | `training/build_target_annotation_set.py` builds a 1,667-item set (867 company, 300 sector, 500 market targets, 118 tickers). `TARGET_SENTIMENT_GUIDELINES.md` gives two-annotator rules. Training refuses non-human labels | Needs people |
| 10 | General, not company sentiment | Each (article, company) pair is classified as a sentence pair: target + the sentences mentioning it (`sentiment/target_input.py`, `sentiment/target_model.py`) | Code ready |
| 11 | No validation in fine-tuning | Chronological 70/15/15 train/validation/test split grouped by event; validation loss and macro-F1 logged every epoch | Code ready |
| 12 | No early stopping / checkpointing | Early stopping on validation macro-F1 (patience 2); the best epoch's weights are restored and saved | Code ready |
| 13 | Model selection on test | Epoch, loss type and activation chosen on validation; test scored once at the end | Code ready |
| 14 | No class-weighted loss | Weighted and standard cross-entropy both trained when classes are imbalanced (≥1.5×); the better one on validation is kept | Code ready |
| 15 | Multilingual routing disabled | Checked: 40,564 of 40,583 articles (99.95%) are English, so routing stays off | Done |
| 16 | Duplicate events in calibrator CV | `StratifiedGroupKFold` by news event plus a chronological holdout | Done |

### 3. Stock prediction and feature engineering

| # | Issue | What changed | Status |
|---|---|---|---|
| 17 | Little incremental value | Recency (decay half-lives 3 and 10 days), intensity, volume/novelty and event-type features; separate company, sector and market blocks (`build_news_panel_v2.py`) | Done |
| 18 | `min_samples_leaf=200` underfits? | 20/50/100/200 compared on a 2020 validation year for every horizon/target | Done |
| 19 | Fixed hyperparameters | Family and leaf/depth chosen per horizon/target on validation | Done |
| 20 | Fundamental-only predicts one class | Diagnosed in stage `fund` (class weighting, prediction shares) | Done |
| 21 | ~80% missing fundamentals early | Missingness by year reported; separate run trained 2022 onward | Done |
| 22 | Fragile automatic feature selection | Explicit whitelists in `fusion_ablation.py` and `news_horizon_study.py` (raw PKR sizes and dates are no longer fed in) | Done |
| 23 | 20-day horizon may not fit news | 1, 3, 5, 10 and 20-day targets, each with its own technical baseline | Done |
| 24 | Neutral vs no news | `has_news` flags and counts (0 = no news); sentiment NaN when there is no news | Done |
| 25 | Absolute returns hide company news | Every horizon also uses the return in excess of KSE-100 | Done |
| 26 | Limited model comparison | HistGradientBoosting, LightGBM and CatBoost on the same rows, folds and features | Done |

### 4. Experimental evaluation

| # | Issue | What changed | Status |
|---|---|---|---|
| 27 | Fixed calendar gap | Training rows used only if their label END date is before the test year | Done |
| 28 | News look-ahead | Usable on day t only if published before 15:00 PKT on t (30 min before the close); date-only and after-cutoff news from the next trading day; weekend news on Monday | Done |
| 29 | Accuracy only | Macro-F1, balanced accuracy, MCC, per-class recall, accuracy, plus 20-day block-bootstrap CIs | Done |
| 30 | Old datasets | Mappings, annotation set and news panel regenerated; production models not retrained (see below) | Partly done |

## Run on your machine, in this order

Step 1 (full-article download) is already done if `news data/raw/master_combined_raw_enriched.jsonl`
exists. Every later step reads that file automatically.

```bash
# 1. DONE: real headlines and article text (re-running only fetches what is still missing)
python -m scripts.news_pipeline.refetch_real_headlines

# 2. corpus and company mappings
python -m scripts.news_pipeline.build_corpus_from_raw          # InvestOPak folder
cd "../module 2 news sentiment analysis"
python -m entity_linking.regenerate_mappings                    # ~5 min
python -m training.build_target_annotation_set --n 2000

# 3. people: check artifacts/labels/mapping_verification_300.csv, and two annotators label
#    artifacts/labels/target_sentiment_annotation_set.csv (TARGET_SENTIMENT_GUIDELINES.md)

# 4. target sentiment model (only after step 3)
python -m training.finetune_finbert_psx --label-source human --activate

# 5. news panel and the study (InvestOPak folder)
cd ../InvestOPak
python -m scripts.news_pipeline.build_news_panel_v2
python -m evaluation.news_horizon_study --stage select    # pick model settings on 2020
python -m evaluation.news_horizon_study --stage main      # 1/3/5/10/20 days, all stock-days
python -m evaluation.news_horizon_study --stage covered   # only stock-days that HAD company news
```

Step 5 can run before steps 3-4. The company mappings then already use the real article text, but
the sentiment values are still Module 2's existing FinBERT scores, which were computed on headlines.
Re-running step 5 after step 4 shows what company-targeted sentiment on full text adds.

## Results on the current data

Everything below uses the **current** news (headline-only, date-only timestamps, article-level FinBERT
on corrected mappings), because the re-scrape and the target model must run on your machine. Treat
it as the corrected baseline, not the final answer. Test years 2021-2026, walk-forward, all choices
made on the 2020 validation year. Scores are macro-F1 (3 classes: chance ~0.33).

### Mapping regeneration

* SYS: 166 linked articles in the old panel, 4 with the corrected linker (all 4 really about
  Systems Ltd). AHCL 29 to 0, PKGS 16 to 2; PSO 11 to 84, NBP 4 to 46, UBL 5 to 40 (sentence-case slug
  headlines were being missed).
* Model-assisted check of 300 random pairs (not a substitute for your manual check): about 291 of
  300 correct (~97%). Errors were IMC = Islamabad Metropolitan Corporation, "PIA-style reforms",
  "Pakistan Stock Exchange (PSX)" linked to the PSX company, "former PSO MD", and pre-merger FFBL news
  put on FFC. All seven are fixed and covered by regression tests. A fresh random sheet is in
  `artifacts/labels/mapping_verification_300.csv` for your manual check.
* The price panel joined news on `canonical_ticker`, so FFBL (listed to Dec 2024) and FFC received
  each other's news. The v2 panel joins on `effective_ticker`.

### Does news add to the technical baseline? (all stock-days)

| Horizon | Target | Technical | + market | + sector | + company | + all news |
|---|---|---|---|---|---|---|
| 1d | absolute | 0.421 | -0.002 | -0.001 | +0.001 | -0.004 |
| 1d | vs KSE-100 | 0.418 | +0.002 | 0.000 | 0.000 | 0.000 |
| 3d | absolute | 0.414 | -0.004 | -0.002 | 0.000 | -0.005 |
| 5d | absolute | 0.409 | -0.004 | 0.000 | -0.001 | -0.008 |
| 10d | absolute | 0.416 | **-0.022** (0/6 yrs) | -0.001 | 0.000 | -0.017 |
| 20d | absolute | 0.417 | **-0.024** (1/6) | -0.007 | +0.001 | **-0.026** |
| 20d | vs KSE-100 | 0.387 | -0.010 | -0.004 | -0.002 | -0.009 |

(3d, 5d and 10d excess are in `evaluation/results/news_horizon_main.json`; same pattern.)

* **Market news hurts at 10-20 days.** Its volume jumps from ~2-9 articles per 5 days before 2025 to
  42 (2025) and 100 (2026): a collection change, not a market change, so the model learns "lots of
  news = recent years". Fix this by backfilling historical market news to a similar density (or
  using per-article averages only, no counts) before using market news again.

### Company news, scored only on stock-days that had company news (excess-return target)

| Horizon | Rows | Technical | + company news | Difference (95% block-bootstrap CI) |
|---|---|---|---|---|
| 1d | 2,419 | 0.429 | 0.437 | +0.008 [-0.005, +0.022] |
| 3d | 2,394 | 0.412 | 0.415 | +0.003 [-0.020, +0.025] |
| 5d | 2,377 | 0.413 | 0.410 | -0.002 [-0.026, +0.023] |
| 10d | 2,333 | 0.392 | 0.383 | -0.010 [-0.032, +0.019] |
| 20d | 2,215 | 0.423 | 0.372 | **-0.051 [-0.089, -0.008]** |

This is the pattern the reviewer predicted: company news carries a small, not yet significant signal
at 1 day that fades by 5 days and becomes harmful (significantly) at 20 days. **Do not use company
sentiment for the 20-day model**; test it again at 1-3 days after the re-scrape (full text, real
publication times so same-day news counts) and the target-specific model.

### Model families (identical rows/folds/features; parameter each chose on validation)

| Horizon | HistGradientBoosting | LightGBM | CatBoost |
|---|---|---|---|
| 5d technical | 0.410 | **0.414** | 0.410 |
| 20d technical | 0.411 | **0.417** | **0.417** |

Differences are within noise; LightGBM is as good as the others and 4-5x faster, so it is the
practical default. Adding all news lowers every family by 1-3 points.

### Fundamentals (items 20-21)

* Verified fundamentals are absent before 2021 (100% of rows), 83% missing in 2021, 4-18% missing from
  2022, but core ratios such as ROE are still missing on 71-88% of rows in 2022-2026.
* Fundamental-only without class weights predicts "up" 63% of the time and "flat" only 10%
  (macro-F1 0.318, MCC 0.006: no skill). Balanced weights fix the class collapse (macro-F1 0.339) but
  MCC stays ~0.02: the single-class problem was class imbalance plus missing data, not a bug.
* Trained on 2022+ only and tested 2024-2026 at 20 days: technical 0.370, technical+fundamental
  0.347. Fundamentals do not help yet; fill the missing ratios before re-testing.

