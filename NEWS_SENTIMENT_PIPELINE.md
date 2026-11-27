# InvestOPak: News Sentiment Pipeline, Live Ingestion and Fusion (v2)

This version adds the four tasks from GitHub issue #1 (live ingestion, frontend wiring, fine-tuning, tests), the fusion experiment, the EDA / data-quality report, and the label-integrity tooling. Everything from v1 still applies; its Phase A/B steps are repeated in Section 10 so this file stands alone.

All numbers were measured on your uploaded files in November 2026. No LLM or paid API is used anywhere.

---

## 1. Read this first: label integrity

| Label file | Status | Can it be used? |
|---|---|---|
| `psx_300_training_labeling_sheet.csv` | "Human" column is 100% identical to FinBERT's labels (you confirmed it was AI-filled). 10 rows are also in the 250 holdout. | **No.** Fine-tuning now refuses it automatically. |
| `eval_v101_*` (250 articles) | One annotator only, no second opinion. Agrees with FinBERT 60% of the time, so it was not copied from FinBERT. Who labelled it is unknown to me. | Yes if a person labelled it. If an AI labelled it, every accuracy figure is "agreement with that AI" and must be described that way. |
| `psx_fresh_test_300_labeling_sheet.csv` (new, from v1) | Random, blind, empty | Your clean final test set once two people label it. |

What to do before the defense (about 2–3 hours per person for 300 headlines):

```powershell
python label_cli.py --sheet artifacts\labels\psx_fresh_test_300_labeling_sheet.csv --annotator manahil
python label_cli.py --sheet artifacts\labels\psx_fresh_test_300_labeling_sheet.csv --annotator taha
python -m training.adjudicate_labels --sheet artifacts\labels\psx_fresh_test_300_labeling_sheet.csv --annotators manahil taha
python -m training.train_stacked_calibrator --test-labels artifacts\labels\psx_fresh_test_300_labeling_sheet.csv
```

1. Each person labels their own copy with `label_cli.py`. The tool is blind: the model's answer is never shown.
2. `adjudicate_labels.py` computes Cohen's kappa, marks agreed rows as verified, and writes a `__disagreements.csv` file. Discuss those rows, fill `agreed_label`, and run it again with `--resolved <that file>`.
3. Run the calibrator scoring **once** and report the `final_test` block, whatever it says.

If the 250 set was AI-labelled, do the same for it: run `label_cli.py` on `eval_v101_annotator_1.csv` with two real annotators.

Wording for the report if you cannot relabel in time: *"Evaluation labels were produced with AI assistance and have not been independently verified by human annotators; reported accuracies measure agreement with those labels."* An examiner will accept a disclosed limitation. A discovered misrepresentation is far more serious.

---

## 2. Issue #1 status

| Task | Status | Key facts |
|---|---|---|
| 1. Daily live ingestion | **Done**, tested offline | RSS → clean → link → FinBERT + calibrator → JSONL/parquet → PIT refresh. CLI, loop mode and `POST /api/module2/sentiment/refresh`. |
| 2. Frontend wiring | **Done**, tested in a simulated browser | Old widget could never show data (wrong field names and port). Rewritten, XSS-safe. |
| 3. FinBERT fine-tuning | **Blocked on purpose** | No genuine human training labels exist. Holdout exclusion and AI-copy detection added; labelling and adjudication tools ready. |
| 4. Tests | **0 failures** | 33 pass + 5 integration tests that skip only when data/model are absent. |

---

## 3. Live ingestion (Task 1)

### Audit of what existed

- `backend/news.py` already fetched RSS every 15 minutes, but wrote only to the main database and never reached Module 2.
- **Its `compute_finbert_sentiment()` was not FinBERT.** It was a keyword counter with invented confidence values ("62%" when no keyword matched, 68% + 6% per keyword). It is now fixed (Section 3.4).
- Module 2's router was never mounted in `main.py`, so the frontend's `/api/module2/...` calls on port 8000 returned 404.

### How it works now

```mermaid
flowchart LR
    F["RSS feeds<br/>BR · Tribune · Dawn · Profit"] --> R["artifacts/live_raw/YYYY-MM-DD.jsonl<br/>(raw archive, real headlines)"]
    F --> M["SchemaMapper + ArticleCleaner"]
    M --> D{"Already in corpus?<br/>URL / headline / ID"}
    D -- new --> B["NewsBatchProcessor<br/>tickers · events · FinBERT + calibrator"]
    B --> J["processed_articles.jsonl / .parquet"]
    J --> P["company_sentiment_daily_pit<br/>(available 23:59 PKT on day D)"]
    J --> A["API /news/{ticker}, /sentiment/{ticker}"]
```

| Command | What it does |
|---|---|
| `python -m ingestion.fetch_daily_news` | One run |
| `python -m ingestion.fetch_daily_news --dry-run` | Fetch and count only; writes nothing |
| `python -m ingestion.fetch_daily_news --every-minutes 60` | Keeps running (demo machine) |
| `POST http://localhost:8002/api/module2/sentiment/refresh` | Same, from the frontend button |

Each run appends a summary line to `artifacts/metrics/live_ingestion_log.jsonl`.

**Windows Task Scheduler (daily, no window open):**
```powershell
schtasks /Create /SC DAILY /ST 18:00 /TN "InvestOPak News" /TR "cmd /c cd /d \"D:\psx prototype\PSX-prototype-\module 2 news sentiment analysis\" && python -m ingestion.fetch_daily_news"
```
18:00 PKT is after the 15:30 close, so the day's news is complete before features are rebuilt.

### Safety rules built in (all tested)

- **De-duplication:** the article ID comes from the canonical URL, so the same story with `?utm_source=…` is not added twice. Headline and URL are also checked against the whole corpus.
- **Point-in-time:** items dated in the future are dropped. Items with no date get the fetch time. The PIT table still stamps day-D features as available at 23:59 PKT, and the test asserts 0 look-ahead violations.
- **Robustness:** one failing feed is reported and skipped; the others continue. A lock prevents the CLI and the API from writing at the same time.
- **No new dependencies:** fetching and parsing use only Python's standard library.

### Spec deviations from the issue (explain these if asked)

- **Temperature T = 1.877:** not applied. The stacked calibrator replaces temperature scaling. It is fitted with log-loss, so its probabilities are already calibrated, and applying both would distort them.
- **0.75 HIGH_CONF threshold:** kept as a display grade. Articles below 0.75 are shown dimmed with "(low conf)". They are not thrown away, because the aggregator already weights by confidence.

### Live news in the main backend (`backend/news.py`)

`compute_finbert_sentiment()` now calls Module 2's `/sentiment/analyze`, so live cards and the Pattern Terminal's "FinBERT Market Catalysts" really are FinBERT. Results are cached per headline. If Module 2 is not running it falls back to the keyword method, labelled `"method": "keyword_lexicon"` and displayed as e.g. `BEARISH (keyword)`, and waits 5 minutes before trying Module 2 again.

Not tested against the real sites (this sandbox cannot reach them). Run `--dry-run` first on your machine. If a feed URL has moved, edit `DEFAULT_FEEDS` at the top of `fetch_daily_news.py`.

---

## 4. Frontend wiring (Task 2)

### Bugs found

1. The widget read `windows['30']`, `total_articles` and `composite_score`. The API returns `windows['30d']` with `article_count`, `net_sentiment_score` and `average_confidence`, so the widget **always showed "No recent articles"**.
2. It called port 8000, where Module 2 is not mounted.
3. RSS text was inserted into the page unescaped. A malicious headline could have run JavaScript in your site.

### New widget (`frontend/js/news.js`, stock detail page)

- 7-day and 30-day net sentiment (−1 to +1) with POSITIVE / NEUTRAL / NEGATIVE badges, article counts and average confidence.
- The latest 5 linked headlines with per-article sentiment and confidence; below 0.75 they are dimmed and marked "(low conf)".
- A "↻ Fetch today's news" button that calls the refresh endpoint and reloads.
- All text is escaped, and only `http(s)` links are allowed.

**Why port 8002 and not mounting inside `main.py`:** Module 2 has a top-level `config` package and the backend has `config.py`, so mounting risks import clashes. Module 2 already allows cross-origin calls. Start it with:

```powershell
python -m uvicorn api.app:app --app-dir "module 2 news sentiment analysis" --port 8002
```

To change the address, set `window.MODULE2_API_BASE` before `news.js` loads.

---

## 5. Fine-tuning (Task 3): why it is blocked and how to unblock it

`training/finetune.py` needs ≥ 300 verified labels with ≥ 50 per class. Two protections were added to `training/prepare_labels.py`, which every fine-tuning run passes through:

1. **Holdout exclusion:** any article in the 250 evaluation set is removed from training data. This was missing before; tested on your real sheet, it removes 10 rows.
2. **Model-copy detection:** if the "human" label matches a model-label column (`ai_reference_label`, etc.) on ≥ 98% of rows, fine-tuning is refused with an explanation. On your real 300-row sheet: 100% agreement, so it is blocked.

The tool also accepts the `human_verified_label` column used by the new sheets.

**Realistic plan:**

- 300 genuinely labelled articles are enough for a fair *test* set, not for fine-tuning a 110M-parameter model well.
- Fine-tuning becomes worthwhile at roughly 1,000+ labels. Use the 300 as the final test and keep labelling other random articles for training if time allows.
- Until then, the stacked calibrator is the accuracy improvement (60.4% → 68.2% cross-validated on the 250 set; see Section 1 about what those labels are).

---

## 6. Tests (Task 4)

| Before | After |
|---|---|
| 20 passed, 5 failed | **33 passed, 5 skipped, 0 failed** |

- **The 5 former failures were environment-dependent.** They need `psx all data/`, the Module 0 folder next to Module 2, or downloaded FinBERT weights, and none of these exist in a fresh checkout. They now skip with an exact reason when the resource is missing and **run normally on your machine**.
- **The Module 0 test was verified to pass** with Module 0 placed next to Module 2. Its row counts (40,662 / 510 / 166) match your files.
- **The two FinBERT tests now test raw FinBERT** (`use_stacked_calibrator=False`), so their result does not depend on whether a calibrator file has been trained.
- **13 new tests:** 10 for the v1 fixes and 3 for live ingestion (RSS/Atom parsing, duplicate URLs, future dates, feed outage, re-run adds nothing, 0 look-ahead violations).

On your machine, run `python -m pytest tests -rs`. If anything is listed as SKIPPED there, the reason tells you which resource is missing. A skip is not a pass, so don't call it "100% passing" until all 38 run green.

---

## 7. Does fusing technical + fundamental + news improve forecasting?

**Script:** `InvestOPak/evaluation/fusion_ablation.py`. **Results:** `evaluation/results/fusion_ablation_results.json`.

### Design

- **Target:** `target_cls_20d`: down (< −3%), flat, up (> +3%) over the next 20 trading days.
- **Data:** tracks A (technical), B (fundamental) and C (news) joined on ticker and date, 2010–2026, clean rows only.
- **Walk-forward:** each test year 2018–2026 is predicted by a model trained only on earlier data, ending 31 days before the test year so 20-day labels cannot overlap it.
- **Fairness:** same model (gradient boosting, balanced class weights), same rows and same folds for every feature set, so differences come from the features alone.
- **Headline metric:** macro-F1, because accuracy rewards always predicting the biggest class.

### Results (macro-F1 per test year)

| Year | Majority class | Technical | +Fund. | +News | +Fund.+News | News only |
|---|---|---|---|---|---|---|
| 2018 | 0.154 | 0.364 | 0.361 | 0.369 | 0.364 | 0.340 |
| 2019 | 0.179 | 0.365 | 0.370 | 0.352 | 0.333 | 0.276 |
| 2020 | 0.202 | 0.386 | 0.382 | 0.399 | 0.397 | 0.289 |
| 2021 | 0.147 | 0.421 | 0.419 | 0.396 | 0.397 | 0.342 |
| 2022 | 0.122 | 0.409 | 0.405 | 0.411 | 0.405 | 0.365 |
| 2023 | 0.151 | 0.372 | **0.263** | 0.369 | 0.272 | 0.340 |
| 2024 | 0.140 | 0.363 | 0.370 | 0.347 | 0.358 | 0.311 |
| 2025 | 0.203 | 0.400 | 0.379 | 0.386 | 0.376 | 0.317 |
| 2026 | 0.153 | 0.397 | **0.298** | 0.443 | 0.409 | 0.287 |
| **Mean** | 0.161 | **0.386** | 0.361 | 0.386 | 0.368 | 0.319 |
| Years better than technical | – | – | 2/9 | 4/9 | 2/9 | 0/9 |

Balanced accuracy, 2021–2026 mean: technical 0.407, +news 0.402, +fundamental 0.391; chance is 0.333.

### What this means (say it this way in the thesis)

1. **Technical features carry real signal.** They beat the majority baseline every year (0.386 vs 0.161 macro-F1; balanced accuracy 0.41 vs 0.33).
2. **News sentiment adds no measurable value at the 20-day horizon.** It wins 4 of 9 years, which is a coin flip. On its own it is weakly above chance. This is a common and valid finding: headline-only news (99.7% of your corpus) is a weak, noisy signal, and most of it is already reflected in prices.
3. **Fundamentals hurt, and the cause is data coverage, not finance.** Fundamental features are about 80% missing in 2016–2020 but only 21–33% missing from 2022. Models trained mostly on the sparse years learn patterns tied to *which values are missing*; when real values appear, those patterns break (2023: 0.263, 2026: 0.298). A fair test of fundamentals needs a training window inside the well-covered period (2022+), as module 1's "active era" models do.
4. **Recommendation:** use the technical model as the forecaster, and present news sentiment as an explanation and monitoring layer (what is being said about a stock, with evidence) rather than a forecasting input. Re-test the news contribution after Phase B gives you real headlines and full text, because the current news features are built on degraded text.

### Other forecasting-data flags

- `track_a_technical_panel.parquet` contains **`kse100_fwd_ret_20d_pct`, the KSE-100's *future* 20-day return**, stored next to the features. None of the saved module 1 models use it (checked all 17 metadata files), but rename it with a `target_` prefix so nobody uses it by accident. `fusion_ablation.py` excludes anything containing `fwd`, `target`, `end_date` or `future`.
- Module 1's `fundamental_only_v1` has balanced accuracy 0.333 and macro-F1 0.20: it **predicts one class for every row**. Its 43% accuracy is just the class imbalance. Don't report it as a working model.

---

## 8. EDA and data quality

`python run_data_quality_eda.py` writes `artifacts/reports/data_quality/DATA_QUALITY_REPORT.md` and 6 charts. Re-run it after every data change; a sample generated from your current data is included in the package.

| Check | Your data now | Status |
|---|---|---|
| Articles with full body text | 0.3% | FAIL |
| Headlines rebuilt from URL slugs | 96.9% | FAIL |
| Not about the PSX / economy | 76.0% | FAIL |
| Encoding debris (`%e2`, `â€`) | 342 headlines | FAIL |
| Missing timestamps | 1 | FAIL |
| Training sheet overlaps the holdout | 10 rows | FAIL |
| Training sheet identical to model labels | 100% | FAIL |
| Share of articles from the last 2 years | 62.6% | WARN |
| Years with < 100 articles | 2003–2009 | WARN |
| Date-only timestamps | 99.3% | WARN |
| Second annotator on the 250 set | no | WARN |
| Duplicate headlines after de-duplication | 0 | PASS |
| Timestamps in the future | 0 | PASS |

### How to get correct data

1. **Real headlines and full text for history:** `refetch_real_headlines.py`, then `build_corpus_from_raw.py` (v1, Phase B).
2. **Correct data from now on:** the daily ingestion archives real RSS headlines with exact timestamps in `artifacts/live_raw/`.
3. **Off-domain share:** keep these articles for market-wide features, but report company-level results only on linked articles.
4. **Labels:** blind two-annotator labelling (Section 1).

---

## 9. Files in this package

Copy over your repo with the same folder structure. Each modified file has a `.diff` in `diffs/` so you can explain every changed line.

**Module 2 (`module 2 news sentiment analysis/`):**

| Path | New / changed | Purpose |
|---|---|---|
| `ingestion/__init__.py`, `ingestion/fetch_daily_news.py` | new | Live ingestion |
| `api/router.py` | changed | `POST /sentiment/refresh` |
| `label_cli.py` | changed | Blind, per-annotator labelling |
| `training/adjudicate_labels.py` | new | Kappa, verified labels, disagreements |
| `training/prepare_labels.py` | changed | Holdout exclusion, AI-copy detection |
| `run_data_quality_eda.py` | new | EDA and data-quality report |
| `tests/test_live_ingestion.py` | new | 3 tests |
| `tests/test_sentiment_and_events.py`, `tests/test_data_sources.py`, `tests/test_module0_integration_and_eval.py` | changed | Skip reasons; raw FinBERT |
| v1 files: `sentiment/stacked_calibrator.py`, `sentiment/inference.py`, `training/train_stacked_calibrator.py`, `run_stacked_rescore.py`, `entity_linking/ticker_mapper.py`, `run_accuracy_improvements.py`, `evaluation/run_human_evaluation.py`, `preprocessing/cleaning.py`, `tests/test_accuracy_fixes.py` | from v1 | Calibrator, SYS fix, leak fixes, label overwrite guard, Mettis cleaning |

**InvestOPak:**

| Path | New / changed | Purpose |
|---|---|---|
| `backend/news.py` | changed | Real FinBERT via Module 2; honest fallback label |
| `frontend/js/news.js` | changed | Fixed widget |
| `evaluation/fusion_ablation.py` | new | Fusion experiment |
| `evaluation/results/fusion_ablation_results.json` | new | Its results |
| `scripts/news_pipeline/refetch_real_headlines.py`, `build_corpus_from_raw.py` | from v1 | Data repair |

---

## 10. Run order

**0. Back up `module 2 news sentiment analysis/artifacts/labels/`.**

```powershell
cd "module 2 news sentiment analysis"
python -m pytest tests -rs
python -m training.train_stacked_calibrator
python run_stacked_rescore.py
python run_v101_postprocess.py
python run_data_quality_eda.py
python -m ingestion.fetch_daily_news --dry-run
python -m ingestion.fetch_daily_news
python -m uvicorn api.app:app --port 8002
```

1. Tests: all should pass, or skip with a stated reason.
2. Train the calibrator: CV accuracy report.
3. Re-score the 40k stored articles.
4. Rebuild PIT features (labels are protected now).
5. Generate the data-quality report.
6. Dry run: check which feeds respond.
7. First real live update.
8. Start the API for the frontend.

Then start the main backend as usual and open a stock page. The FinBERT widget should show 7-day and 30-day scores and headlines.

Forecasting check, from the InvestOPak folder (about 20 minutes on one CPU core):

```powershell
python -m evaluation.fusion_ablation --out evaluation\results\fusion_ablation_results.json
```

Data repair (Phase B, hours) and the final labelled test (Phase C) are as in Section 1 and in v1's Phase B steps:

```powershell
python -m scripts.news_pipeline.refetch_real_headlines --limit 50
python -m scripts.news_pipeline.refetch_real_headlines
python -m scripts.news_pipeline.build_corpus_from_raw
```

Then copy the rebuilt corpus to `psx all data/7_news_and_sentiment/master_news_corpus_complete.csv`, move the old `processed_articles.jsonl` aside, and re-run `run_pipeline.py --all-finbert`, the calibrator training, the rescore and the PIT rebuild.

---

## 11. Viva questions you should expect

**How is live data kept point-in-time safe?**
Features for day D are stamped available at 23:59 PKT on D; future-dated feed items are dropped; a test asserts 0 violations after ingestion.

**Why didn't you fine-tune FinBERT?**
There were no independent human training labels. Training on labels copied from the model teaches it nothing. The pipeline detects and refuses this automatically. The calibrator gives the improvement with far fewer parameters.

**Your fusion didn't help. Isn't that a failure?**
No. It is a measured, leak-free result. Technical features beat the baseline every year. News adds nothing at 20 days with headline-only text. Fundamentals fail because of coverage drift, which we diagnosed (80% → 21% missing). Reporting it honestly is the scientific result.

**Is the "FinBERT" in your app really FinBERT?**
Yes now. Live news calls Module 2's FinBERT, and the keyword fallback is labelled as keyword-based. (Before this fix it was not, so don't claim otherwise for earlier screenshots.)

**Where does API usage come in?**
Only fetching data (RSS / article pages), which is allowed. All models run locally.
