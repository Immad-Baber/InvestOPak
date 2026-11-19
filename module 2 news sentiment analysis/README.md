# InvestOPak (PSXpert) — Module 2: News Intelligence & Sentiment Analysis

An independently executable, read-only-source financial NLP & Sentiment Intelligence module built for the **Pakistan Stock Exchange (PSX)**.

## Strict Isolation Guarantee

- **All** code, tests, processed artifacts, evaluation reports, annotation templates, and API code live exclusively inside `module 2 news sentiment analysis/`.
- **Zero** existing repository files, databases, Module 1 components, or raw news datasets are modified, overwritten, or relocated.
- PostgreSQL and SQLite connectors strictly enforce read-only sessions (`readonly=True`, `?mode=ro`, `PRAGMA query_only=ON`).

---

## Architecture & Directory Structure

```text
module 2 news sentiment analysis/
├── README.md
├── INTEGRATION.md
├── requirements.txt
├── run_pipeline.py
├── config/
│   └── settings.py
├── data_sources/
│   ├── database_reader.py
│   ├── dataset_loader.py
│   ├── schema_mapper.py
│   └── data_audit.py
├── preprocessing/
│   ├── text_normalization.py
│   ├── cleaning.py
│   ├── deduplication.py
│   └── language_detection.py
├── entity_linking/
│   ├── ticker_mapper.py
│   ├── company_matcher.py
│   └── relevance_classifier.py
├── sentiment/
│   ├── lexicon_baseline.py
│   ├── finbert_model.py
│   ├── multilingual_model.py
│   ├── company_sentiment.py
│   ├── calibration.py
│   ├── inference.py
│   └── aggregation.py
├── events/
│   └── event_classifier.py
├── training/
│   ├── annotation_workflow.py
│   ├── prepare_labels.py
│   ├── finetune.py
│   └── compare_models.py
├── evaluation/
│   ├── metrics.py
│   ├── error_analysis.py
│   └── temporal_validation.py
├── explainability/
│   └── evidence_extractor.py
├── batch/
│   └── processor.py
├── api/
│   ├── schemas.py
│   ├── router.py
│   └── app.py
├── artifacts/
│   ├── models/
│   ├── processed_data/
│   ├── metrics/
│   ├── labels/
│   └── reports/
└── tests/
```

---

## Reproducible Setup & Execution Commands

### 1. Run Automated Test Suite (Synthetic Fixtures Only)

```powershell
python -m pytest "PSX-prototype-\module 2 news sentiment analysis\tests" -v
```

### 2. Run End-to-End News Intelligence Pipeline (Audit + Preprocessing + Entity Linking + FinBERT Batch + Aggregation + Reports)

```powershell
# Incremental batch run (resumes automatically, skips already-processed article_id + model_version)
python "PSX-prototype-\module 2 news sentiment analysis\run_pipeline.py" --max-finbert 4000

# Process ALL remaining canonical unique articles in the corpus with FinBERT
python "PSX-prototype-\module 2 news sentiment analysis\run_pipeline.py" --all-finbert
```

### 3. Launch Standalone FastAPI Service

```powershell
python -m uvicorn api.app:app --app-dir "PSX-prototype-\module 2 news sentiment analysis" --host 127.0.0.1 --port 8002
```

Interactive OpenAPI docs: `http://127.0.0.1:8002/docs`

### Endpoints

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/module2/sentiment/analyze` | Live sentiment, company linking, company-specific sentiment, events & evidence for a supplied article |
| `GET` | `/api/module2/news/{ticker}` | Paginated, point-in-time (`as_of`), syndication-deduplicated company news |
| `GET` | `/api/module2/sentiment/{ticker}` | Point-in-time aggregated sentiment (1d/7d/30d, trend, volume, opposing evidence, daily series) |
| `GET` | `/api/module2/events/{ticker}` | Detected multilabel financial events for a company |
| `GET` | `/api/module2/health` | Service health, model availability, device, and corpus freshness |

### 4. Conditional Fine-Tuning (Once Human-Verified Labels Are Annotated)

1. Follow `artifacts/labels/ANNOTATION_GUIDELINES.md` to annotate `artifacts/labels/psx_evaluation_holdout_annotation_template.csv` (keep evaluation split strictly frozen) and prepare a separate `artifacts/labels/psx_training_verified_labels.csv` with `is_human_verified=True`.
2. Run:

```powershell
python -c "import sys; sys.path.insert(0, r'PSX-prototype-\module 2 news sentiment analysis'); from training.finetune import run_conditional_finetuning; print(run_conditional_finetuning())"
```

---

## Scientific Disclaimers & Known Limitations

1. **Financial Tone vs. Price Movement**: Sentiment scores describe the financial tone of news text, NOT a stock price direction forecast.
2. **Headline-Only Coverage**: Most archived sitemap records in `master_news_corpus_complete.csv` contain headlines only (`text_coverage="HEADLINE_ONLY"`), whereas `news_articles_clean.csv` and `financial_news_historical_2002_2026.csv` contain full body text (`FULL_TEXT`). Every output explicitly distinguishes `text_coverage`.
3. **Human Ground Truth & Fine-Tuning**: No human-verified sentiment ground-truth labels exist in the raw repository. Existing `sentiment_label` columns are unverified rule outputs and are never treated as ground truth. Fine-tuning is intentionally blocked until sufficient human-verified PSX annotations are collected.
4. **Evidence Extraction**: Extracted supporting passages ground human review and downstream RAG retrieval; they do not claim to prove internal neural attention mechanics.
