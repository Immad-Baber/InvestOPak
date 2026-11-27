# Two-Annotator Human Evaluation Protocol — InvestOPak Module 2 (`v1.0.1`)

## Purpose
This evaluation package contains **250 canonical PSX financial news articles** sampled from Module 0 `v1.0.1` (`news_cleaned.parquet`), stratified across full-text vs headline-only coverage, sources, years (2002–2026), PSX companies, and challenging financial phrasing (negation, mixed clauses, Pakistani macro/regulatory jargon).

**CRITICAL SEPARATION**: This 250-article evaluation split is **strictly held-out for evaluation only**. NEVER use these article IDs for model training or fine-tuning.

---

## Files Provided
1. `eval_v101_annotator_1.csv` — Independent blind sheet for **Annotator 1**
2. `eval_v101_annotator_2.csv` — Independent blind sheet for **Annotator 2**
3. `eval_v101_adjudication_master.csv` — Adjudication sheet for resolving disagreements

All FinBERT and lexicon predictions are **deliberately omitted** from these sheets to prevent anchoring bias.

---

## Labelling Definitions (Financial Tone, NOT Stock Price Forecast)

Fill column `human_article_sentiment` with exactly one of:

- **`POSITIVE`**: Favorable financial outcome or tone — profit/earnings growth, dividend/bonus payout, discovery/new contract, IMF approval, easing inflation/rate cut, expansion, credit upgrade, export surge.
- **`NEGATIVE`**: Unfavorable financial outcome or tone — profit drop, net loss, default/circular debt stress, plant shutdown, regulatory penalty/lawsuit, tax/super-tax hike, rupee sharp depreciation, rate hike tightening liquidity.
- **`NEUTRAL`**: Factual, procedural, routine, or genuinely balanced reporting with no clear directional financial tone — board meeting/AGM scheduling notice, unchanged policy rate without directional framing, neutral macro release, or evenly offset positive and negative forces.

Fill column `human_company_sentiment` (only when `target_ticker` is non-empty) with:
- `POSITIVE`, `NEGATIVE`, `NEUTRAL`, or `UNCERTAIN` (strictly for the listed `target_ticker`, not other companies mentioned in the article).

---

## Workflow & Quality Thresholds
1. **Independent Labelling**: Annotator 1 and Annotator 2 label their respective CSVs independently without discussing answers.
2. **Agreement Check**: Run `evaluation/run_human_evaluation.py --annotator1 ... --annotator2 ...`. Target inter-annotator agreement: **Cohen's Kappa >= 0.70**.
3. **Adjudication**: For rows where Annotator 1 and Annotator 2 disagree, review together (or use a 3rd adjudicator), populate `adjudicated_article_sentiment` in `eval_v101_adjudication_master.csv`, and set `is_human_verified = TRUE`.
4. **Reproducible Benchmark**: Re-run `evaluation/run_human_evaluation.py --adjudicated artifacts/labels/eval_v101_adjudication_master.csv` to generate official held-out Accuracy, Macro-F1, Weighted-F1, Per-Class Precision/Recall, Confusion Matrix, Log Loss, Brier Score, ECE, and FinBERT vs Lexicon Baseline comparison.
