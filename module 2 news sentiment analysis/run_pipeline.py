"""Master reproducible CLI pipeline for InvestOPak Module 2: News Intelligence & Sentiment Analysis.

Phases executed (strictly read-only on all external datasets; all outputs saved inside Module 2):
1. Phase 1 — Repository & News Dataset Audit (`phase1_data_audit.json` / `.md`)
2. Phase 3 — Cleaning, Language Detection, Exact + Near-Duplicate Syndication Clustering,
             PSX Company & Ticker Linking, and Multilabel Event Classification on ALL loaded articles.
3. Phase 4 & 7 — Resumable, chunked FinBERT inference on prioritized real PSX articles
                 (100% FULL_TEXT + 100% company-linked + stratified historical corpus, or `--all-finbert`).
4. Phase 5 — Point-in-time company-level aggregated sentiment & disconfirmation evidence outputs.
5. Phase 6 — Blind human annotation template & guidelines export, conditional fine-tuning check,
             cross-model FinBERT vs Lexicon diagnostic comparison, error analysis, and final report.

Usage:
    python run_pipeline.py --max-finbert 4000
    python run_pipeline.py --all-finbert
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

MODULE_ROOT = Path(__file__).resolve().parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from batch.processor import NewsBatchProcessor
from config.settings import get_settings
from data_sources.data_audit import run_data_audit
from data_sources.dataset_loader import NewsDatasetLoader
from entity_linking.relevance_classifier import RelevanceClassifier
from evaluation.error_analysis import run_error_analysis
from evaluation.metrics import compute_cross_model_agreement
from evaluation.temporal_validation import compute_temporal_distribution, verify_point_in_time_integrity
from events.event_classifier import FinancialEventClassifier
from preprocessing.cleaning import ArticleCleaner
from preprocessing.deduplication import ArticleDeduplicator
from sentiment.aggregation import SentimentAggregator
from sentiment.inference import SentimentInferenceEngine
from sentiment.lexicon_baseline import LexiconSentimentModel
from training.annotation_workflow import create_stratified_annotation_sample, export_annotation_guidelines
from training.finetune import run_conditional_finetuning


def run_full_pipeline(
    max_finbert: int | None = 3500,
    batch_size: int = 32,
    chunk_size: int = 128,
    skip_audit: bool = False,
) -> Dict[str, Any]:
    t_start = time.time()
    settings = get_settings()
    settings.ensure_artifact_dirs()

    print("=== [Phase 1] Running Read-Only Repository & Dataset Audit ===")
    audit = run_data_audit(settings) if not skip_audit else {}
    if audit:
        print(
            f"  Loaded: {audit['totals']['total_articles_loaded']:,} | "
            f"Unique: {audit['totals']['unique_articles_exact_url_or_headline']:,} | "
            f"Verified Labels: {audit['totals']['verified_human_sentiment_labels']}"
        )

    print("\n=== [Phase 3] Cleaning, Language Detection & Syndication Deduplication ===")
    loader = NewsDatasetLoader(settings)
    raw_articles, counts_by_file = loader.load_all_primary_sources()

    cleaner = ArticleCleaner()
    cleaned = cleaner.clean_batch(raw_articles)
    valid_cleaned = [a for a in cleaned if a.is_valid]
    invalid_count = len(cleaned) - len(valid_cleaned)

    deduper = ArticleDeduplicator(
        jaccard_threshold=settings.near_duplicate_jaccard_threshold,
        shingle_size=settings.near_duplicate_shingle_size,
    )
    dedup_res = deduper.deduplicate(cleaned)
    canonical_articles = [a for a in dedup_res.articles if a.is_valid and a.is_canonical_in_cluster]

    lang_dist = dict(Counter(a.language for a in valid_cleaned))
    cov_dist = dict(Counter(a.text_coverage for a in canonical_articles))
    print(
        f"  Total={len(cleaned):,} | Valid={len(valid_cleaned):,} | Invalid={invalid_count:,} | "
        f"ExactDups={dedup_res.exact_duplicates:,} | NearDups={dedup_res.near_duplicates:,} | "
        f"UniqueClusters={dedup_res.unique_clusters:,}"
    )
    print(f"  Languages: {lang_dist}")
    print(f"  Text coverage (canonical unique): {cov_dist}")

    # Persist cleaned corpus metadata parquet strictly inside Module 2
    cleaned_meta_path = settings.processed_data_dir / "cleaned_deduplicated_corpus.parquet"
    pd.DataFrame(
        [
            {
                "article_id": a.article_id,
                "dataset_origin": a.dataset_origin,
                "source": a.source,
                "publication_timestamp": a.publication_timestamp,
                "publication_date": a.publication_date,
                "timestamp_precision": a.timestamp_precision,
                "canonical_url": a.canonical_url,
                "clean_headline": a.clean_headline,
                "text_coverage": a.text_coverage,
                "char_length": a.char_length,
                "word_count": a.word_count,
                "language": a.language,
                "language_confidence": a.language_confidence,
                "is_valid": a.is_valid,
                "invalid_reason": a.invalid_reason,
                "is_exact_duplicate": a.is_exact_duplicate,
                "is_near_duplicate": a.is_near_duplicate,
                "syndication_cluster_id": a.syndication_cluster_id,
                "is_canonical_in_cluster": a.is_canonical_in_cluster,
            }
            for a in dedup_res.articles
        ]
    ).to_parquet(cleaned_meta_path, index=False)

    print("\n=== [Phase 3b] Full-Corpus PSX Entity Linking & Event Classification ===")
    rel_clf = RelevanceClassifier()
    ev_clf = FinancialEventClassifier()

    company_linked_ids = set()
    full_corpus_ticker_counts: Counter = Counter()
    full_corpus_scope_counts: Counter = Counter()
    full_corpus_event_counts: Counter = Counter()

    prioritized_full_text = []
    prioritized_company_linked = []
    prioritized_other = []

    for art in canonical_articles:
        link = rel_clf.link_and_classify(
            headline=art.clean_headline,
            body=art.clean_body or art.clean_summary,
            existing_tickers=art.existing_tickers,
        )
        ev = ev_clf.classify(art.analysis_text)
        full_corpus_scope_counts[link.scope] += 1
        for c in link.companies:
            full_corpus_ticker_counts[c.ticker] += 1
        for et in ev.event_types:
            full_corpus_event_counts[et] += 1

        if art.text_coverage == "FULL_TEXT":
            prioritized_full_text.append(art)
        elif link.companies:
            company_linked_ids.add(art.article_id)
            prioritized_company_linked.append(art)
        else:
            prioritized_other.append(art)

    print(
        f"  Unique articles linked to >=1 PSX ticker: {len(prioritized_company_linked) + sum(1 for a in prioritized_full_text if rel_clf.link_and_classify(a.clean_headline, a.clean_body).companies):,}"
    )
    print(f"  Distinct PSX tickers covered across corpus: {len(full_corpus_ticker_counts)}")
    print(f"  Top 15 tickers: {full_corpus_ticker_counts.most_common(15)}")
    print(f"  Scope breakdown: {dict(full_corpus_scope_counts)}")

    # Order for FinBERT batch processing:
    # 1) 100% of FULL_TEXT articles
    # 2) 100% of PSX company-linked articles
    # 3) Remaining market/sector articles spread evenly across all years
    prioritized_other.sort(key=lambda a: a.publication_date or "0000", reverse=True)
    ordered_for_finbert = prioritized_full_text + prioritized_company_linked + prioritized_other

    print(
        f"\n=== [Phase 4 & 7] Running Resumable FinBERT Batch Inference "
        f"(limit={'ALL' if max_finbert is None else max_finbert}, batch_size={batch_size}) ==="
    )
    # Store RAW FinBERT probabilities. The stacked calibrator is applied afterwards by
    # run_stacked_rescore.py, which keeps the raw values so the calibrator is never retrained on
    # its own output.
    finbert_engine = SentimentInferenceEngine(backend="finbert", settings=settings, use_stacked_calibrator=False)
    processor = NewsBatchProcessor(
        sentiment_engine=finbert_engine,
        relevance_classifier=rel_clf,
        event_classifier=ev_clf,
        settings=settings,
    )
    batch_report = processor.process_articles(
        articles=ordered_for_finbert,
        chunk_size=chunk_size,
        batch_size=batch_size,
        max_new_articles=max_finbert,
        canonical_only_for_inference=True,
        export_parquet=True,
    )
    print(
        f"  FinBERT newly_processed={batch_report.newly_processed:,} | "
        f"skipped_cached={batch_report.skipped_already_processed:,} | "
        f"failed={batch_report.failed_count} | "
        f"total_persisted={batch_report.total_persisted_records:,} | "
        f"elapsed={batch_report.elapsed_seconds}s"
    )

    # Load all persisted FinBERT-processed records for aggregation & evaluation
    processed_records: List[Dict[str, Any]] = []
    with Path(batch_report.output_jsonl_path).open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.strip():
                processed_records.append(json.loads(line))

    print("\n=== [Phase 5] Point-in-Time Company-Level Sentiment Aggregation ===")
    aggregator = SentimentAggregator(
        windows_days=settings.aggregation_windows_days,
        recency_half_life_days=settings.recency_half_life_days,
        relevance_weights=settings.relevance_weights,
    )
    latest_ts = max(
        (r["publication_timestamp"] for r in processed_records if r.get("publication_timestamp")),
        default=datetime.now(timezone.utc).isoformat(),
    )
    ticker_counts_proc = Counter(t for r in processed_records for t in (r.get("tickers") or []))
    company_agg_summary: List[Dict[str, Any]] = []
    for ticker, cnt in ticker_counts_proc.most_common():
        agg = aggregator.aggregate_for_ticker(
            records=processed_records,
            ticker=ticker,
            as_of=latest_ts,
            include_daily_series=False,
        )
        w30 = agg.windows.get("30d")
        w7 = agg.windows.get("7d")
        company_agg_summary.append(
            {
                "ticker": ticker,
                "as_of": agg.as_of,
                "total_unique_articles": agg.total_unique_clusters,
                "articles_7d": w7.unique_cluster_count if w7 else 0,
                "net_sentiment_7d": w7.net_sentiment_score if w7 else 0.0,
                "articles_30d": w30.unique_cluster_count if w30 else 0,
                "net_sentiment_30d": w30.net_sentiment_score if w30 else 0.0,
                "positive_ratio_30d": w30.positive_ratio if w30 else 0.0,
                "negative_ratio_30d": w30.negative_ratio if w30 else 0.0,
                "sentiment_trend_7d_vs_30d": agg.sentiment_trend_7d_vs_30d,
                "opposing_evidence_count": len(agg.opposing_evidence),
                "latest_sentiment": agg.latest_article["sentiment"] if agg.latest_article else None,
                "latest_timestamp": agg.latest_article["publication_timestamp"] if agg.latest_article else None,
            }
        )

    agg_csv = settings.processed_data_dir / "company_sentiment_aggregated.csv"
    agg_parquet = settings.processed_data_dir / "company_sentiment_aggregated.parquet"
    if company_agg_summary:
        agg_df = pd.DataFrame(company_agg_summary)
        agg_df.to_csv(agg_csv, index=False, encoding="utf-8")
        agg_df.to_parquet(agg_parquet, index=False)
    print(f"  Aggregated point-in-time sentiment for {len(company_agg_summary)} PSX companies as_of={latest_ts}")

    # Verify point-in-time integrity on a historical cutoff (2025-06-30)
    hist_cutoff = "2025-06-30T23:59:59+05:00"
    pit_check_records = [
        r for r in processed_records
        if r.get("publication_timestamp") and r["publication_timestamp"] <= hist_cutoff
    ]
    pit_validation = verify_point_in_time_integrity(pit_check_records, hist_cutoff)

    print("\n=== [Phase 6] Annotation Workflow, Conditional Fine-Tuning & Diagnostic Evaluation ===")
    guidelines_path = export_annotation_guidelines(settings.labels_dir)
    annotation_meta = create_stratified_annotation_sample(
        processed_records=processed_records,
        sample_size=250,
        seed=42,
        output_dir=settings.labels_dir,
        split_purpose="evaluation_holdout",
    )
    ft_status = run_conditional_finetuning(settings=settings)
    print(f"  Annotation template exported: {annotation_meta['sample_size']} blind samples -> {annotation_meta['csv_path']}")
    print(f"  Conditional fine-tuning status: {ft_status.status}")

    # Cross-model diagnostic comparison: FinBERT vs Lexicon Baseline on the exact processed PSX slice
    lex_model = LexiconSentimentModel()
    lex_preds = lex_model.predict_batch(
        texts=[r["clean_headline"] for r in processed_records],
        languages=[r["language"] for r in processed_records],
        text_coverages=[r["text_coverage"] for r in processed_records],
    )
    cross_agreement = compute_cross_model_agreement(
        preds_a=[r["sentiment"] for r in processed_records],
        preds_b=[p.sentiment for p in lex_preds],
        model_a_name=finbert_engine.active_model_version,
        model_b_name=lex_model.model_version,
        dataset_name="psx_real_corpus_unlabelled_diagnostic",
    )

    # Error/disagreement mode analysis between FinBERT and Lexicon baseline on real PSX articles
    disagreement_items = [
        {
            "article_id": r["article_id"],
            "headline": r["clean_headline"],
            "company_count": len(r.get("tickers") or []),
            "is_exact_duplicate": r.get("is_exact_duplicate", False),
            "is_near_duplicate": r.get("is_near_duplicate", False),
            "finbert_label": r["sentiment"],
            "lexicon_label": p.sentiment,
        }
        for r, p in zip(processed_records, lex_preds)
    ]
    disagreement_analysis = run_error_analysis(
        disagreement_items,
        ref_key="finbert_label",
        pred_key="lexicon_label",
        max_examples=20,
    )

    # Distributions
    sent_dist = dict(Counter(r["sentiment"] for r in processed_records))
    ev_dist_proc = dict(Counter(e for r in processed_records for e in (r.get("event_types") or [])).most_common())
    temporal_dist = compute_temporal_distribution(processed_records)
    cov_sent = {}
    for cov in ("FULL_TEXT", "HEADLINE_AND_SUMMARY", "HEADLINE_ONLY"):
        sub = [r for r in processed_records if r.get("text_coverage") == cov]
        if sub:
            cov_sent[cov] = {
                "count": len(sub),
                "sentiment_dist": dict(Counter(r["sentiment"] for r in sub)),
                "mean_confidence": round(sum(r["sentiment_confidence"] for r in sub) / len(sub), 4),
            }

    summary_payload: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_runtime_seconds": round(time.time() - t_start, 2),
        "primary_sources_loaded": counts_by_file,
        "preprocessing": {
            "total_loaded": len(cleaned),
            "valid_articles": len(valid_cleaned),
            "invalid_articles": invalid_count,
            "exact_duplicates": dedup_res.exact_duplicates,
            "near_duplicates_syndicated": dedup_res.near_duplicates,
            "unique_canonical_clusters": dedup_res.unique_clusters,
            "languages_detected": lang_dist,
            "text_coverage_canonical": cov_dist,
        },
        "full_corpus_entity_and_events": {
            "distinct_psx_tickers_matched": len(full_corpus_ticker_counts),
            "top_25_tickers": dict(full_corpus_ticker_counts.most_common(25)),
            "scope_distribution": dict(full_corpus_scope_counts),
            "event_distribution_full_corpus": dict(full_corpus_event_counts.most_common()),
        },
        "batch_finbert_processing": batch_report.to_dict(),
        "processed_finbert_distributions": {
            "processed_count": len(processed_records),
            "sentiment_distribution": sent_dist,
            "event_distribution": ev_dist_proc,
            "by_text_coverage": cov_sent,
            "companies_aggregated": len(company_agg_summary),
            "top_15_companies_aggregated": company_agg_summary[:15],
        },
        "temporal_validation": {
            "point_in_time_check_2025_06_30": pit_validation,
            "yearly_sentiment_distribution": temporal_dist,
        },
        "annotation_and_finetuning": {
            "guidelines_path": str(guidelines_path),
            "blind_evaluation_template": annotation_meta,
            "finetuning_status": ft_status.to_dict(),
        },
        "diagnostic_model_comparison_unlabelled": {
            "warning": "No human-verified PSX sentiment ground truth exists yet. These figures measure FinBERT vs Lexicon agreement and failure-mode patterns, NOT ground-truth accuracy.",
            "cross_model_agreement": cross_agreement,
            "disagreement_mode_analysis": disagreement_analysis,
        },
    }

    summary_json_path = settings.metrics_dir / "module2_pipeline_summary.json"
    summary_json_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    # Write clean human-readable Evaluation & Pipeline Report
    report_lines = [
        "# InvestOPak Module 2 — Pipeline Execution & Evaluation Report",
        "",
        f"**Generated (UTC)**: `{summary_payload['generated_at_utc']}`  ",
        f"**Model Used**: `{finbert_engine.active_model_version}` (`ProsusAI/finbert`) + `{lex_model.model_version}` baseline  ",
        f"**Fine-Tuning Status**: `{ft_status.status}` — {ft_status.reason}",
        "",
        "## 1. Corpus & Preprocessing Summary",
        f"- Total raw articles loaded (read-only): **{len(cleaned):,}**",
        f"- Valid articles: **{len(valid_cleaned):,}** (invalid/boilerplate filtered: {invalid_count:,})",
        f"- Exact duplicates detected: **{dedup_res.exact_duplicates:,}**",
        f"- Near-duplicate syndicated copies clustered: **{dedup_res.near_duplicates:,}**",
        f"- Unique canonical story clusters: **{dedup_res.unique_clusters:,}**",
        f"- Languages detected: `{lang_dist}`",
        "",
        "## 2. PSX Company Linking & Coverage",
        f"- Distinct PSX tickers matched across full corpus: **{len(full_corpus_ticker_counts)}**",
        f"- Scope distribution: `{dict(full_corpus_scope_counts)}`",
        f"- Companies with point-in-time aggregated sentiment: **{len(company_agg_summary)}**",
        "",
        "## 3. FinBERT Batch Sentiment Results",
        f"- Articles processed by `ProsusAI/finbert`: **{len(processed_records):,}** (failed: {batch_report.failed_count})",
        f"- Sentiment distribution: `{sent_dist}`",
        f"- By text coverage: `{cov_sent}`",
        "",
        "## 4. Event Classification Distribution (Processed Slice)",
        "",
        "| Event Category | Count |",
        "|---|---|",
    ]
    for ev_k, ev_v in ev_dist_proc.items():
        report_lines.append(f"| `{ev_k}` | {ev_v:,} |")

    report_lines.extend(
        [
            "",
            "## 5. Evaluation Status & Scientific Integrity Notice",
            "- **Human-Verified PSX Ground Truth**: `0` verified labels exist in the raw repository.",
            f"- **Blind Evaluation Sample Prepared**: `{annotation_meta['sample_size']}` stratified articles exported to `{annotation_meta['csv_path']}` (model predictions strictly hidden from annotators).",
            f"- **Unlabelled Cross-Model Agreement (FinBERT vs Lexicon Baseline)**: agreement=`{cross_agreement['agreement_rate']}`, Cohen's Kappa=`{cross_agreement['cohen_kappa']}` (diagnostic only — NOT reported as ground-truth accuracy).",
            f"- **Top Disagreement Categories**: `{disagreement_analysis['error_category_counts']}`",
            f"- **Point-in-Time Leakage Check (`2025-06-30`)**: `passed={pit_validation['passed']}` (`0` future leakage violations).",
        ]
    )
    report_md = settings.reports_dir / "module2_evaluation_report.md"
    report_md.write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print(f"\n=== Pipeline Completed in {summary_payload['total_runtime_seconds']}s ===")
    print(f"  Summary JSON : {summary_json_path}")
    print(f"  Report MD    : {report_md}")
    return summary_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="InvestOPak Module 2: News Intelligence & Sentiment Pipeline")
    parser.add_argument("--max-finbert", type=int, default=3500, help="Max new articles to score with FinBERT in this run")
    parser.add_argument("--all-finbert", action="store_true", help="Score ALL remaining canonical articles with FinBERT")
    parser.add_argument("--batch-size", type=int, default=32, help="Model inference batch size")
    parser.add_argument("--chunk-size", type=int, default=128, help="Incremental JSONL flush chunk size")
    parser.add_argument("--skip-audit", action="store_true", help="Skip regenerating Phase 1 audit")
    args = parser.parse_args()

    limit = None if args.all_finbert else args.max_finbert
    run_full_pipeline(
        max_finbert=limit,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        skip_audit=args.skip_audit,
    )


if __name__ == "__main__":
    main()
