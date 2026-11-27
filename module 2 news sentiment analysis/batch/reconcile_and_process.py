r"""Module 0 v1.0.1 Reconciliation & Full-Corpus Incremental FinBERT Batch Runner (Task 5).

Guarantees:
1. Reads strictly read-only from Module 0 `v1.0.1` `news_cleaned.parquet` (40,496 canonical PIT articles).
2. Reconciles existing Module 2 predictions in `processed_articles.jsonl` against Module 0 canonical
   `article_id`s (matching exact `article_id` OR `canonical_url`), preserving already-computed FinBERT
   probabilities without redundant inference and guaranteeing ZERO double counting or silent skips.
3. Processes all remaining canonical articles in length-bucketed, incremental checkpointed chunks
   using exact `ProsusAI/finbert` (zero approximation) with safe resume after interruption.
4. Exports reconciled `processed_articles.jsonl` + `processed_articles.parquet` + reconciliation audit JSON.

Usage:
    python "PSX-prototype-\module 2 news sentiment analysis\batch\reconcile_and_process.py"
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import torch

MODULE_ROOT = Path(__file__).resolve().parent.parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from batch.processor import NewsBatchProcessor
from config.settings import Module2Settings, get_settings
from data_sources.module0_connector import Module0ReadOnlyConnector
from entity_linking.relevance_classifier import RelevanceClassifier
from events.event_classifier import FinancialEventClassifier
from preprocessing.cleaning import CleanedArticle
from sentiment.inference import SentimentInferenceEngine


def reconcile_existing_predictions_to_module0(
    canonical_articles: List[CleanedArticle],
    existing_jsonl_path: Path,
    reconciled_jsonl_path: Path,
    model_version: str,
) -> Dict[str, Any]:
    """Reconcile existing FinBERT JSONL records against Module 0 v1.0.1 canonical article IDs.

    Returns exact counts of reused exact-ID matches, URL-remapped matches, obsolete/non-canonical
    records dropped, and remaining articles needing FinBERT inference.
    """
    m0_by_id: Dict[str, CleanedArticle] = {a.article_id: a for a in canonical_articles}
    m0_by_url: Dict[str, CleanedArticle] = {
        a.canonical_url: a for a in canonical_articles if a.canonical_url
    }

    existing_by_id: Dict[str, Dict[str, Any]] = {}
    existing_by_url: Dict[str, Dict[str, Any]] = {}
    raw_existing_count = 0

    if existing_jsonl_path.exists():
        with existing_jsonl_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                s = line.strip()
                if not s:
                    continue
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    continue
                if rec.get("model_version") != model_version:
                    continue
                raw_existing_count += 1
                aid = str(rec.get("article_id") or "")
                curl = str(rec.get("canonical_url") or "")
                if aid and aid not in existing_by_id:
                    existing_by_id[aid] = rec
                if curl and curl not in existing_by_url:
                    existing_by_url[curl] = rec

    reconciled_records: List[Dict[str, Any]] = []
    seen_canonical_ids = set()
    reused_exact_id = 0
    reused_by_url_remap = 0

    for art in canonical_articles:
        matched_rec: Optional[Dict[str, Any]] = None
        match_mode = None
        if art.article_id in existing_by_id:
            matched_rec = existing_by_id[art.article_id]
            match_mode = "exact_article_id"
        elif art.canonical_url and art.canonical_url in existing_by_url:
            matched_rec = existing_by_url[art.canonical_url]
            match_mode = "canonical_url_remapped_to_m0_id"

        if matched_rec is not None and art.article_id not in seen_canonical_ids:
            updated = dict(matched_rec)
            # Align canonical metadata strictly to Module 0 v1.0.1
            updated["article_id"] = art.article_id
            updated["syndication_cluster_id"] = art.syndication_cluster_id
            updated["is_canonical_in_cluster"] = True
            updated["publication_timestamp"] = art.publication_timestamp
            updated["publication_date"] = art.publication_date
            updated["source"] = art.source
            updated["canonical_url"] = art.canonical_url
            updated["original_url"] = art.original_url
            updated["text_coverage"] = art.text_coverage
            updated["module0_version"] = "v1.0.1"
            updated["reconciliation_mode"] = match_mode
            if isinstance(updated.get("evidence"), dict):
                updated["evidence"]["article_id"] = art.article_id
            reconciled_records.append(updated)
            seen_canonical_ids.add(art.article_id)
            if match_mode == "exact_article_id":
                reused_exact_id += 1
            else:
                reused_by_url_remap += 1

    # Write cleanly reconciled JSONL atomically (zero duplicate canonical IDs!)
    reconciled_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = reconciled_jsonl_path.with_suffix(".jsonl.tmp")
    with tmp_path.open("w", encoding="utf-8") as out_f:
        for r in reconciled_records:
            out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp_path.replace(reconciled_jsonl_path)

    return {
        "module0_canonical_pit_articles": len(canonical_articles),
        "raw_existing_predictions_loaded": raw_existing_count,
        "reused_exact_article_id": reused_exact_id,
        "reused_canonical_url_remapped": reused_by_url_remap,
        "total_reused_predictions": len(reconciled_records),
        "existing_excluded_not_in_m0_canonical": raw_existing_count - len(reconciled_records),
        "remaining_to_process": len(canonical_articles) - len(reconciled_records),
    }


def run_module0_integrated_finbert(
    max_new_articles: Optional[int] = None,
    batch_size: int = 32,
    chunk_size: int = 256,
    cpu_threads: Optional[int] = None,
    settings: Optional[Module2Settings] = None,
) -> Dict[str, Any]:
    """Reconcile existing FinBERT outputs with Module 0 v1.0.1 and process all remaining canonical articles."""
    t0 = time.time()
    settings = settings or get_settings()
    settings.ensure_artifact_dirs()

    n_threads = cpu_threads or (os.cpu_count() or 8)
    if not torch.cuda.is_available():
        torch.set_num_threads(n_threads)

    # 1. Verify & load Module 0 v1.0.1 strictly read-only
    m0 = Module0ReadOnlyConnector(module0_version="v1.0.1", settings=settings)
    schema_check = m0.verify_paths_and_schemas()
    if not schema_check["all_valid"]:
        raise RuntimeError(f"Module 0 v1.0.1 verification failed: {schema_check}")

    canonical_articles = m0.load_cleaned_articles(canonical_only=True, pit_eligible_only=True)
    print(f"Loaded {len(canonical_articles):,} canonical PIT-eligible articles from Module 0 v1.0.1 (read-only).")

    # 2. Reconcile existing processed_articles.jsonl against Module 0 v1.0.1 canonical IDs
    proc_jsonl = settings.processed_data_dir / "processed_articles.jsonl"
    reconcile_stats = reconcile_existing_predictions_to_module0(
        canonical_articles=canonical_articles,
        existing_jsonl_path=proc_jsonl,
        reconciled_jsonl_path=proc_jsonl,
        model_version=settings.finbert_model_version,
    )
    print(
        f"Reconciliation: reused={reconcile_stats['total_reused_predictions']:,} "
        f"(exact_id={reconcile_stats['reused_exact_article_id']:,}, url_remap={reconcile_stats['reused_canonical_url_remapped']:,}) | "
        f"excluded_non_m0={reconcile_stats['existing_excluded_not_in_m0_canonical']} | "
        f"remaining={reconcile_stats['remaining_to_process']:,}"
    )

    # 3. Sort remaining canonical articles by char_length so every 256-article chunk has ultra-tight padding!
    sorted_articles = sorted(canonical_articles, key=lambda a: (a.char_length, a.article_id))

    engine = SentimentInferenceEngine(backend="finbert", settings=settings)
    engine.finbert.local_files_only = True
    processor = NewsBatchProcessor(
        sentiment_engine=engine,
        relevance_classifier=RelevanceClassifier(),
        event_classifier=FinancialEventClassifier(),
        settings=settings,
    )

    print(
        f"Starting exact ProsusAI/finbert batch inference (cpu_threads={n_threads}, "
        f"batch_size={batch_size}, chunk_size={chunk_size}, max_new={'ALL' if max_new_articles is None else max_new_articles})..."
    )
    batch_report = processor.process_articles(
        articles=sorted_articles,
        chunk_size=chunk_size,
        batch_size=batch_size,
        max_new_articles=max_new_articles,
        canonical_only_for_inference=True,
        export_parquet=True,
    )

    # 4. Final audit: confirm zero duplicates and exact count alignment with Module 0 v1.0.1
    final_ids: List[str] = []
    sent_counter: Counter = Counter()
    event_counter: Counter = Counter()
    ticker_counter: Counter = Counter()
    cov_counter: Counter = Counter()

    with proc_jsonl.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            final_ids.append(str(r["article_id"]))
            sent_counter[str(r.get("sentiment", "UNKNOWN"))] += 1
            cov_counter[str(r.get("text_coverage", "UNKNOWN"))] += 1
            for e in (r.get("event_types") or []):
                event_counter[str(e)] += 1
            for t in (r.get("tickers") or []):
                ticker_counter[str(t)] += 1

    unique_final_ids = len(set(final_ids))
    m0_id_set = {a.article_id for a in canonical_articles}
    missing_from_final = len(m0_id_set - set(final_ids))

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "module0_schema_verification": schema_check,
        "reconciliation": reconcile_stats,
        "batch_processing": batch_report.to_dict(),
        "final_corpus_audit": {
            "total_persisted_rows": len(final_ids),
            "unique_canonical_article_ids": unique_final_ids,
            "duplicate_article_ids_in_output": len(final_ids) - unique_final_ids,
            "m0_canonical_articles_total": len(canonical_articles),
            "m0_canonical_articles_remaining_unprocessed": missing_from_final,
            "coverage_pct": round(100.0 * unique_final_ids / max(len(canonical_articles), 1), 2),
            "sentiment_distribution": dict(sent_counter),
            "text_coverage_distribution": dict(cov_counter),
            "event_distribution": dict(event_counter.most_common()),
            "distinct_psx_tickers_linked": len(ticker_counter),
            "top_20_tickers": dict(ticker_counter.most_common(20)),
        },
        "total_elapsed_seconds": round(time.time() - t0, 2),
    }

    out_audit = settings.metrics_dir / "full_corpus_finbert_reconciliation.json"
    out_audit.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"Done in {result['total_elapsed_seconds']}s | persisted={unique_final_ids:,}/{len(canonical_articles):,} "
        f"({result['final_corpus_audit']['coverage_pct']}%) | failed={batch_report.failed_count} | "
        f"sentiment={dict(sent_counter)}"
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reconcile Module 2 with Module 0 v1.0.1 and complete FinBERT processing")
    parser.add_argument("--max-new", type=int, default=None, help="Optional cap on new articles (default: ALL remaining)")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--cpu-threads", type=int, default=None)
    args = parser.parse_args()
    run_module0_integrated_finbert(
        max_new_articles=args.max_new,
        batch_size=args.batch_size,
        chunk_size=args.chunk_size,
        cpu_threads=args.cpu_threads,
    )
