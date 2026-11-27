"""Incremental, resumable batch-processing pipeline for the collected PSX news corpus.

Features:
- Never modifies original datasets (read-only input, Module 2 artifacts output).
- Skips already-processed `(article_id, model_version)` combinations on restart.
- Streams/chunks inference on CPU or GPU and flushes JSONL incrementally after every chunk.
- Logs any per-article failures to `failed_articles.jsonl` without crashing the batch.
- Tracks progress in `batch_progress.json` and builds consolidated Parquet outputs.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

from config.settings import Module2Settings, get_settings
from entity_linking.relevance_classifier import RelevanceClassifier
from events.event_classifier import FinancialEventClassifier
from explainability.evidence_extractor import EvidenceExtractor
from preprocessing.cleaning import CleanedArticle
from sentiment.inference import SentimentInferenceEngine


@dataclass
class BatchProcessingReport:
    model_version: str
    total_input_articles: int
    skipped_already_processed: int
    skipped_invalid: int
    newly_processed: int
    failed_count: int
    total_persisted_records: int
    elapsed_seconds: float
    output_jsonl_path: str
    output_parquet_path: str
    failed_log_path: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class NewsBatchProcessor:
    """Chunked, checkpointed, restart-safe batch processor."""

    def __init__(
        self,
        sentiment_engine: SentimentInferenceEngine,
        relevance_classifier: Optional[RelevanceClassifier] = None,
        event_classifier: Optional[FinancialEventClassifier] = None,
        evidence_extractor: Optional[EvidenceExtractor] = None,
        output_dir: Optional[Path] = None,
        settings: Optional[Module2Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.sentiment_engine = sentiment_engine
        self.relevance_classifier = relevance_classifier or RelevanceClassifier()
        self.event_classifier = event_classifier or FinancialEventClassifier()
        self.evidence_extractor = evidence_extractor or EvidenceExtractor()

        self.output_dir = output_dir or self.settings.processed_data_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.output_jsonl = self.output_dir / "processed_articles.jsonl"
        self.output_parquet = self.output_dir / "processed_articles.parquet"
        self.failed_jsonl = self.output_dir / "failed_articles.jsonl"
        self.progress_json = self.output_dir / "batch_progress.json"

    def _load_completed_keys(self) -> Set[Tuple[str, str]]:
        """Read existing `(article_id, model_version)` pairs for idempotent incremental resume."""
        completed: Set[Tuple[str, str]] = set()
        if not self.output_jsonl.exists():
            return completed
        with self.output_jsonl.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    aid = rec.get("article_id")
                    mv = rec.get("model_version")
                    if aid and mv:
                        completed.add((str(aid), str(mv)))
                except json.JSONDecodeError:
                    continue
        return completed

    def _write_progress(self, payload: Dict[str, Any]) -> None:
        self.progress_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def process_articles(
        self,
        articles: Sequence[CleanedArticle],
        chunk_size: int = 128,
        batch_size: int = 32,
        max_new_articles: Optional[int] = None,
        canonical_only_for_inference: bool = False,
        export_parquet: bool = True,
    ) -> BatchProcessingReport:
        """Process cleaned articles incrementally, skipping already-completed (article_id, model_version)."""
        t0 = time.time()
        model_ver = self.sentiment_engine.active_model_version
        completed = self._load_completed_keys()

        skipped_existing = 0
        skipped_invalid = 0
        todo: List[CleanedArticle] = []

        for art in articles:
            if not art.is_valid:
                skipped_invalid += 1
                continue
            if canonical_only_for_inference and not art.is_canonical_in_cluster:
                continue
            if (art.article_id, model_ver) in completed:
                skipped_existing += 1
                continue
            todo.append(art)

        if max_new_articles is not None:
            todo = todo[:max_new_articles]

        newly_processed = 0
        failed_count = 0

        for start in range(0, len(todo), chunk_size):
            chunk = todo[start : start + chunk_size]
            chunk_records: List[Dict[str, Any]] = []
            chunk_failures: List[Dict[str, Any]] = []

            try:
                # 1. Batched neural/lexicon sentiment inference for the entire chunk
                preds = self.sentiment_engine.predict_batch(
                    texts=[a.analysis_text for a in chunk],
                    languages=[a.language for a in chunk],
                    text_coverages=[a.text_coverage for a in chunk],
                    batch_size=batch_size,
                )

                # 2. Per-article entity linking, company-specific sentiment, events & evidence
                for art, pred in zip(chunk, preds):
                    try:
                        link_res = self.relevance_classifier.link_and_classify(
                            headline=art.clean_headline,
                            body=art.clean_body or art.clean_summary,
                            existing_tickers=art.existing_tickers,
                        )
                        comp_sents = self.sentiment_engine.predict_company_sentiments(
                            analysis_text=art.analysis_text,
                            article_pred=pred,
                            companies=link_res.companies,
                        )
                        ev_res = self.event_classifier.classify(art.analysis_text)
                        evidence = self.evidence_extractor.extract(
                            article_id=art.article_id,
                            analysis_text=art.analysis_text,
                            original_url=art.original_url,
                            publication_timestamp=art.publication_timestamp,
                            source=art.source,
                            sentiment=pred.sentiment,
                            companies=link_res.companies,
                            events=ev_res.events,
                        )

                        rec = {
                            "article_id": art.article_id,
                            "dataset_origin": art.dataset_origin,
                            "publication_timestamp": art.publication_timestamp,
                            "publication_date": art.publication_date,
                            "timestamp_precision": art.timestamp_precision,
                            "source": art.source,
                            "original_url": art.original_url,
                            "canonical_url": art.canonical_url,
                            "language": art.language,
                            "language_confidence": art.language_confidence,
                            "original_headline": art.original_headline,
                            "clean_headline": art.clean_headline,
                            "text_coverage": art.text_coverage,
                            "char_length": art.char_length,
                            "word_count": art.word_count,
                            "is_valid": art.is_valid,
                            "is_exact_duplicate": art.is_exact_duplicate,
                            "is_near_duplicate": art.is_near_duplicate,
                            "syndication_cluster_id": art.syndication_cluster_id,
                            "is_canonical_in_cluster": art.is_canonical_in_cluster,
                            "scope": link_res.scope,
                            "sectors": link_res.sectors,
                            "companies": [c.to_dict() for c in link_res.companies],
                            "tickers": [c.ticker for c in link_res.companies],
                            "sentiment": pred.sentiment,
                            "sentiment_probabilities": pred.probabilities,
                            "sentiment_confidence": pred.confidence,
                            "is_calibrated": pred.is_calibrated,
                            "company_sentiments": [cs.to_dict() for cs in comp_sents],
                            "event_types": ev_res.event_types,
                            "events": [e.to_dict() for e in ev_res.events],
                            "evidence": evidence.to_dict(),
                            "model_name": pred.model_name,
                            "model_version": pred.model_version,
                            "inference_timestamp": pred.inference_timestamp,
                            "reliability_limitations": pred.reliability_limitations,
                        }
                        chunk_records.append(rec)
                    except Exception as art_exc:
                        chunk_failures.append(
                            {
                                "article_id": art.article_id,
                                "model_version": model_ver,
                                "error": f"{type(art_exc).__name__}: {art_exc}",
                                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                            }
                        )
            except Exception as chunk_exc:
                for art in chunk:
                    chunk_failures.append(
                        {
                            "article_id": art.article_id,
                            "model_version": model_ver,
                            "error": f"chunk_error:{type(chunk_exc).__name__}: {chunk_exc}",
                            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                        }
                    )

            # Flush chunk immediately to JSONL for safe restart
            if chunk_records:
                with self.output_jsonl.open("a", encoding="utf-8") as out_f:
                    for r in chunk_records:
                        out_f.write(json.dumps(r, ensure_ascii=False) + "\n")
                newly_processed += len(chunk_records)

            if chunk_failures:
                with self.failed_jsonl.open("a", encoding="utf-8") as fail_f:
                    for f_rec in chunk_failures:
                        fail_f.write(json.dumps(f_rec, ensure_ascii=False) + "\n")
                failed_count += len(chunk_failures)

            self._write_progress(
                {
                    "model_version": model_ver,
                    "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                    "target_new_articles": len(todo),
                    "newly_processed": newly_processed,
                    "failed_count": failed_count,
                    "skipped_already_processed": skipped_existing,
                    "elapsed_seconds": round(time.time() - t0, 2),
                }
            )

        # Load persisted count & export compact Parquet for fast analytics / API queries
        total_persisted = 0
        if export_parquet and self.output_jsonl.exists():
            all_rows: List[Dict[str, Any]] = []
            with self.output_jsonl.open("r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    if line.strip():
                        all_rows.append(json.loads(line))
            total_persisted = len(all_rows)
            if all_rows:
                # Flatten complex columns as JSON strings for strict Arrow compatibility
                flat_rows = []
                for r in all_rows:
                    flat_rows.append(
                        {
                            "article_id": r["article_id"],
                            "publication_timestamp": r["publication_timestamp"],
                            "publication_date": r["publication_date"],
                            "source": r["source"],
                            "original_url": r["original_url"],
                            "language": r["language"],
                            "clean_headline": r["clean_headline"],
                            "text_coverage": r["text_coverage"],
                            "syndication_cluster_id": r["syndication_cluster_id"],
                            "is_canonical_in_cluster": r["is_canonical_in_cluster"],
                            "scope": r["scope"],
                            "tickers_pipe": "|".join(r.get("tickers") or []),
                            "sectors_pipe": "|".join(r.get("sectors") or []),
                            "sentiment": r["sentiment"],
                            "prob_positive": r["sentiment_probabilities"]["POSITIVE"],
                            "prob_negative": r["sentiment_probabilities"]["NEGATIVE"],
                            "prob_neutral": r["sentiment_probabilities"]["NEUTRAL"],
                            # Keep FinBERT's raw scores (written by run_stacked_rescore.py) so the
                            # calibrator is never retrained or evaluated on its own output.
                            "finbert_raw_sentiment": r.get("finbert_raw_sentiment"),
                            "finbert_raw_prob_positive": (r.get("finbert_raw_probabilities") or {}).get("POSITIVE"),
                            "finbert_raw_prob_negative": (r.get("finbert_raw_probabilities") or {}).get("NEGATIVE"),
                            "finbert_raw_prob_neutral": (r.get("finbert_raw_probabilities") or {}).get("NEUTRAL"),
                            "sentiment_confidence": r["sentiment_confidence"],
                            "event_types_pipe": "|".join(r.get("event_types") or []),
                            "model_version": r["model_version"],
                            "inference_timestamp": r["inference_timestamp"],
                        }
                    )
                pd.DataFrame(flat_rows).to_parquet(self.output_parquet, index=False)
        elif self.output_jsonl.exists():
            total_persisted = sum(1 for line in self.output_jsonl.open("r", encoding="utf-8") if line.strip())

        return BatchProcessingReport(
            model_version=model_ver,
            total_input_articles=len(articles),
            skipped_already_processed=skipped_existing,
            skipped_invalid=skipped_invalid,
            newly_processed=newly_processed,
            failed_count=failed_count,
            total_persisted_records=total_persisted,
            elapsed_seconds=round(time.time() - t0, 2),
            output_jsonl_path=str(self.output_jsonl),
            output_parquet_path=str(self.output_parquet),
            failed_log_path=str(self.failed_jsonl),
        )
