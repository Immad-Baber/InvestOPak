"""Tests for incremental batch restart idempotency, label verification, and conditional fine-tuning."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from batch.processor import NewsBatchProcessor
from data_sources.schema_mapper import CanonicalArticle
from preprocessing.cleaning import ArticleCleaner
from preprocessing.deduplication import ArticleDeduplicator
from sentiment.inference import SentimentInferenceEngine
from training.annotation_workflow import compute_inter_annotator_agreement
from training.finetune import run_conditional_finetuning
from training.prepare_labels import chronological_cluster_split, load_and_validate_verified_labels


def test_batch_processor_idempotent_restart_skips_completed(tmp_path: Path):
    cleaner = ArticleCleaner()
    raw = [
        CanonicalArticle("b1", "OGDC profit rises 20% in Q1", "", "", "2026-08-01", "DAWN", "https://ex.com/b1", "syn"),
        CanonicalArticle("b2", "Lucky Cement posts decline in quarterly earnings", "", "", "2026-08-02", "Profit", "https://ex.com/b2", "syn"),
        CanonicalArticle("b3", "HBL board meets next week", "", "", "2026-08-03", "Tribune", "https://ex.com/b3", "syn"),
    ]
    cleaned = ArticleDeduplicator().deduplicate(cleaner.clean_batch(raw)).articles
    engine = SentimentInferenceEngine(backend="lexicon")
    proc = NewsBatchProcessor(sentiment_engine=engine, output_dir=tmp_path)

    # First run processes 2 articles (simulating interruption after chunk 1)
    r1 = proc.process_articles(cleaned, chunk_size=2, max_new_articles=2)
    assert r1.newly_processed == 2
    assert r1.skipped_already_processed == 0

    # Second run resumes safely, skipping the 2 already-completed articles and finishing the 3rd
    r2 = proc.process_articles(cleaned, chunk_size=2, max_new_articles=None)
    assert r2.skipped_already_processed == 2
    assert r2.newly_processed == 1
    assert r2.total_persisted_records == 3

    # Third run does ZERO redundant work
    r3 = proc.process_articles(cleaned, chunk_size=2)
    assert r3.skipped_already_processed == 3
    assert r3.newly_processed == 0


def test_label_validation_rejects_unverified_and_blocks_finetuning(tmp_path: Path):
    unverified_csv = tmp_path / "pseudo_labels.csv"
    pd.DataFrame(
        [
            {"article_id": f"p{i}", "headline": "OGDC profit", "adjudicated_article_sentiment": "POSITIVE", "is_human_verified": False}
            for i in range(400)
        ]
    ).to_csv(unverified_csv, index=False)

    clean_df, audit = load_and_validate_verified_labels(unverified_csv)
    assert clean_df.empty
    assert audit.rejected_unverified_rows == 400
    assert audit.is_sufficient_for_finetuning is False

    ft_status = run_conditional_finetuning(verified_labels_path=unverified_csv)
    assert ft_status.executed is False
    assert ft_status.status == "BLOCKED_INSUFFICIENT_VERIFIED_LABELS"


def test_chronological_cluster_split_prevents_leakage_and_agreement_works():
    df = pd.DataFrame([
        {"article_id": "1", "syndication_cluster_id": "c1", "publication_timestamp": "2024-01-01T00:00:00+05:00", "gold_label": "POSITIVE"},
        {"article_id": "2", "syndication_cluster_id": "c1", "publication_timestamp": "2024-01-01T05:00:00+05:00", "gold_label": "POSITIVE"},
        {"article_id": "3", "syndication_cluster_id": "c2", "publication_timestamp": "2024-06-01T00:00:00+05:00", "gold_label": "NEGATIVE"},
        {"article_id": "4", "syndication_cluster_id": "c3", "publication_timestamp": "2025-01-01T00:00:00+05:00", "gold_label": "NEUTRAL"},
        {"article_id": "5", "syndication_cluster_id": "c4", "publication_timestamp": "2025-06-01T00:00:00+05:00", "gold_label": "POSITIVE"},
        {"article_id": "6", "syndication_cluster_id": "c5", "publication_timestamp": "2026-01-01T00:00:00+05:00", "gold_label": "NEGATIVE"},
    ])
    tr, va, te = chronological_cluster_split(df, train_ratio=0.6, val_ratio=0.2)
    # Cluster c1 must NOT be split across train/val/test
    assert set(tr["syndication_cluster_id"]).isdisjoint(set(va["syndication_cluster_id"]))
    assert set(tr["syndication_cluster_id"]).isdisjoint(set(te["syndication_cluster_id"]))
    assert set(va["syndication_cluster_id"]).isdisjoint(set(te["syndication_cluster_id"]))

    iaa = compute_inter_annotator_agreement([
        ["POSITIVE", "NEGATIVE", "NEUTRAL", "POSITIVE", "NEGATIVE"],
        ["POSITIVE", "NEGATIVE", "NEUTRAL", "POSITIVE", "NEUTRAL"],
    ])
    assert iaa["unanimous_agreement_rate"] == 0.8
    assert iaa["fleiss_kappa"] > 0.6
