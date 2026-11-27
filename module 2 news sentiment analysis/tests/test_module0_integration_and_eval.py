"""Tests for Module 0 v1.0.1 read-only integration, ID reconciliation, blind eval & PIT company features."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from batch.reconcile_and_process import reconcile_existing_predictions_to_module0
from data_sources.module0_connector import Module0ReadOnlyConnector
from evaluation.run_human_evaluation import (
    evaluate_human_verified_annotations,
    export_v101_blind_evaluation_package,
)
from preprocessing.cleaning import CleanedArticle
from config.settings import get_settings
from sentiment.pit_features import build_pit_company_sentiment_features


@pytest.mark.skipif(
    not (get_settings().repo_root / "module 0 data preparation and quality" / "artifacts" / "cleaned" / "v1.0.1"
         / "news_cleaned.parquet").exists(),
    reason="Module 0 v1.0.1 outputs not generated on this machine (artifacts/cleaned/v1.0.1 missing)",
)
def test_module0_v101_readonly_schema_verification():
    conn = Module0ReadOnlyConnector(module0_version="v1.0.1")
    check = conn.verify_paths_and_schemas()
    assert check["all_valid"] is True
    assert check["files"]["news_cleaned"]["rows"] == 40662
    assert check["files"]["company_registry_canonical"]["rows"] == 510
    assert check["files"]["news_duplicate_mapping"]["rows"] == 166


def test_reconciliation_reuses_exact_and_url_remapped_without_duplicates(tmp_path: Path):
    canon = [
        CleanedArticle(
            article_id="m0_id_1", dataset_origin="m0", source="DAWN", original_url="https://dawn.com/1",
            canonical_url="https://dawn.com/1", raw_published_at="2026-10-01", publication_timestamp="2026-10-01T00:00:00+05:00",
            publication_date="2026-10-01", timestamp_precision="DATE_ONLY", original_headline="OGDC profit rises",
            original_summary="", original_body="", clean_headline="OGDC profit rises", clean_summary="", clean_body="",
            analysis_text="OGDC profit rises", text_coverage="HEADLINE_ONLY", char_length=17, word_count=3,
            language="en", language_confidence=0.95, is_valid=True, syndication_cluster_id="news_cluster_000001", is_canonical_in_cluster=True,
        ),
        CleanedArticle(
            article_id="m0_id_2_new_hash", dataset_origin="m0", source="Profit", original_url="https://profit.pk/2",
            canonical_url="https://profit.pk/2", raw_published_at="2026-10-02", publication_timestamp="2026-10-02T00:00:00+05:00",
            publication_date="2026-10-02", timestamp_precision="DATE_ONLY", original_headline="LUCK expands plant",
            original_summary="", original_body="", clean_headline="LUCK expands plant", clean_summary="", clean_body="",
            analysis_text="LUCK expands plant", text_coverage="HEADLINE_ONLY", char_length=18, word_count=3,
            language="en", language_confidence=0.95, is_valid=True, syndication_cluster_id="news_cluster_000002", is_canonical_in_cluster=True,
        ),
        CleanedArticle(
            article_id="m0_id_3_unprocessed", dataset_origin="m0", source="Tribune", original_url="https://tribune.pk/3",
            canonical_url="https://tribune.pk/3", raw_published_at="2026-10-03", publication_timestamp="2026-10-03T00:00:00+05:00",
            publication_date="2026-10-03", timestamp_precision="DATE_ONLY", original_headline="HBL posts dividend",
            original_summary="", original_body="", clean_headline="HBL posts dividend", clean_summary="", clean_body="",
            analysis_text="HBL posts dividend", text_coverage="HEADLINE_ONLY", char_length=18, word_count=3,
            language="en", language_confidence=0.95, is_valid=True, syndication_cluster_id="news_cluster_000003", is_canonical_in_cluster=True,
        ),
    ]

    existing = tmp_path / "existing.jsonl"
    existing.write_text(
        "\n".join(
            [
                json.dumps({"article_id": "m0_id_1", "canonical_url": "https://dawn.com/1", "model_version": "finbert_prosusai_v1", "sentiment": "POSITIVE", "sentiment_probabilities": {"POSITIVE": 0.9, "NEGATIVE": 0.05, "NEUTRAL": 0.05}}),
                json.dumps({"article_id": "old_live_hash_2", "canonical_url": "https://profit.pk/2", "model_version": "finbert_prosusai_v1", "sentiment": "POSITIVE", "sentiment_probabilities": {"POSITIVE": 0.85, "NEGATIVE": 0.05, "NEUTRAL": 0.10}}),
                json.dumps({"article_id": "obsolete_non_m0", "canonical_url": "https://bad.pk/999", "model_version": "finbert_prosusai_v1", "sentiment": "NEUTRAL", "sentiment_probabilities": {"POSITIVE": 0.1, "NEGATIVE": 0.1, "NEUTRAL": 0.8}}),
            ]
        ) + "\n",
        encoding="utf-8",
    )

    out_p = tmp_path / "reconciled.jsonl"
    stats = reconcile_existing_predictions_to_module0(canon, existing, out_p, "finbert_prosusai_v1")
    assert stats["reused_exact_article_id"] == 1
    assert stats["reused_canonical_url_remapped"] == 1
    assert stats["existing_excluded_not_in_m0_canonical"] == 1
    assert stats["remaining_to_process"] == 1

    rows = [json.loads(l) for l in out_p.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [r["article_id"] for r in rows] == ["m0_id_1", "m0_id_2_new_hash"]


def test_blind_annotation_export_and_human_evaluation_metrics(synthetic_processed_jsonl: Path, tmp_path: Path):
    meta = export_v101_blind_evaluation_package(
        processed_jsonl_path=synthetic_processed_jsonl,
        sample_size=4,
        output_dir=tmp_path,
    )
    ann1 = pd.read_csv(meta["annotator_1_csv"])
    # Verify NO model predictions leaked into blind annotator templates!
    assert "sentiment" not in ann1.columns
    assert "sentiment_probabilities" not in ann1.columns
    assert "human_article_sentiment" in ann1.columns

    # Unfilled adjudication CSV must honestly report WAITING_FOR_HUMAN_ANNOTATIONS
    adj_blank = pd.read_csv(meta["adjudication_master_csv"])
    res_blank = evaluate_human_verified_annotations(adj_blank)
    assert res_blank["status"] == "WAITING_FOR_HUMAN_ANNOTATIONS"

    # Synthetic human-verified evaluation check (explicitly synthetic test fixture)
    adj_filled = adj_blank.copy()
    adj_filled["adjudicated_article_sentiment"] = ["POSITIVE", "NEGATIVE", "POSITIVE", "NEUTRAL"][: len(adj_filled)]
    adj_filled["is_human_verified"] = True
    pred_map = {
        r["article_id"]: r
        for r in (json.loads(l) for l in synthetic_processed_jsonl.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    res_eval = evaluate_human_verified_annotations(
        adjudicated_df=adj_filled,
        processed_predictions_by_id=pred_map,
        annotator1_labels=adj_filled["adjudicated_article_sentiment"].tolist(),
        annotator2_labels=adj_filled["adjudicated_article_sentiment"].tolist(),
        dataset_name="synthetic_unit_test_eval",
        use_live_finbert_if_missing=False,
    )
    assert res_eval["status"] == "EVALUATED_ON_HUMAN_VERIFIED_LABELS"
    assert res_eval["inter_annotator_agreement"]["fleiss_kappa"] == 1.0
    assert "finbert_prosusai_v1" in res_eval["model_comparison"]
    assert "psx_financial_lexicon_v1" in res_eval["model_comparison"]
    assert "confusion_matrix" in res_eval["model_comparison"]["finbert_prosusai_v1"]


def test_pit_company_sentiment_features_strictly_causal(synthetic_processed_jsonl: Path, tmp_path: Path):
    daily_df, latest_df, stats = build_pit_company_sentiment_features(
        processed_jsonl_path=synthetic_processed_jsonl,
        output_dir=tmp_path,
    )
    assert stats["pit_lookahead_violations"] == 0
    assert stats["distinct_psx_companies_with_sentiment"] == 1  # OGDC
    # On 2026-10-10, syn_001 (pos) is visible; syn_003 (Oct 12 neg) & syn_004 (Oct 20 pos) MUST NOT be visible!
    d10 = daily_df[daily_df["trading_date"] == "2026-10-10"].iloc[0]
    assert d10["news_volume_30d"] == 1  # syn_002_dup collapsed!
    assert d10["pos_count_30d"] == 1
    assert d10["neg_count_30d"] == 0

    # On 2026-10-12, both syn_001 & syn_003 are visible; opposing risk article ID preserved!
    d12 = daily_df[daily_df["trading_date"] == "2026-10-12"].iloc[0]
    assert d12["news_volume_30d"] == 2
    assert "syn_003_risk" in str(d12["opposing_article_ids_30d"]) or "syn_003_risk" in str(d12["supporting_article_ids_30d"])
