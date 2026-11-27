"""Tests for point-in-time aggregation, syndication dedup, opposing evidence, and missing timestamps."""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.temporal_validation import verify_point_in_time_integrity
from sentiment.aggregation import SentimentAggregator


def test_aggregation_respects_as_of_dedup_and_preserves_opposing_evidence(synthetic_processed_jsonl: Path):
    records = [json.loads(line) for line in synthetic_processed_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    agg_engine = SentimentAggregator(windows_days=(1, 7, 30))

    # Query as_of 2026-10-15 -> MUST exclude syn_004_future (Oct 20) AND syn_005_missing_ts (None)
    # AND MUST collapse syn_001 + syn_002_dup into 1 unique cluster!
    res = agg_engine.aggregate_for_ticker(records=records, ticker="OGDC", as_of="2026-10-15T18:00:00+05:00")

    assert res.total_eligible_articles == 3   # syn_001, syn_002_dup, syn_003_risk
    assert res.total_unique_clusters == 2     # syn_001/002 collapsed + syn_003_risk
    assert res.windows["30d"].unique_cluster_count == 2
    assert res.windows["30d"].positive_count == 1
    assert res.windows["30d"].negative_count == 1
    # Future Oct 20 article must NOT be latest
    assert res.latest_article["article_id"] == "syn_003_risk"
    # Opposing / negative risk evidence must be preserved
    assert any(ev["article_id"] == "syn_003_risk" for ev in res.opposing_evidence)

    # Now advance as_of to 2026-10-21 -> syn_004_future becomes visible, still excluding missing timestamp
    res_later = agg_engine.aggregate_for_ticker(records=records, ticker="OGDC", as_of="2026-10-21T00:00:00+05:00")
    assert res_later.total_unique_clusters == 3
    assert res_later.latest_article["article_id"] == "syn_004_future"
    # Even though overall sentiment is now POSITIVE (2 pos vs 1 neg), negative risk article MUST remain preserved
    assert any(ev["article_id"] == "syn_003_risk" for ev in res_later.opposing_evidence)


def test_point_in_time_integrity_validator_catches_leakage(synthetic_processed_jsonl: Path):
    records = [json.loads(line) for line in synthetic_processed_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    bad_check = verify_point_in_time_integrity(records, "2026-10-15T00:00:00+05:00")
    assert bad_check["passed"] is False
    assert bad_check["future_leakage_violations"] == 1
    assert bad_check["missing_timestamp_count"] == 1
