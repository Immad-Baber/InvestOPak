r"""Post-processing orchestrator for Module 2 after full-corpus FinBERT completion.

Executes:
1. Generates Point-in-Time Company Sentiment Feature tables (`company_sentiment_daily_pit` & `company_sentiment_latest_v101`).
2. Exports the Module 0 v1.0.1 blind two-annotator 250-article evaluation package (`eval_v101_annotator_1.csv`, `eval_v101_annotator_2.csv`, `eval_v101_adjudication_master.csv`, `ANNOTATION_INSTRUCTIONS_TWO_ANNOTATORS.md`).
3. Runs `evaluate_human_verified_annotations` (reports honest `WAITING_FOR_HUMAN_ANNOTATIONS` until human labels are supplied).
4. Smoke-tests all 5 standalone FastAPI endpoints live against the full 40,496-article processed corpus, including historical `as_of` point-in-time filtering verification.

Usage:
    python "PSX-prototype-\module 2 news sentiment analysis\run_v101_postprocess.py"
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pandas as pd
from fastapi.testclient import TestClient

MODULE_ROOT = Path(__file__).resolve().parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

from api.app import create_app
from api.router import Module2ServiceContainer, set_service
from config.settings import get_settings
from evaluation.run_human_evaluation import (
    evaluate_human_verified_annotations,
    export_v101_blind_evaluation_package,
)
from sentiment.pit_features import build_pit_company_sentiment_features


def main() -> Dict[str, Any]:
    settings = get_settings()
    settings.ensure_artifact_dirs()

    print("=== [1] Generating Point-in-Time Company Sentiment Feature Tables ===")
    daily_df, latest_df, pit_stats = build_pit_company_sentiment_features(settings=settings)
    print(
        f"  Companies with PIT sentiment: {pit_stats['distinct_psx_companies_with_sentiment']} | "
        f"Daily PIT rows: {pit_stats['daily_pit_company_rows']:,} | "
        f"Lookahead violations: {pit_stats['pit_lookahead_violations']}"
    )

    print("\n=== [2] Exporting Module 0 v1.0.1 Blind Two-Annotator Evaluation Package (250 articles) ===")
    eval_pkg = export_v101_blind_evaluation_package(sample_size=250, seed=2026, settings=settings)
    print(
        f"  Exported {eval_pkg['sample_size']} blind items | coverage={eval_pkg['text_coverage_mix']} | "
        f"company_linked={eval_pkg['company_linked_count']} | predictions_hidden={eval_pkg['predictions_hidden_from_annotators']}"
    )

    print("\n=== [3] Checking Human-Verified Evaluation Status ===")
    adj_df = pd.read_csv(eval_pkg["adjudication_master_csv"])
    eval_status = evaluate_human_verified_annotations(adj_df)
    (settings.metrics_dir / "human_evaluation_results.json").write_text(json.dumps(eval_status, indent=2), encoding="utf-8")
    print(f"  Evaluation status: {eval_status['status']} (verified_count={eval_status.get('verified_count', 0)})")

    print("\n=== [4] Verifying All 5 Standalone FastAPI Endpoints Against Full 40,496-Article Corpus ===")
    svc = Module2ServiceContainer(settings=settings)
    set_service(svc)
    client = TestClient(create_app())

    r_health = client.get("/api/module2/health")
    h_json = r_health.json()

    # Historical as_of check: OGDC as of 2025-12-31 vs 2026-11-17 (must strictly exclude 2026 articles in 2025 query!)
    r_ogdc_2025 = client.get("/api/module2/sentiment/OGDC", params={"as_of": "2025-12-31T23:59:59+05:00"})
    r_ogdc_2026 = client.get("/api/module2/sentiment/OGDC", params={"as_of": "2026-11-17T23:59:59+05:00"})
    o25 = r_ogdc_2025.json()["aggregation"]
    o26 = r_ogdc_2026.json()["aggregation"]
    as_of_strictly_filtered = (
        o25["total_unique_clusters"] < o26["total_unique_clusters"]
        and (o25["latest_article"]["publication_timestamp"] <= "2025-12-31T23:59:59+05:00" if o25["latest_article"] else True)
    )

    r_news = client.get("/api/module2/news/OGDC", params={"as_of": "2026-11-17T23:59:59+05:00", "limit": 5})
    r_events = client.get("/api/module2/events/MARI", params={"as_of": "2026-11-17T23:59:59+05:00", "limit": 5})
    r_analyze = client.post(
        "/api/module2/sentiment/analyze",
        json={
            "headline": "OGDC net profit surges 24% YoY, declares Rs 3.50 interim cash dividend",
            "source": "api_live_verification",
            "published_at": "2026-11-17T11:00:00+05:00",
            "use_model": "finbert",
        },
    )
    r_404 = client.get("/api/module2/sentiment/NOTAREALTICKER999")
    r_400 = client.get("/api/module2/news/OGDC", params={"as_of": "bad-date"})

    api_verification = {
        "health_status_code": r_health.status_code,
        "health_processed_articles_count": h_json["processed_articles_count"],
        "health_data_freshness": h_json["data_freshness_latest_timestamp"],
        "ogdc_sentiment_as_of_2025_clusters": o25["total_unique_clusters"],
        "ogdc_sentiment_as_of_2025_latest_ts": o25["latest_article"]["publication_timestamp"] if o25["latest_article"] else None,
        "ogdc_sentiment_as_of_2026_clusters": o26["total_unique_clusters"],
        "ogdc_sentiment_as_of_2026_latest_ts": o26["latest_article"]["publication_timestamp"] if o26["latest_article"] else None,
        "historical_as_of_filtering_verified": as_of_strictly_filtered,
        "news_ogdc_status_code": r_news.status_code,
        "news_ogdc_total_matching": r_news.json()["total_matching_articles"],
        "events_mari_status_code": r_events.status_code,
        "events_mari_total": r_events.json()["total_event_articles"],
        "analyze_live_finbert_status_code": r_analyze.status_code,
        "analyze_live_finbert_sentiment": r_analyze.json()["sentiment"],
        "analyze_live_finbert_tickers": [c["ticker"] for c in r_analyze.json()["companies"]],
        "analyze_live_finbert_events": r_analyze.json()["event_types"],
        "unknown_ticker_status_code": r_404.status_code,
        "invalid_as_of_status_code": r_400.status_code,
    }
    print("  API Verification:", json.dumps(api_verification, indent=2))

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "pit_company_sentiment_features": pit_stats,
        "blind_evaluation_package": eval_pkg,
        "human_evaluation_status": eval_status,
        "api_verification": api_verification,
    }
    out_p = settings.metrics_dir / "module2_v101_postprocess_summary.json"
    out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved post-processing summary to {out_p}")
    return summary


if __name__ == "__main__":
    main()
