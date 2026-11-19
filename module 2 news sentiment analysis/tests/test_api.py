"""Tests for standalone Module 2 FastAPI endpoints, schemas, unknown tickers, and as_of filtering."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from api.app import create_app
from api.router import Module2ServiceContainer, set_service


def test_standalone_api_endpoints_and_validation(synthetic_processed_jsonl: Path):
    svc = Module2ServiceContainer(processed_jsonl_path=synthetic_processed_jsonl, default_backend="lexicon")
    set_service(svc)
    client = TestClient(create_app())

    # 1. Health endpoint
    r_health = client.get("/api/module2/health")
    assert r_health.status_code == 200
    body_h = r_health.json()
    assert body_h["status"] == "ok"
    assert body_h["processed_articles_count"] == 5

    # 2. Live article analysis (POST /api/module2/sentiment/analyze)
    r_analyze = client.post(
        "/api/module2/sentiment/analyze",
        json={
            "headline": "OGDC net profit surges 25% and board declares interim cash dividend",
            "body": "Oil and Gas Development Company posted record earnings in Q1 FY26.",
            "source": "Synthetic Test",
            "published_at": "2026-10-14T10:00:00+05:00",
            "use_model": "lexicon",
        },
    )
    assert r_analyze.status_code == 200
    a_data = r_analyze.json()
    assert a_data["sentiment"] == "POSITIVE"
    assert abs(sum(a_data["sentiment_probabilities"].values()) - 1.0) < 1e-4
    assert any(c["ticker"] == "OGDC" for c in a_data["companies"])
    assert "DIVIDEND_ANNOUNCEMENT" in a_data["event_types"]

    # 3. GET /news/{ticker} with point-in-time as_of filtering
    r_news = client.get("/api/module2/news/OGDC", params={"as_of": "2026-10-15T18:00:00+05:00"})
    assert r_news.status_code == 200
    n_data = r_news.json()
    assert n_data["ticker"] == "OGDC"
    assert n_data["total_matching_articles"] == 2  # canonical only, excludes future Oct 20 & missing ts

    # 4. GET /sentiment/{ticker}
    r_sent = client.get("/api/module2/sentiment/OGDC", params={"as_of": "2026-10-15T18:00:00+05:00"})
    assert r_sent.status_code == 200
    s_data = r_sent.json()
    assert s_data["aggregation"]["total_unique_clusters"] == 2

    # 5. GET /events/{ticker}
    r_ev = client.get("/api/module2/events/OGDC", params={"as_of": "2026-10-21T00:00:00+05:00"})
    assert r_ev.status_code == 200
    assert r_ev.json()["total_event_articles"] == 3

    # 6. Unknown ticker returns clean 404
    r_404 = client.get("/api/module2/sentiment/NOTAREALTICKER999")
    assert r_404.status_code == 404

    # 7. Invalid as_of returns clean 400
    r_400 = client.get("/api/module2/news/OGDC", params={"as_of": "invalid-timestamp"})
    assert r_400.status_code == 400
