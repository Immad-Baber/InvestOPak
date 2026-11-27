"""Live RSS ingestion: parsing, de-duplication, future-date guard, feed-outage tolerance, idempotence.

Uses an in-memory fake feed and the lexicon engine, so no network and no FinBERT download are needed.
The FinBERT path is the same code with a different engine object.
"""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timedelta, timezone

import data_sources  # noqa: F401  (import order: avoids the pre-existing preprocessing<->data_sources cycle)
from config.settings import get_settings
from ingestion.fetch_daily_news import live_article_id, parse_feed, run_ingestion
from sentiment.inference import SentimentInferenceEngine

PKT = timezone(timedelta(hours=5))


def _rss(now):
    fmt = "%a, %d %b %Y %H:%M:%S +0500"
    return f"""<?xml version="1.0"?><rss><channel>
    <item><title>OGDCL announces new gas discovery in Sindh</title><link>https://www.brecorder.com/news/1/ogdcl</link>
      <description>&lt;p&gt;Oil and Gas Development Company Limited discovered gas.&lt;/p&gt;</description>
      <pubDate>{(now - timedelta(hours=3)).strftime(fmt)}</pubDate></item>
    <item><title>Item dated in the future must be dropped</title><link>https://www.brecorder.com/news/2/future</link>
      <description>x</description><pubDate>{(now + timedelta(days=2)).strftime(fmt)}</pubDate></item>
    </channel></rss>""".encode()


def _atom(now):
    return f"""<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">
    <entry><title>OGDCL announces new gas discovery in Sindh</title>
      <link href="https://www.brecorder.com/news/1/ogdcl?utm_source=twitter"/><published>{now.isoformat()}</published></entry>
    <entry><title>Lucky Cement posts record profit, announces dividend</title>
      <link href="https://tribune.com.pk/story/9/lucky"/><summary>Record profit.</summary>
      <updated>{(now - timedelta(minutes=30)).isoformat()}</updated></entry></feed>""".encode()


def test_parse_feed_rss_and_atom_with_html_unescaped():
    now = datetime.now(PKT)
    rss = parse_feed(_rss(now), "Business Recorder")
    assert rss[0]["summary"] == "Oil and Gas Development Company Limited discovered gas."
    assert rss[0]["published_at"].endswith("+05:00")
    assert [e["headline"] for e in parse_feed(_atom(now), "Tribune")][1].startswith("Lucky Cement")


def test_same_story_with_tracking_parameter_gets_same_id():
    assert live_article_id("https://www.brecorder.com/news/1/ogdcl") == \
        live_article_id("https://www.brecorder.com/news/1/ogdcl?utm_source=twitter")


def test_ingestion_end_to_end(tmp_path):
    base = get_settings()
    settings = dataclasses.replace(
        base, artifacts_dir=tmp_path, processed_data_dir=tmp_path / "processed",
        metrics_dir=tmp_path / "metrics", models_dir=tmp_path / "models")
    now = datetime.now(PKT)
    feeds = [{"source": "Business Recorder", "url": "rss"}, {"source": "Tribune", "url": "atom"},
             {"source": "Dawn", "url": "down"}]

    def getter(url):
        if url == "down":
            raise TimeoutError("simulated outage")
        return _rss(now) if url == "rss" else _atom(now)

    engine = SentimentInferenceEngine(backend="lexicon", settings=settings)
    r1 = run_ingestion(feeds=feeds, settings=settings, getter=getter, sentiment_engine=engine)
    assert r1.entries_fetched == 4
    assert r1.already_in_corpus == 1            # the utm-tagged duplicate
    assert r1.future_timestamp_dropped == 1
    assert r1.new_articles_scored == 2
    assert "down" in r1.feeds_failed            # one dead feed does not stop the others
    assert r1.pit_lookahead_violations == 0
    recs = [json.loads(l) for l in (settings.processed_data_dir / "processed_articles.jsonl").open()]
    assert {t for r in recs for t in r["tickers"]} >= {"OGDC", "LUCK"}

    r2 = run_ingestion(feeds=feeds, settings=settings, getter=getter, sentiment_engine=engine)
    assert r2.new_articles_scored == 0          # re-running adds nothing


def test_refuses_real_run_when_jsonl_missing_but_parquet_exists(tmp_path):
    import pandas as pd
    import pytest

    base = get_settings()
    settings = dataclasses.replace(base, artifacts_dir=tmp_path, processed_data_dir=tmp_path / "processed",
                                   metrics_dir=tmp_path / "metrics", models_dir=tmp_path / "models")
    settings.processed_data_dir.mkdir(parents=True)
    pd.DataFrame({"article_id": ["old1"]}).to_parquet(settings.processed_data_dir / "processed_articles.parquet")
    getter = lambda url: _rss(datetime.now(PKT))  # noqa: E731
    feeds = [{"source": "Business Recorder", "url": "rss"}]
    assert run_ingestion(feeds=feeds, settings=settings, getter=getter, dry_run=True).entries_fetched == 2
    with pytest.raises(RuntimeError, match="refusing to overwrite"):
        run_ingestion(feeds=feeds, settings=settings, getter=getter,
                      sentiment_engine=SentimentInferenceEngine(backend="lexicon", settings=settings))
    assert len(pd.read_parquet(settings.processed_data_dir / "processed_articles.parquet")) == 1  # untouched
