"""Offline tests for scripts/news_pipeline/article_extraction.py.
No network: pages are inline HTML, the HTTP session is a fake."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "news_pipeline"))
from article_extraction import (  # noqa: E402
    RobustFetcher, canonical_url, deduplicate, extract_article, financial_relevance, parse_timestamp,
)

BODY = " ".join(["Lucky Cement Limited reported a net profit of Rs12.4 billion for the quarter, "
                 "up 18% year on year, on higher retail prices and lower coal costs."] * 6)
ARTICLE_HTML = f"""<html><head>
<title>Lucky Cement profit rises 18% - Business Recorder</title>
<meta property="og:title" content="Lucky Cement profit rises 18%">
<meta property="og:description" content="Earnings beat estimates on lower coal costs.">
<meta property="article:published_time" content="2025-10-21T16:45:00+05:00">
</head><body><nav>Home | Markets | Sports</nav>
<div class="story__content"><p>{BODY}</p><p>The company also announced a cash dividend of Rs15 per share for its shareholders.</p></div>
<footer>Related: cricket scores</footer></body></html>"""


def test_extract_article_gets_real_title_body_and_time():
    a = extract_article(ARTICLE_HTML, "https://www.brecorder.com/news/1/lucky")
    assert a["headline"] == "Lucky Cement profit rises 18%"          # real punctuation, no site suffix
    assert "Rs12.4 billion" in a["body"] and "cricket" not in a["body"]
    assert a["text_coverage"] == "FULL_TEXT"
    assert a["published_at_page"].startswith("2025-10-21T16:45") and a["published_at_precision"] == "DATETIME"


def test_date_only_timestamp_keeps_date_precision():
    assert parse_timestamp("2025-10-21") == {"published_at": "2025-10-21", "precision": "DATE"}
    t = parse_timestamp("2025-10-21T11:45:00Z")                       # UTC -> PKT (+5)
    assert t["published_at"].startswith("2025-10-21T16:45") and t["precision"] == "DATETIME"


def test_canonical_url_merges_spellings():
    a = canonical_url("http://www.dawn.com/news/123/title/amp?utm_source=x&fbclid=y")
    b = canonical_url("https://dawn.com/news/123/title/")
    assert a == b == "https://dawn.com/news/123/title"


def test_dedup_keeps_recurring_story_on_different_days_but_merges_copies():
    recs = [
        {"url": "https://a.com/1", "headline": "PSX closes higher", "published_at": "2025-01-02"},
        {"url": "https://a.com/2", "headline": "PSX closes higher", "published_at": "2025-01-09"},
        {"url": "http://www.a.com/1?utm_source=t", "headline": "PSX closes higher", "published_at": "2025-01-02",
         "text_coverage": "FULL_TEXT", "body": "x" * 500},                       # same URL, richer copy
        {"url": "https://b.com/9", "headline": "PSX closes higher", "published_at": "2025-01-02"},  # syndicated
    ]
    out = deduplicate(recs)
    unique = [r for r in out if not r["is_duplicate"]]
    assert len(unique) == 2                                   # two real events (2 Jan and 9 Jan)
    assert {r["published_at"] for r in unique} == {"2025-01-02", "2025-01-09"}
    jan2 = next(r for r in unique if r["published_at"] == "2025-01-02")
    assert jan2["text_coverage"] == "FULL_TEXT"               # richest copy of the URL kept
    assert sum(r["is_duplicate"] for r in out) == 1           # the syndicated copy is flagged, not lost


def test_financial_relevance():
    assert financial_relevance("SBP raises policy rate by 50bps")["is_financial"]
    assert financial_relevance("PSX loses over 550 points during intraday crash as Khan arrested")["is_financial"]
    assert not financial_relevance("Heatwave grips Karachi as rainfall expected next week")["is_financial"]
    assert not financial_relevance("Cricket: Pakistan win T20 match against England")["is_financial"]
    assert financial_relevance("Engro Polymer plant to undergo maintenance", has_company=True)["is_financial"]


class _Resp:
    def __init__(self, status, text="", headers=None):
        self.status_code, self.text, self.headers = status, text, headers or {}


class _FakeSession:
    def __init__(self, script):
        self.script, self.calls = list(script), 0

    def get(self, url, timeout=None):
        self.calls += 1
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_fetcher_retries_with_backoff_then_succeeds(tmp_path):
    sleeps = []
    sess = _FakeSession([ConnectionError("reset"), _Resp(503), _Resp(429, headers={"Retry-After": "7"}),
                         _Resp(200, "<html>ok</html>")])
    f = RobustFetcher(failure_log=tmp_path / "fail.jsonl", session=sess, sleep=sleeps.append,
                      base_delay=1.0, min_interval=0.0)
    res = f.get("https://x.com/a")
    assert res.ok and res.attempts == 4 and sess.calls == 4
    backoffs = [s for s in sleeps if s > 0]
    assert backoffs[0] >= 1.0 and backoffs[1] >= 2.0 and backoffs[2] == 7.0   # exponential, then Retry-After
    assert not (tmp_path / "fail.jsonl").exists()


def test_fetcher_does_not_retry_404_and_logs_failure(tmp_path):
    sess = _FakeSession([_Resp(404)])
    log = tmp_path / "fail.jsonl"
    res = RobustFetcher(failure_log=log, session=sess, sleep=lambda s: None, min_interval=0.0).get("https://x.com/gone")
    assert not res.ok and sess.calls == 1
    row = json.loads(log.read_text().strip())
    assert row["status"] == 404 and "permanent" in row["error"]
