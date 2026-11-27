"""Daily live PSX news ingestion for Module 2.

Fetches today's headlines from PSX financial RSS feeds, then reuses Module 2's existing
pipeline end to end:

    RSS feeds -> raw archive -> SchemaMapper -> ArticleCleaner -> de-duplication against the
    corpus -> NewsBatchProcessor (ticker linking, events, FinBERT + stacked calibrator)
    -> processed_articles.jsonl/.parquet -> point-in-time company features

Run from inside the Module 2 folder:

    python -m ingestion.fetch_daily_news              # fetch + score + refresh features
    python -m ingestion.fetch_daily_news --dry-run    # fetch and report only, write nothing
    python -m ingestion.fetch_daily_news --every-minutes 60   # keep running (demo / server)

or call POST /api/module2/sentiment/refresh while the Module 2 API is running.

DESIGN DECISIONS (for the viva)
-------------------------------
* No API is used for sentiment: FinBERT and the calibrator run locally. RSS fetching is
  data collection, which the FYP rules allow.
* Only the Python standard library is used to fetch and parse feeds (urllib + ElementTree),
  so the ingestion adds no new dependency that could break on the demo machine.
* Every fetched entry is archived unchanged in artifacts/live_raw/YYYY-MM-DD.jsonl before any
  processing. These are REAL headlines with real timestamps, so the archive also grows a
  correct dataset over time (unlike the URL-slug headlines in the historical batch).
* Article IDs are derived from the canonical URL only, so the same story fetched twice (even
  if the site edits the headline) is processed once.
* Point-in-time safety is unchanged: features for day D are still stamped as available at
  23:59 PKT on day D by sentiment/pit_features.py, and only articles whose publication time
  is <= that stamp are counted. Articles with a publication time in the future are dropped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import threading
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from html import unescape
from pathlib import Path
from typing import Callable, Dict, List, Optional
from urllib.request import Request, urlopen

MODULE_ROOT = Path(__file__).resolve().parents[1]
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))

import data_sources  # noqa: E402,F401  (import first: avoids the preprocessing<->data_sources cycle)
from config.settings import Module2Settings, get_settings  # noqa: E402
from data_sources.schema_mapper import SchemaMapper  # noqa: E402
from preprocessing.cleaning import ArticleCleaner, CleanedArticle, normalize_url  # noqa: E402

PKT = timezone(timedelta(hours=5))

# Same desks as InvestOPak/backend/news.py, plus Profit's WordPress feed.
# A feed that fails (moved, blocked, offline) is reported and skipped; the others still run.
DEFAULT_FEEDS: List[Dict[str, str]] = [
    {"source": "Business Recorder", "url": "https://www.brecorder.com/feeds/markets"},
    {"source": "Business Recorder", "url": "https://www.brecorder.com/feeds/business-finance"},
    {"source": "The Express Tribune", "url": "https://tribune.com.pk/feed/business"},
    {"source": "Dawn", "url": "https://www.dawn.com/feed/business"},
    # Profit by Pakistan Today: https://profit.pakistantoday.com.pk/feed/ returned HTTP 404 (Nov 2026).
    # Add it back here if Profit publishes a working RSS address.
]
USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
_TAG_RE = re.compile(r"<[^>]+>")
_LOCK = threading.Lock()  # the CLI loop and the API endpoint must never write the JSONL at the same time


@dataclass
class IngestionReport:
    started_at_pkt: str
    feeds_ok: List[str] = field(default_factory=list)
    feeds_failed: Dict[str, str] = field(default_factory=dict)
    entries_fetched: int = 0
    already_in_corpus: int = 0
    invalid_after_cleaning: int = 0
    future_timestamp_dropped: int = 0
    new_articles_scored: int = 0
    new_company_linked: int = 0
    pit_rows_refreshed: Optional[int] = None
    pit_lookahead_violations: Optional[int] = None
    dry_run: bool = False
    elapsed_seconds: float = 0.0


# --------------------------------------------------------------------------- fetching
def _text(el: Optional[ET.Element]) -> str:
    if el is None:
        return ""
    raw = el.text or "".join(el.itertext())
    return re.sub(r"\s+", " ", _TAG_RE.sub(" ", unescape(raw or ""))).strip()


def parse_feed(xml_bytes: bytes, source: str) -> List[Dict[str, str]]:
    """Parse RSS 2.0 or Atom into flat dicts {source, headline, summary, url, published_at}."""
    root = ET.fromstring(xml_bytes)
    atom = "{http://www.w3.org/2005/Atom}"
    items = root.findall(".//item") or root.findall(f".//{atom}entry")
    out = []
    for it in items:
        if it.tag.startswith(atom):
            link_el = it.find(f"{atom}link")
            url = (link_el.get("href") if link_el is not None else "") or ""
            title, summary = _text(it.find(f"{atom}title")), _text(it.find(f"{atom}summary"))
            pub = _text(it.find(f"{atom}published")) or _text(it.find(f"{atom}updated"))
        else:
            url = _text(it.find("link"))
            title, summary = _text(it.find("title")), _text(it.find("description"))
            pub = _text(it.find("pubDate"))
        if title and url:
            out.append({"source": source, "headline": title, "summary": summary, "url": url.strip(),
                        "published_at": _to_pkt_iso(pub)})
    return out


def _to_pkt_iso(raw: str) -> str:
    """RFC-822 (RSS) or ISO-8601 (Atom) -> ISO string in PKT; '' if unparseable."""
    if not raw:
        return ""
    try:
        dt = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        try:
            dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return ""
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=PKT)  # Pakistani feeds without an offset publish in local time
    return dt.astimezone(PKT).isoformat()


def http_get(url: str, timeout: int = 20) -> bytes:
    with urlopen(Request(url, headers={"User-Agent": USER_AGENT}), timeout=timeout) as resp:
        return resp.read()


def fetch_all(feeds: List[Dict[str, str]], report: IngestionReport,
              getter: Callable[[str], bytes] = http_get) -> List[Dict[str, str]]:
    entries: List[Dict[str, str]] = []
    for feed in feeds:
        try:
            got = parse_feed(getter(feed["url"]), feed["source"])
            entries.extend(got)
            report.feeds_ok.append(f'{feed["source"]} ({len(got)})')
        except Exception as exc:  # one broken feed must not stop the others
            report.feeds_failed[feed["url"]] = f"{type(exc).__name__}: {exc}"[:200]
    report.entries_fetched = len(entries)
    return entries


# --------------------------------------------------------------------------- corpus helpers
def live_article_id(url: str) -> str:
    """Stable ID from the canonical URL, so re-fetching the same story never duplicates it."""
    return "live_" + hashlib.sha256(normalize_url(url).encode("utf-8")).hexdigest()[:16]


def _headline_key(headline: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (headline or "").lower())


def existing_keys(jsonl: Path) -> tuple:
    """IDs, canonical URLs and normalised headlines already in the processed corpus."""
    ids, urls, heads = set(), set(), set()
    if jsonl.exists():
        for line in jsonl.open("r", encoding="utf-8", errors="ignore"):
            if line.strip():
                r = json.loads(line)
                ids.add(r.get("article_id"))
                urls.add(r.get("canonical_url") or normalize_url(r.get("original_url") or ""))
                heads.add(_headline_key(r.get("clean_headline")))
    return ids, urls, heads


def to_cleaned(entries: List[Dict[str, str]], jsonl: Path, report: IngestionReport,
               now: Optional[datetime] = None) -> List[CleanedArticle]:
    """Map, clean and de-duplicate fetched entries against the corpus and each other."""
    now = now or datetime.now(PKT)
    ids, urls, heads = existing_keys(jsonl)
    cleaner, out = ArticleCleaner(), []
    for e in entries:
        art = cleaner.clean(SchemaMapper.map_record(dict(e, article_id=live_article_id(e["url"])), "live_rss"))
        if art.article_id in ids or art.canonical_url in urls or _headline_key(art.clean_headline) in heads:
            report.already_in_corpus += 1
            continue
        if not art.is_valid:
            report.invalid_after_cleaning += 1
            continue
        if art.publication_timestamp and datetime.fromisoformat(art.publication_timestamp) > now + timedelta(minutes=5):
            report.future_timestamp_dropped += 1  # a future timestamp would break point-in-time rules
            continue
        if not art.publication_timestamp:
            # No date in the feed: we only know it existed when we fetched it, so use fetch time.
            art.publication_timestamp = now.isoformat()
            art.publication_date = now.date().isoformat()
            art.timestamp_precision = "FETCH_TIME"
        art.syndication_cluster_id = f"cluster_{art.article_id}"
        art.is_canonical_in_cluster = True
        ids.add(art.article_id); urls.add(art.canonical_url); heads.add(_headline_key(art.clean_headline))
        out.append(art)
    return out


def archive_raw(entries: List[Dict[str, str]], settings: Module2Settings) -> Path:
    raw_dir = settings.artifacts_dir / "live_raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"{datetime.now(PKT).date().isoformat()}.jsonl"
    fetched_at = datetime.now(PKT).isoformat()
    with path.open("a", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(dict(e, fetched_at=fetched_at), ensure_ascii=False) + "\n")
    return path


# --------------------------------------------------------------------------- main entry point
def run_ingestion(feeds: Optional[List[Dict[str, str]]] = None, dry_run: bool = False,
                  settings: Optional[Module2Settings] = None,
                  getter: Callable[[str], bytes] = http_get,
                  sentiment_engine=None, refresh_pit: bool = True) -> IngestionReport:
    """Fetch -> score -> append -> refresh PIT features. Safe to call repeatedly."""
    t0 = time.time()
    settings = settings or get_settings()
    report = IngestionReport(started_at_pkt=datetime.now(PKT).isoformat(), dry_run=dry_run)
    with _LOCK:
        entries = fetch_all(feeds or DEFAULT_FEEDS, report, getter)
        jsonl = settings.processed_data_dir / "processed_articles.jsonl"
        parquet = settings.processed_data_dir / "processed_articles.parquet"
        if not dry_run and not jsonl.exists() and parquet.exists():
            # The batch processor rebuilds the parquet from the JSONL. Without the full JSONL, a real
            # run would REPLACE the whole historical parquet with only today's articles.
            raise RuntimeError(
                "processed_articles.jsonl is missing but processed_articles.parquet exists. "
                "Rebuild the JSONL first (python run_pipeline.py --all-finbert); refusing to overwrite the corpus.")
        new_articles = to_cleaned(entries, jsonl, report)
        if dry_run or not entries:
            report.elapsed_seconds = round(time.time() - t0, 2)
            return report
        archive_raw(entries, settings)

        if new_articles:
            from batch.processor import NewsBatchProcessor
            from sentiment.inference import SentimentInferenceEngine

            engine = sentiment_engine or SentimentInferenceEngine(backend="finbert", settings=settings)
            batch = NewsBatchProcessor(sentiment_engine=engine, settings=settings).process_articles(
                articles=new_articles, chunk_size=64, batch_size=16, export_parquet=True)
            report.new_articles_scored = batch.newly_processed
            linked_ids = {a.article_id for a in new_articles}
            for line in jsonl.open("r", encoding="utf-8", errors="ignore"):
                if line.strip():
                    r = json.loads(line)
                    if r.get("article_id") in linked_ids and r.get("tickers"):
                        report.new_company_linked += 1

        if refresh_pit and report.new_articles_scored:
            from sentiment.pit_features import build_pit_company_sentiment_features

            daily_df, _latest, stats = build_pit_company_sentiment_features(settings=settings)
            report.pit_rows_refreshed = int(len(daily_df))
            report.pit_lookahead_violations = int(stats.get("pit_lookahead_violations", 0))

    report.elapsed_seconds = round(time.time() - t0, 2)
    log = settings.metrics_dir / "live_ingestion_log.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(report)) + "\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Fetch today's PSX news and update Module 2 sentiment")
    ap.add_argument("--dry-run", action="store_true", help="Fetch and report only; write nothing")
    ap.add_argument("--every-minutes", type=float, default=None, help="Repeat forever with this interval")
    args = ap.parse_args()
    while True:
        rep = run_ingestion(dry_run=args.dry_run)
        print(json.dumps(asdict(rep), indent=2))
        if not args.every_minutes:
            break
        time.sleep(args.every_minutes * 60)


if __name__ == "__main__":
    main()
