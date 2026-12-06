"""Re-fetch real headlines (and article text) for news records whose headline was rebuilt from the URL.

WHY
---
The historical batch (`historical_batch_*.jsonl`, merged into `master_combined_raw.jsonl`) stores
headlines rebuilt from the URL slug, e.g.
    URL slug : saudi-investor-renews-bid-to-acquire-8451percent-stake-in-samba-bank
    stored   : "Saudi investor renews bid to acquire 8451percent stake in samba bank"
    real     : "Saudi investor renews bid to acquire 84.51% stake in Samba Bank"
Decimals, % signs, apostrophes and capitalisation are lost, long titles are cut short, and there is
no article body, so 99.4% of Module 2's corpus is HEADLINE_ONLY. This is the main data problem
limiting sentiment accuracy.

This script visits each article page once and reads the real title, description and body text.
It is data COLLECTION (fetching the dataset), not a model API, so it does not count toward the
15% API limit.

USAGE (from the InvestOPak folder)
-----
    python -m scripts.news_pipeline.refetch_real_headlines --limit 50          # quick trial
    python -m scripts.news_pipeline.refetch_real_headlines                     # everything (hours)

Then copy `master_combined_raw_enriched.jsonl` next to `master_combined_raw.jsonl` in
`psx all data/7_news_and_sentiment/`. Module 2's settings.py picks the enriched file automatically.

SAFETY
------
* The input file is never modified.
* Every fetched page is cached in `refetch_cache.jsonl`; re-running skips cached URLs (resumable).
* 1 request per second by default (be polite; sites may block aggressive scraping).
* If a page cannot be fetched, the original record is kept unchanged and marked `url_slug`.
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, Optional
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = REPO_ROOT / "news data" / "raw" / "master_combined_raw.jsonl"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

# Site name suffixes that appear in <title> tags, e.g. "... - The Express Tribune".
_TITLE_SUFFIX_RE = re.compile(
    r"\s*[\|\-–—]\s*(the express tribune|express tribune|profit by pakistan today|pakistan today|"
    r"dawn|business recorder|brecorder|mettis global)\s*$",
    re.IGNORECASE,
)
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
# CSS selectors for the main article text on each site, tried in order; generic <p> fallback last.
_BODY_SELECTORS = [
    "div.story-text", "span.story-text",          # Express Tribune
    "div.td-post-content", "div.entry-content",   # Profit by Pakistan Today (WordPress)
    "div.story__content",                         # Dawn
    "div.story", "article",                       # Business Recorder / generic
]


def _words(text: str) -> list:
    return [w for w in _NON_ALNUM.split((text or "").lower()) if w]


def is_slug_headline(record: Dict) -> bool:
    """True when the stored headline is just the URL slug turned into words."""
    path = urlparse(record.get("url") or "").path.rstrip("/")
    slug = path.rsplit("/", 1)[-1] if path else ""
    headline = record.get("headline") or ""
    # A real headline keeps capitals and punctuation ("Rs3 per litre, keeps diesel"); a rebuilt
    # one is sentence-case with none. Some sites use the full title as slug, so word equality
    # alone would wrongly flag real headlines.
    if headline[1:] != headline[1:].lower() or re.search(r"[,%.'’:$?!()&]", headline):
        return False
    hw, sw = _words(headline), _words(slug)
    if not hw or not sw:
        return False
    # Equal word sequence, or the headline is a truncated prefix of the slug.
    return hw == sw or (len(hw) >= 4 and sw[: len(hw)] == hw)


def parse_article_html(html: str, url: str = "") -> Dict[str, str]:
    """Extract title, description, body and publication time (Trafilatura + publisher fallback).

    Kept for backward compatibility; the real work is in article_extraction.extract_article."""
    from article_extraction import extract_article
    page = extract_article(html, url)
    return {"title": page["headline"], "description": page["description"], "body": page["body"],
            "text_coverage": page["text_coverage"], "extraction_method": page["extraction_method"],
            "published_at_page": page["published_at_page"],
            "published_at_precision": page["published_at_precision"],
            "published_at_source": page["published_at_source"]}


def _load_cache(path: Path) -> Dict[str, Dict]:
    cache: Dict[str, Dict] = {}
    if path.exists():
        for line in path.open("r", encoding="utf-8", errors="ignore"):
            if line.strip():
                row = json.loads(line)
                cache[row["url"]] = row
    return cache


def enrich_record(record: Dict, page: Optional[Dict]) -> Dict:
    """Return a copy of the record with real text if the page gave a usable title."""
    out = dict(record)
    out["original_slug_headline"] = record.get("headline", "")
    title = (page or {}).get("title", "")
    # Accept the page title only if it plausibly is the same story (shares words with the slug).
    if title and len(set(_words(title)) & set(_words(record.get("headline")))) >= 2:
        out["headline"] = title
        out["summary"] = page.get("description") or record.get("summary", "")
        out["content"] = page.get("body") or record.get("content", "")
        out["headline_source"] = "article_page"
        out["text_coverage"] = page.get("text_coverage", "")
        out["extraction_method"] = page.get("extraction_method", "")
        # Publication time from the page is kept NEXT TO the listing date, never over it,
        # so we can audit disagreements. ingested_at is when WE fetched it (not publication).
        out["published_at_listing"] = record.get("published_at", "")
        if page.get("published_at_page"):
            out["published_at"] = page["published_at_page"]
            out["published_at_precision"] = page.get("published_at_precision", "")
            out["published_at_source"] = page.get("published_at_source", "")
        out["ingested_at"] = page.get("fetched_at", "")
    else:
        out["headline_source"] = "url_slug"
    return out


def main(input_path: Path, limit: Optional[int], delay: float) -> None:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from article_extraction import RobustFetcher, canonical_url

    out_path = input_path.with_name("master_combined_raw_enriched.jsonl")
    cache_path = input_path.with_name("refetch_cache.jsonl")
    failure_log = input_path.with_name("refetch_failures.jsonl")
    cache = _load_cache(cache_path)
    records = [json.loads(l) for l in input_path.open("r", encoding="utf-8", errors="ignore") if l.strip()]
    # Fetch every record that lacks real text, not only slug headlines: 99.7% have no body.
    todo = [r for r in records if r.get("url") and r["url"] not in cache
            and (is_slug_headline(r) or len((r.get("content") or "")) < 400)]
    if limit is not None:
        todo = todo[:limit]
    print(f"{len(records):,} records | still to fetch: {len(todo):,} | cached: {len(cache):,} | "
          f"failures logged to {failure_log.name}")

    fetcher = RobustFetcher(failure_log=failure_log, min_interval=delay)
    with cache_path.open("a", encoding="utf-8") as cache_f:
        for i, r in enumerate(todo, 1):
            res = fetcher.get(r["url"])
            page = parse_article_html(res.html, r["url"]) if res.ok else {"title": "", "description": "", "body": ""}
            row = {"url": r["url"], "canonical_url": canonical_url(r["url"]), "ok": res.ok,
                   "status": res.status, "attempts": res.attempts, "fetched_at": res.fetched_at, **page}
            cache[r["url"]] = row
            cache_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            cache_f.flush()  # safe to stop at any time; re-running resumes
            if i % 50 == 0:
                ok = sum(1 for x in todo[:i] if cache.get(x["url"], {}).get("ok"))
                print(f"  fetched {i:,}/{len(todo):,} | ok {ok:,}")

    fixed = full = 0
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            page = cache.get(r.get("url"))
            if page and page.get("ok"):
                r = enrich_record(r, page)
                fixed += r["headline_source"] == "article_page"
                full += r.get("text_coverage") == "FULL_TEXT"
            else:
                r = dict(r, headline_source="url_slug" if is_slug_headline(r) else "original")
            r["canonical_url"] = canonical_url(r.get("url", ""))
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {out_path} | real headlines: {fixed:,} | full article text: {full:,} | "
          f"see {failure_log.name} for pages that failed after retries")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--limit", type=int, default=None, help="Fetch at most N pages this run (for a trial)")
    ap.add_argument("--delay", type=float, default=1.0, help="Minimum seconds between requests to one site (default 1.0)")
    a = ap.parse_args()
    main(a.input, a.limit, a.delay)
