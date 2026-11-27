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


def parse_article_html(html: str) -> Dict[str, str]:
    """Extract title, description and body text from an article page."""
    from bs4 import BeautifulSoup

    soup = BeautifulSoup(html, "html.parser")

    def meta(*names: str) -> str:
        for n in names:
            tag = soup.find("meta", attrs={"property": n}) or soup.find("meta", attrs={"name": n})
            if tag and tag.get("content"):
                return tag["content"].strip()
        return ""

    title = meta("og:title", "twitter:title")
    if not title:
        h1 = soup.find("h1")
        title = h1.get_text(" ", strip=True) if h1 else ""
    if not title and soup.title:
        title = soup.title.get_text(" ", strip=True)
    title = _TITLE_SUFFIX_RE.sub("", title).strip()

    description = meta("og:description", "description", "twitter:description")

    body = ""
    for sel in _BODY_SELECTORS:
        node = soup.select_one(sel)
        if node:
            paras = [p.get_text(" ", strip=True) for p in node.find_all("p")]
            body = " ".join(p for p in paras if len(p) > 40)
            if len(body) > 200:
                break
    if len(body) <= 200:  # generic fallback: all long paragraphs on the page
        paras = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
        body = " ".join(p for p in paras if len(p) > 60)
    return {"title": title, "description": description, "body": body[:8000]}


def _fetch(session, url: str, retries: int = 2) -> Optional[str]:
    for attempt in range(retries + 1):
        try:
            resp = session.get(url, timeout=15)
            if resp.status_code == 200:
                return resp.text
            if resp.status_code in (403, 404, 410):
                return None  # permanent: do not retry
        except Exception:
            pass
        time.sleep(2 * (attempt + 1))  # back off before retrying
    return None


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
    else:
        out["headline_source"] = "url_slug"
    return out


def main(input_path: Path, limit: Optional[int], delay: float) -> None:
    import requests

    out_path = input_path.with_name("master_combined_raw_enriched.jsonl")
    cache_path = input_path.with_name("refetch_cache.jsonl")
    cache = _load_cache(cache_path)
    records = [json.loads(l) for l in input_path.open("r", encoding="utf-8", errors="ignore") if l.strip()]
    todo = [r for r in records if is_slug_headline(r) and r.get("url") and r["url"] not in cache]
    if limit is not None:
        todo = todo[:limit]
    print(f"{len(records):,} records | slug headlines still to fetch: {len(todo):,} | cached: {len(cache):,}")

    session = requests.Session()
    session.headers.update(HEADERS)
    with cache_path.open("a", encoding="utf-8") as cache_f:
        for i, r in enumerate(todo, 1):
            html = _fetch(session, r["url"])
            page = parse_article_html(html) if html else {"title": "", "description": "", "body": ""}
            row = {"url": r["url"], "ok": bool(html), **page}
            cache[r["url"]] = row
            cache_f.write(json.dumps(row, ensure_ascii=False) + "\n")
            cache_f.flush()  # safe to stop at any time
            if i % 50 == 0:
                print(f"  fetched {i:,}/{len(todo):,}")
            time.sleep(delay)

    fixed = 0
    with out_path.open("w", encoding="utf-8") as f:
        for r in records:
            if is_slug_headline(r):
                r = enrich_record(r, cache.get(r.get("url")))
                fixed += r["headline_source"] == "article_page"
            else:
                r = dict(r, headline_source="original")
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {out_path} | real headlines recovered: {fixed:,}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--limit", type=int, default=None, help="Fetch at most N pages this run (for a trial)")
    ap.add_argument("--delay", type=float, default=1.0, help="Seconds between requests (default 1.0)")
    a = ap.parse_args()
    main(a.input, a.limit, a.delay)
