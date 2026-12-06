"""Robust article fetching, extraction, timestamps, relevance and de-duplication for the news pipeline.

Fixes the data-quality findings in the review (items 1-8):

  1. Real headline / description / body instead of URL slugs  -> extract_article()
  3. Full body text with Trafilatura, publisher selectors as fallback
  2. Financial-relevance filter BEFORE sentiment               -> financial_relevance()
  5. Publication time and ingestion time kept separately       -> extract_published_at(), ingested_at
  6. De-duplication by canonical URL + text similarity + date  -> canonical_url(), deduplicate()
     (headline-only de-dup wrongly removed recurring stories like "PSX closes higher")
  8. Retries, exponential backoff, Retry-After, failure log    -> RobustFetcher

Everything here is pure Python and testable offline with saved HTML.
"""
from __future__ import annotations

import json
import random
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Dict, Iterable, List, Optional
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

PKT = timezone(timedelta(hours=5))              # Pakistan Standard Time (no DST)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}

# -----------------------------------------------------------------------------
# Canonical URLs
# -----------------------------------------------------------------------------

_TRACKING_PARAMS = re.compile(r"^(utm_.*|fbclid|gclid|ref|src|amp|output|cmpid|share)$", re.I)


def canonical_url(url: str) -> str:
    """One spelling per article: https, no 'www.', no tracking params, no '/amp', no trailing slash."""
    if not url:
        return ""
    p = urlparse(url.strip())
    host = p.netloc.lower()
    host = host[4:] if host.startswith("www.") else host
    host = host[2:] if host.startswith("m.") else host          # mobile mirror
    path = re.sub(r"/amp/?$", "", p.path or "/").rstrip("/") or "/"
    query = urlencode(sorted((k, v) for k, v in parse_qsl(p.query) if not _TRACKING_PARAMS.match(k)))
    return urlunparse(("https", host, path, "", query, ""))


# -----------------------------------------------------------------------------
# Fetching with retries, backoff and a failure log
# -----------------------------------------------------------------------------

PERMANENT_STATUS = {400, 401, 403, 404, 410, 451}        # do not retry
RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}


@dataclass
class FetchResult:
    url: str
    ok: bool
    status: Optional[int]
    html: str = ""
    attempts: int = 0
    error: str = ""
    fetched_at: str = ""


@dataclass
class RobustFetcher:
    """requests.Session wrapper: per-host politeness delay, exponential backoff with jitter,
    honours Retry-After, never retries permanent errors, logs every final failure as JSONL."""
    failure_log: Optional[Path] = None
    max_retries: int = 4
    base_delay: float = 1.0           # seconds; delay after attempt k = base * 2**k (+ jitter)
    max_delay: float = 60.0
    min_interval: float = 1.0         # politeness: seconds between requests to the same host
    timeout: float = 20.0
    session: object = None
    sleep: object = time.sleep        # injectable for tests
    _last_hit: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self):
        if self.session is None:
            import requests
            self.session = requests.Session()
            self.session.headers.update(HEADERS)

    def _wait_for_host(self, url: str) -> None:
        host = urlparse(url).netloc
        gap = time.monotonic() - self._last_hit.get(host, -1e9)
        if gap < self.min_interval:
            self.sleep(self.min_interval - gap)
        self._last_hit[host] = time.monotonic()

    def _backoff(self, attempt: int, retry_after: Optional[str]) -> float:
        if retry_after:
            try:
                return min(float(retry_after), self.max_delay)
            except ValueError:
                pass
        return min(self.base_delay * (2 ** attempt), self.max_delay) * (1 + 0.25 * random.random())

    def get(self, url: str) -> FetchResult:
        last_status, last_error = None, ""
        for attempt in range(self.max_retries + 1):
            self._wait_for_host(url)
            try:
                resp = self.session.get(url, timeout=self.timeout)
                last_status = resp.status_code
                if resp.status_code == 200 and resp.text:
                    return FetchResult(url, True, 200, resp.text, attempt + 1, "", _now_utc())
                if resp.status_code in PERMANENT_STATUS:
                    last_error = f"HTTP {resp.status_code} (permanent)"
                    break
                last_error = f"HTTP {resp.status_code}"
                retry_after = resp.headers.get("Retry-After") if hasattr(resp, "headers") else None
            except Exception as exc:                       # timeouts, DNS, connection resets
                last_error, retry_after = f"{type(exc).__name__}: {exc}"[:300], None
            if attempt < self.max_retries:
                self.sleep(self._backoff(attempt, retry_after))
        res = FetchResult(url, False, last_status, "", attempt + 1, last_error, _now_utc())
        self._log_failure(res)
        return res

    def _log_failure(self, res: FetchResult) -> None:
        if not self.failure_log:
            return
        self.failure_log.parent.mkdir(parents=True, exist_ok=True)
        with self.failure_log.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"url": res.url, "status": res.status, "attempts": res.attempts,
                                "error": res.error, "failed_at": res.fetched_at}) + "\n")


def _now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# -----------------------------------------------------------------------------
# Extraction: headline, description, body, publication time
# -----------------------------------------------------------------------------

_TITLE_SUFFIX_RE = re.compile(
    r"\s*[\|\-–—]\s*(the express tribune|express tribune|profit by pakistan today|pakistan today|"
    r"dawn(\.com)?|business recorder|brecorder|mettis global|mettisglobal)\s*$", re.I)
_PUBLISHER_BODY_SELECTORS = [
    "div.story-text", "span.story-text",          # Express Tribune
    "div.td-post-content", "div.entry-content",   # Profit (WordPress)
    "div.story__content",                         # Dawn
    "div.story", "div.content", "article",        # Business Recorder / Mettis / generic
]
FULL_TEXT_MIN_CHARS = 400


def extract_published_at(html: str) -> Dict[str, str]:
    """Publication time from the page itself, most reliable source first.
    Returns {'published_at': ISO string in PKT, 'precision': DATETIME|DATE|'' , 'source': ...}."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html, "html.parser")
    candidates: List[tuple] = []
    for prop in ("article:published_time", "og:article:published_time", "datePublished",
                 "pubdate", "publishdate", "date", "dc.date"):
        tag = soup.find("meta", attrs={"property": prop}) or soup.find("meta", attrs={"name": prop}) \
            or soup.find("meta", attrs={"itemprop": prop})
        if tag and tag.get("content"):
            candidates.append((tag["content"], f"meta:{prop}"))
    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        m = re.search(r'"datePublished"\s*:\s*"([^"]+)"', script.string or "")
        if m:
            candidates.append((m.group(1), "jsonld:datePublished"))
    t = soup.find("time", attrs={"datetime": True})
    if t:
        candidates.append((t["datetime"], "time[datetime]"))
    for raw, src in candidates:
        parsed = parse_timestamp(raw)
        if parsed["published_at"]:
            return {**parsed, "source": src}
    return {"published_at": "", "precision": "", "source": ""}


def parse_timestamp(raw: str) -> Dict[str, str]:
    """Parse to PKT. A bare date keeps precision DATE (time unknown) so later code can be conservative."""
    raw = (raw or "").strip()
    if not raw:
        return {"published_at": "", "precision": ""}
    try:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw):
            return {"published_at": raw, "precision": "DATE"}
        import pandas as pd
        ts = pd.Timestamp(raw)
        if ts.tzinfo is None:
            ts = ts.tz_localize(PKT)                 # Pakistani sites publish local time
        ts = ts.tz_convert(PKT)
        precise = bool(re.search(r"\d{1,2}:\d{2}", raw))
        return {"published_at": ts.isoformat() if precise else ts.date().isoformat(),
                "precision": "DATETIME" if precise else "DATE"}
    except Exception:
        return {"published_at": "", "precision": ""}


def extract_article(html: str, url: str = "") -> Dict[str, str]:
    """Headline, description, full body and publication time from one article page.

    Trafilatura first (main-content extraction that drops menus, ads, 'related stories');
    publisher-specific CSS selectors as fallback. text_coverage says what we really have."""
    from bs4 import BeautifulSoup
    title = description = body = ""
    method = ""
    try:
        import trafilatura
        doc = trafilatura.bare_extraction(html, url=url or None, with_metadata=True,
                                          include_comments=False, include_tables=False,
                                          favor_precision=True)
        if doc is not None:
            d = doc if isinstance(doc, dict) else doc.as_dict()
            title = (d.get("title") or "").strip()
            description = (d.get("description") or "").strip()
            body = (d.get("text") or "").strip()
            method = "trafilatura" if body else ""
    except Exception:
        pass

    soup = BeautifulSoup(html, "html.parser")

    def meta(*names: str) -> str:
        for n in names:
            tag = soup.find("meta", attrs={"property": n}) or soup.find("meta", attrs={"name": n})
            if tag and tag.get("content"):
                return tag["content"].strip()
        return ""

    title = title or meta("og:title", "twitter:title") or \
        ((soup.find("h1") or soup.title or soup.new_tag("x")).get_text(" ", strip=True))
    title = _TITLE_SUFFIX_RE.sub("", title).strip()
    description = description or meta("og:description", "description", "twitter:description")

    if len(body) < FULL_TEXT_MIN_CHARS:                      # publisher-specific fallback
        for sel in _PUBLISHER_BODY_SELECTORS:
            node = soup.select_one(sel)
            if node:
                paras = [p.get_text(" ", strip=True) for p in node.find_all("p")]
                cand = "\n".join(p for p in paras if len(p) > 40)
                if len(cand) > len(body):
                    body, method = cand, f"selector:{sel}"
                if len(body) >= FULL_TEXT_MIN_CHARS:
                    break

    coverage = ("FULL_TEXT" if len(body) >= FULL_TEXT_MIN_CHARS else
                "DESCRIPTION" if (description or body) else
                "HEADLINE_ONLY" if title else "EMPTY")
    pub = extract_published_at(html)
    return {"headline": title, "description": description, "body": body[:20000],
            "text_coverage": coverage, "extraction_method": method or "meta_only",
            "published_at_page": pub["published_at"], "published_at_precision": pub["precision"],
            "published_at_source": pub["source"]}


# -----------------------------------------------------------------------------
# Financial relevance (run BEFORE sentiment)
# -----------------------------------------------------------------------------

_FIN_STRONG = re.compile(
    r"\b(psx|kse[- ]?100|kse|stock exchange|bourse|market watch|shares?|stocks?|equit(y|ies)|"
    r"index|points?|session|bull(s|ish)?|bear(s|ish)?|pmi|gdp|growth|economy|"
    r"earnings|profit after tax|net profit|eps|dividend|bonus shares?|right shares?|payout|"
    r"revenue|turnover|ipo|listing|delist|acquisition|merger|stake|takeover|"
    r"sbp|policy rate|interest rate|monetary policy|inflation|cpi|t-?bills?|pib|sukuk|bonds?|"
    r"rupee|pkr|exchange rates?|forex|reserves|current account|imf|budget|tax(es|ation)?|fbr|"
    r"loans?|debt|deficit|imports?|exports?|trade|investment|investors?|"
    r"circular debt|tariffs?|oil prices?|brent|crude|lng|gas prices?|gold prices?|"
    r"fertili[sz]er|cement|bank(s|ing)?|insurance|refinery|power sector|ipps?|remittances?|"
    r"(rs\.? ?\d[\d,.]*|\d[\d,.]* ?(bn|billion|million|mn|crore)))\b", re.I)
_COMPANY_EVENT = re.compile(r"\b(ceo|chairman|board|president|chief executive|appoint(s|ed)?)\b", re.I)
_NON_FIN = re.compile(
    r"\b(cricket|match|t20|odi|football|hockey|olympics|actor|actress|film|drama|season \d|song|"
    r"singer|tiktoker|celebrity|wedding|recipe|horoscope|weather|rain(fall)?|heatwave|smog|"
    r"earthquake|murder|shot dead|killed|accident|court hearing|bail)\b", re.I)


def financial_relevance(headline: str, text: str = "", has_company: bool = False) -> Dict[str, object]:
    """Transparent rule score in [0, 1]. Company mentions and market vocabulary raise it;
    sport/entertainment/crime/weather vocabulary lowers it, but never overrides two or more
    clear market terms ("PSX loses 550 points as ... arrested" is still market news).
    is_financial = score >= 0.5."""
    blob = f"{headline} {headline} {text[:3000]}"           # headline counted twice
    strong = len(_FIN_STRONG.findall(blob))
    non = len(_NON_FIN.findall(blob))
    company_event = bool(has_company and _COMPANY_EVENT.search(blob))
    score = min(1.0, 0.25 * strong + (0.5 if has_company else 0.0) + (0.25 if company_event else 0.0))
    if strong < 4:                                           # headline twice -> 2 distinct terms
        score -= min(0.6, 0.3 * non)
    score = max(0.0, round(score, 3))
    return {"financial_score": score, "is_financial": score >= 0.5,
            "fin_terms": strong, "non_fin_terms": non}


# -----------------------------------------------------------------------------
# De-duplication: canonical URL, then near-duplicate text within a date window
# -----------------------------------------------------------------------------

def _shingles(text: str, k: int = 5) -> set:
    t = re.sub(r"\W+", " ", (text or "").lower()).strip()
    return {t[i:i + k] for i in range(max(1, len(t) - k + 1))} if t else set()


def _richness(r: Dict) -> tuple:
    rank = {"FULL_TEXT": 3, "DESCRIPTION": 2, "HEADLINE_ONLY": 1}.get(r.get("text_coverage", ""), 0)
    return (rank, len(r.get("body") or r.get("content") or ""), r.get("published_at_precision") == "DATETIME")


def deduplicate(records: Iterable[Dict], sim_threshold: float = 0.85, window_days: int = 2) -> List[Dict]:
    """Keep one record per story.

    1. Same canonical URL  -> same story (keep the richest copy).
    2. Different URLs, published within `window_days`, text Jaccard >= sim_threshold
       -> syndicated copy; marked duplicate_of, not deleted silently.
    Recurring stories with the same headline on DIFFERENT dates ("PSX closes higher")
    are separate events and are kept (the old headline-only de-dup removed them)."""
    by_url: Dict[str, Dict] = {}
    for r in records:
        cu = canonical_url(r.get("url", ""))
        r = dict(r, canonical_url=cu)
        key = cu or f"nourl:{r.get('source')}:{r.get('headline')}:{_date_of(r)}"
        if key not in by_url or _richness(r) > _richness(by_url[key]):
            by_url[key] = r
    rows = sorted(by_url.values(), key=lambda r: (_date_of(r), -_richness(r)[0]))
    kept: List[Dict] = []
    recent: List[tuple] = []                 # (date, headline shingles, text shingles, has_body, index)
    for r in rows:
        d = _date_of(r)
        body = (r.get("body") or r.get("content") or "")[:1500]
        sh_h = _shingles(r.get("headline", ""))
        sh_t = _shingles(f"{r.get('headline', '')} {body}")
        has_body = len(body) >= 200
        recent = [x for x in recent if d and x[0] and (_days(x[0], d) <= window_days)]
        dup_of = None
        for d0, h0, t0, b0, idx in recent:
            if has_body and b0:
                # both have text: compare text, allow the whole date window (syndication lag)
                similar = bool(t0) and len(sh_t & t0) / len(sh_t | t0) >= sim_threshold
            else:
                # headline-only evidence is weaker: same calendar day required, otherwise a
                # daily recurring headline ("PSX closes higher") would be merged across days
                similar = d0 == d and bool(h0) and len(sh_h & h0) / len(sh_h | h0) >= sim_threshold
            if similar:
                dup_of = kept[idx]["canonical_url"]
                break
        r = dict(r, duplicate_of=dup_of, is_duplicate=dup_of is not None)
        kept.append(r)
        if dup_of is None:
            recent.append((d, sh_h, sh_t, has_body, len(kept) - 1))
    return kept


def _date_of(r: Dict) -> str:
    return str(r.get("published_at_page") or r.get("published_at") or "")[:10]


def _days(a: str, b: str) -> int:
    try:
        return abs((datetime.fromisoformat(a) - datetime.fromisoformat(b)).days)
    except ValueError:
        return 10 ** 6
