"""InvestOPak Financial News Engine.

Fetches live Pakistan market news (Business Recorder, Express Tribune, Dawn),
tags sectors and PSX tickers, computes FinBERT / NLP financial sentiment,
and stores articles into PostgreSQL (research schema) and local cache.
"""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

try:
    import feedparser
except ImportError:
    feedparser = None

try:
    from sqlalchemy import text
except ImportError:
    text = None

from . import config
from .db.database import engine

logger = logging.getLogger("investopak.news")

# Paths
HISTORICAL_CSV_PATH = config.BASE_DIR / "data" / "financial_news_historical_2002_2026.csv"
LIVE_NEWS_CACHE_PATH = config.BASE_DIR / "data" / "live_news_cache.json"

# Active RSS Feeds - Dedicated Market & Financial Desks Only
LIVE_RSS_FEEDS = [
    {
        "source": "Business Recorder",
        "url": "https://www.brecorder.com/feeds/markets",
        "category": "Markets",
        "weight": 1.2,
    },
    {
        "source": "Business Recorder",
        "url": "https://www.brecorder.com/feeds/business-finance",
        "category": "Business & Finance",
        "weight": 1.1,
    },
    {
        "source": "The Express Tribune",
        "url": "https://tribune.com.pk/feed/business",
        "category": "Business & PSX",
        "weight": 1.0,
    },
    {
        "source": "Dawn",
        "url": "https://www.dawn.com/feed/business",
        "category": "Business & Economy",
        "weight": 1.0,
    },
    {
        "source": "Business Recorder",
        "url": "https://www.brecorder.com/feeds/world",
        "category": "Global Markets & Oil",
        "weight": 0.8,
    },
]

# Sector Keywords Mapping
SECTOR_MAP = {
    "Commercial Banks & Financials": [
        "bank", "banking", "hbl", "ubl", "mcb", "mebl", "abl", "nbp", "bahl", "fabl",
        "state bank", "sbp", "policy rate", "interest rate", "kibor", "monetary policy",
        "forex reserves", "dollar", "rupee", "depreciation", "appreciation", "imf loan"
    ],
    "Oil & Gas / Energy": [
        "oil", "gas", "petroleum", "ogdc", "ppl", "pso", "sngp", "ssgc", "refinery",
        "brent", "crude", "fuel", "diesel", "petrol", "lng", "exploration", "circular debt",
        "hydrocarbon", "mari petroleum", "atrl", "prl", "nrl"
    ],
    "Fertilizer & Agriculture": [
        "fertilizer", "urea", "dap", "engro", "ffc", "fatima", "efert", "feed gas",
        "crops", "wheat", "cotton", "agriculture", "farmer", "subsidy"
    ],
    "Cement & Construction": [
        "cement", "luck", "dgkc", "mlcf", "fccl", "chcc", "clinker", "construction",
        "infrastructure", "cpec", "dispatches", "housing", "real estate"
    ],
    "Technology & Telecom": [
        "technology", "software", "sys", "systems limited", "trg", "ptcl", "telecom",
        "broadband", "it export", "freelancer", "remittances", "ai", "digital"
    ],
    "Power & Utilities": [
        "nepra", "hydel", "wapda", "power plant", "electricity", "tariff", "hubco", "kapco",
        "discom", "capacity payment", "solar", "wind energy"
    ],
    "Automobile Assemblers": [
        "auto", "automobile", "car", "assembler", "indu", "psmc", "hcar", "toyota", "honda", "suzuki", "sazew", "mtl", "tractor"
    ],
    "Pharma & Healthcare": [
        "pharma", "pharmaceutical", "medicine", "drug", "searl", "glaxo", "gsk", "agp", "abot", "feroz", "healthcare", "hospital"
    ],
    "Textile & Exports": [
        "textile", "garment", "apparel", "yarn", "fabric", "interloop", "ilp", "nml", "nishat", "gul ahmed", "gadt", "exports", "export"
    ],
    "Geopolitics & Macro Economy": [
        "imf", "extended fund facility", "eff", "world bank", "geopolitical", "middle east",
        "israel", "iran", "gulf", "sovereign", "debt", "budget", "fbr", "tax revenue",
        "inflation", "cpi", "fiscal deficit", "economic zone", "special economic zone"
    ],
}

# Key PSX Tickers
KNOWN_TICKERS = [
    "KSE100", "OGDC", "PPL", "LUCK", "ENGRO", "FFC", "HBL", "UBL", "MCB", "MEBL",
    "SYS", "TRG", "PSO", "DGKC", "MLCF", "FCCL", "CHCC", "HUBC", "FATIMA", "EFERT",
    "INDU", "PSMC", "HCAR", "SNGP", "SSGC", "PRL", "ATRL", "NRL", "SEARL", "ILP",
    "NML", "MTL", "PIOC", "BAHL", "ABL", "NBP", "FABL", "KAPCO", "MARI"
]

# FinBERT / Financial NLP Lexicon
BULLISH_KEYWORDS = [
    "surge", "surges", "surging", "soar", "soars", "soaring", "gain", "gains", "rally", "rallies",
    "profit jump", "earnings surge", "dividend", "rate cut", "imf approval", "approves", "approved",
    "export surge", "growth", "expansion", "record high", "bullish", "upgrade", "outperform",
    "upper circuit", "inflow", "inflows", "reserves rise", "bonus", "turnaround", "relief",
    "deal signed", "agreement", "investment", "economic zone", "positive", "stabilize", "stimulus"
]

BEARISH_KEYWORDS = [
    "plunge", "plunges", "slide", "slides", "slump", "slumps", "tumble", "tumbles", "fall", "falls",
    "drop", "drops", "decline", "declines", "losses", "loss", "rate hike", "inflation surge",
    "tension", "tensions", "conflict", "clash", "war", "deficit", "devaluation", "lower circuit",
    "bearish", "downgrade", "default", "penalty", "dispute", "red", "curbs", "pressure",
    "debt crisis", "weakness", "unrest", "bomb", "strike", "rattle", "rattles", "rattled"
]

# ==============================================================================
# STRICT FINANCIAL & STOCK MARKET RELEVANCE FILTERING
# ==============================================================================

# Unrelated / Non-Market Negative Keywords (instant rejection)
IRRELEVANT_PATTERNS = [
    r"\bcricket\b", r"\bpsl\b", r"\bpcb\b", r"\bipl\b", r"\bt20\b", r"\bodi\b",
    r"\bwicket\b", r"\bbatsman\b", r"\bbowler\b", r"\binnings\b", r"\bfootball\b",
    r"\bfifa\b", r"\bhockey\b", r"\btennis\b", r"\bolympic\b", r"\bgoalkeeper\b",
    r"\bpremier league\b", r"\bactor\b", r"\bactress\b", r"\bcelebrity\b",
    r"\bmovie\b", r"\bfilm\b", r"\bcinema\b", r"\bshowbiz\b", r"\bdrama serial\b",
    r"\bpubg\b", r"\bvideo game\b", r"\bsuicide\b", r"\bmurder\b", r"\brape\b",
    r"\btorture\b", r"\bpolice excess\b", r"\bdacoity\b", r"\bkidnap\b",
    r"\baccident kills\b", r"\bbodies found\b", r"\bdark web\b", r"\btransgender\b",
    r"\bbasant\b", r"\bkite flying\b", r"\bfestival\b", r"\bchurch\b", r"\bmosque bombing\b",
    r"\bhospital staff\b", r"\bself-harm\b", r"\bsports\b", r"\bwedding\b"
]

# Domain 1: Direct PSX / Stock Market Patterns
STOCK_PATTERNS = [
    r"\bpsx\b", r"\bkse[- ]?100\b", r"\bkse[- ]?30\b", r"\bstock exchange\b",
    r"\bequit(y|ies)\b", r"\bshare[s]? market\b", r"\bbourse[s]?\b", r"\bsecp\b",
    r"\bdividend[s]?\b", r"\bearnings\b", r"\bquarterly (profit|loss)\b",
    r"\bannual report\b", r"\bbonus share[s]?\b", r"\bright[s]? issue\b",
    r"\bipo\b", r"\bdelisting\b", r"\bshare buyback\b", r"\btrading session\b",
    r"\bpoints drop\b", r"\bpoints rally\b", r"\bcircuit breaker\b",
    r"\blisted (company|companies|firm|firms|scrips)\b", r"\bmarket capitali[sz]ation\b",
    r"\bmutual fund[s]?\b", r"\bbroker(age)?\b", r"\bindex closed\b", r"\bbenchmark index\b"
]

# Domain 2: Macroeconomic & Central Bank Monetary Policy Patterns
MACRO_PATTERNS = [
    r"\bstate bank of pakistan\b", r"\bsbp\b", r"\bmonetary policy\b", r"\bpolicy rate\b",
    r"\binterest rate[s]?\b", r"\bdiscount rate\b", r"\bkibor\b", r"\binflation\b",
    r"\bcpi\b", r"\bforex reserves\b", r"\bforeign exchange reserves\b", r"\brupee\b",
    r"\bpkr\b", r"\bdollar rate\b", r"\bimf\b", r"\bextended fund facility\b", r"\beff\b",
    r"\bworld bank\b", r"\bsovereign debt\b", r"\beurobond\b", r"\bsukuk\b",
    r"\btreasury bill[s]?\b", r"\bt-bill[s]?\b", r"\bpib[s]?\b", r"\bfbr\b",
    r"\btax revenue\b", r"\bcapital gains tax\b", r"\bcgt\b", r"\bsuper tax\b",
    r"\bfiscal deficit\b", r"\bcurrent account (deficit|surplus)\b",
    r"\btrade (deficit|surplus)\b", r"\bremittance[s]?\b", r"\bcircular debt\b",
    r"\bgdp growth\b"
]

# Domain 3: Key PSX Sector Catalysts Patterns
SECTOR_PATTERNS = [
    r"\bpetroleum levy\b", r"\bpetrol(eum)? price[s]?\b", r"\bdiesel price[s]?\b",
    r"\bcrude oil\b", r"\bbrent crude\b", r"\bopec\b", r"\blng cargo(es)?\b",
    r"\brefiner(y|ies)\b", r"\bgas tariff[s]?\b", r"\bgas price[s]?\b",
    r"\belectricity tariff[s]?\b", r"\bnepra\b", r"\bpower tariff[s]?\b",
    r"\burea price[s]?\b", r"\bfertilizer subsidy\b", r"\bfeed gas\b",
    r"\bcement dispatch(es)?\b", r"\bclinker\b", r"\bspecial economic zone\b",
    r"\bsez\b", r"\bit export[s]?\b", r"\bsoftware export[s]?\b",
    r"\b5g (spectrum|sites|network|rollout)\b", r"\bcar sales\b",
    r"\bautomobile assembler[s]?\b", r"\bauto financing\b",
    r"\bogdc\b", r"\bppl\b", r"\bluck(y cement)?\b", r"\bengro\b", r"\bffc\b",
    r"\bhbl\b", r"\bubl\b", r"\bmcb\b", r"\bmebl\b", r"\bsys\b", r"\btrg\b",
    r"\bpso\b", r"\bdgkc\b", r"\bmlcf\b", r"\bfccl\b", r"\bhubco\b", r"\bmari\b"
]

# Domain 4: Global Catalysts Impacting PSX / Emerging Markets
GLOBAL_CATALYST_PATTERNS = [
    r"\bmiddle east (conflict|war|tensions)\b", r"\bstrait of hormuz\b",
    r"\bred sea shipping\b", r"\bglobal oil market[s]?\b", r"\bfed (rate|cut|hike)\b",
    r"\bglobal (bourses|stocks|shares)\b"
]


def is_market_relevant(title: str, summary: str = "") -> Tuple[bool, float, str]:
    """Strictly evaluate if an article directly or indirectly impacts PSX / listed stocks / economy."""
    text = f"{title}. {summary}".lower()

    # 1. Negative exclusion check
    has_negative = any(re.search(pat, text) for pat in IRRELEVANT_PATTERNS)
    has_direct_psx = any(re.search(pat, text) for pat in STOCK_PATTERNS[:4])  # explicit PSX/KSE/Stock Exchange

    if has_negative and not has_direct_psx:
        return False, 0.0, "Irrelevant"

    # 2. Check Positive Domains
    is_stock = any(re.search(pat, text) for pat in STOCK_PATTERNS)
    is_macro = any(re.search(pat, text) for pat in MACRO_PATTERNS)
    is_sector = any(re.search(pat, text) for pat in SECTOR_PATTERNS)
    is_global = any(re.search(pat, text) for pat in GLOBAL_CATALYST_PATTERNS)

    if is_stock:
        return True, 0.95, "PSX Equities & Bourses"
    if is_macro:
        return True, 0.88, "Macro, SBP & Forex"
    if is_sector:
        return True, 0.82, "Sectoral Catalysts"
    if is_global:
        return True, 0.75, "Global Oil & Macro"

    return False, 0.0, "Non-Market"


def _clean_html(raw_html: str) -> str:
    """Strip HTML tags and unescape entities."""
    if not raw_html:
        return ""
    text_content = re.sub(r"<[^>]+>", " ", raw_html)
    text_content = re.sub(r"&nbsp;|&amp;|&quot;|&#39;|&lt;|&gt;", " ", text_content)
    text_content = re.sub(r"\s+", " ", text_content).strip()
    return text_content


def detect_sectors(text_content: str) -> List[str]:
    """Detect matching PSX sectors from text."""
    lower = text_content.lower()
    matched = []
    for sector, kw_list in SECTOR_MAP.items():
        if any(kw in lower for kw in kw_list):
            matched.append(sector)
    return matched if matched else ["Market Wide / Macro"]


def detect_tickers(text_content: str) -> List[str]:
    """Extract PSX stock tickers mentioned in text."""
    symbols_found = set()
    upper = text_content.upper()
    for t in KNOWN_TICKERS:
        pattern = r"\b" + re.escape(t) + r"\b"
        if re.search(pattern, upper):
            symbols_found.add(t)

    # General market macro tags
    if any(m in upper for m in ["PSX", "KSE", "STOCK EXCHANGE", "BENCHMARK", "SHARES", "EQUITIES"]):
        symbols_found.add("KSE100")

    return sorted(list(symbols_found))


# --------------------------------------------------------------------------------------
# Sentiment for live news.
# The real FinBERT model lives in Module 2 (run it with:
#   python -m uvicorn api.app:app --app-dir "module 2 news sentiment analysis" --port 8002).
# compute_finbert_sentiment() asks Module 2 first. Only if Module 2 is not running does it fall
# back to a keyword count, and that result is labelled method="keyword_lexicon" so the UI and the
# report never call a keyword count "FinBERT".
# --------------------------------------------------------------------------------------
MODULE2_API_BASE = os.getenv("MODULE2_API_BASE", "http://127.0.0.1:8002")  # not "localhost": avoids the ~2 s IPv6 attempt on Windows
_MODULE2_CACHE: Dict[str, Dict[str, Any]] = {}
_MODULE2_RETRY_AFTER = 0.0  # epoch seconds; avoids waiting on a stopped service for every headline
_LABEL_TO_MARKET = {"POSITIVE": "BULLISH", "NEGATIVE": "BEARISH", "NEUTRAL": "NEUTRAL"}


def _module2_finbert(text_content: str) -> Optional[Dict[str, Any]]:
    """Score text with Module 2's FinBERT (+ calibrator). Returns None if Module 2 is unavailable."""
    global _MODULE2_RETRY_AFTER
    import json as _json
    import time as _time
    from urllib.request import Request as _Request, urlopen as _urlopen

    if _time.time() < _MODULE2_RETRY_AFTER:
        return None
    key = hashlib.sha1(text_content.encode("utf-8", errors="ignore")).hexdigest()
    if key in _MODULE2_CACHE:
        return _MODULE2_CACHE[key]
    try:
        req = _Request(
            f"{MODULE2_API_BASE}/api/module2/sentiment/analyze",
            data=_json.dumps({"headline": text_content[:1000], "use_model": "finbert"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with _urlopen(req, timeout=8) as resp:
            data = _json.loads(resp.read())
    except Exception as exc:
        logger.info("Module 2 FinBERT unavailable (%s); using keyword fallback for 5 minutes", exc)
        _MODULE2_RETRY_AFTER = _time.time() + 300
        return None
    probs = data["sentiment_probabilities"]
    label = _LABEL_TO_MARKET.get(data["sentiment"], "NEUTRAL")
    conf = int(round(100 * float(data["sentiment_confidence"])))
    result = {
        "label": label,
        "score": round(float(probs["POSITIVE"]) - float(probs["NEGATIVE"]), 2),
        "confidence": conf,
        "display": f"{label} {conf}%",
        "method": "finbert",
        "model_version": data.get("model_version", ""),
    }
    _MODULE2_CACHE[key] = result
    return result


def compute_finbert_sentiment(text_content: str) -> Dict[str, Any]:
    """Sentiment for a live headline: Module 2 FinBERT if running, otherwise keyword fallback."""
    return _module2_finbert(text_content) or _keyword_sentiment(text_content)


def _keyword_sentiment(text_content: str) -> Dict[str, Any]:
    """Keyword-count fallback. NOT FinBERT: labelled method="keyword_lexicon"."""
    lower = text_content.lower()

    bull_hits = sum(1 for kw in BULLISH_KEYWORDS if kw in lower)
    bear_hits = sum(1 for kw in BEARISH_KEYWORDS if kw in lower)

    # Context amplification for strong financial headlines
    if "imf approves" in lower or "interest rate cut" in lower or "record profit" in lower:
        bull_hits += 2
    if "geopolitical tension" in lower or "slides over" in lower or "plunges" in lower or "rattle" in lower:
        bear_hits += 2

    total_hits = bull_hits + bear_hits

    if total_hits == 0:
        return {
            "label": "NEUTRAL",
            "score": 0.05,
            "confidence": 62,
            "display": "NEUTRAL (keyword)",
            "method": "keyword_lexicon",
        }

    net = bull_hits - bear_hits
    score = round(max(-1.0, min(1.0, net / max(total_hits, 1))), 2)

    if net > 0:
        conf = min(95, 68 + bull_hits * 6)
        label = "BULLISH"
    elif net < 0:
        conf = min(95, 68 + bear_hits * 6)
        label = "BEARISH"
    else:
        conf = 60
        label = "NEUTRAL"

    return {
        "label": label,
        "score": score,
        "confidence": conf,
        "display": f"{label} (keyword)",
        "method": "keyword_lexicon",
    }


def _get_time_ago(dt: datetime) -> str:
    """Format human-readable relative time."""
    now = datetime.now(timezone.utc)
    diff = now - dt
    seconds = int(diff.total_seconds())

    if seconds < 60:
        return "Just now"
    elif seconds < 3600:
        mins = max(1, seconds // 60)
        return f"{mins} min{'s' if mins > 1 else ''} ago"
    elif seconds < 86400:
        hours = seconds // 3600
        return f"{hours} hr{'s' if hours > 1 else ''} ago"
    else:
        days = seconds // 86400
        if days == 1:
            return "Yesterday"
        elif days < 30:
            return f"{days} days ago"
        else:
            return dt.strftime("%b %d, %Y")


def _fetch_og_image(url: str) -> Optional[str]:
    """Fetch og:image / twitter:image from article HTML head (first 36 KB, fast timeout)."""
    if not url or not url.startswith("http"):
        return None
    from urllib.request import Request as _Request, urlopen as _urlopen
    try:
        req = _Request(url, headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"})
        with _urlopen(req, timeout=3.5) as resp:
            chunk = resp.read(36864).decode("utf-8", errors="ignore")
        for pat in (
            r'<meta[^>]+property=["\']og:image["\'][^>]+content=["\'](https?://[^"\']+)["\']',
            r'<meta[^>]+content=["\'](https?://[^"\']+)["\'][^>]+property=["\']og:image["\']',
            r'<meta[^>]+name=["\']twitter:image["\'][^>]+content=["\'](https?://[^"\']+)["\']',
        ):
            m = re.search(pat, chunk, re.I)
            if m:
                return m.group(1).strip()
    except Exception:
        return None
    return None


def _extract_entry_images(entry: Any, link: str, cached_article: Optional[Dict[str, Any]] = None) -> Tuple[Optional[str], Optional[str]]:
    """Extract (image_url, thumbnail_url) from RSS media tags, HTML body, cache, or og:image."""
    image_url: Optional[str] = None
    thumb_url: Optional[str] = None

    # 1. RSS media:content & media:thumbnail (Dawn & Business Recorder provide both)
    for m in (entry.get("media_content") or []):
        u = str(m.get("url") or "").strip()
        if u.startswith("http"):
            image_url = u
            break
    for m in (entry.get("media_thumbnail") or []):
        u = str(m.get("url") or "").strip()
        if u.startswith("http"):
            thumb_url = u
            break

    # 2. RSS enclosures
    if not image_url:
        for enc in (entry.get("enclosures") or []):
            u = str(enc.get("href") or enc.get("url") or "").strip()
            if u.startswith("http") and ("image" in str(enc.get("type") or "").lower() or re.search(r"\.(jpg|jpeg|png|webp)(\?|$)", u, re.I)):
                image_url = u
                break

    # 3. Embedded <img> tag inside RSS summary/content
    if not image_url:
        raw_html = (entry.get("summary") or "") + " " + " ".join(c.get("value", "") for c in (entry.get("content") or []))
        m_img = re.search(r'<img[^>]+src=["\'](https?://[^"\']+)["\']', raw_html, re.I)
        if m_img:
            image_url = m_img.group(1).strip()

    # 4. Reuse cached image_url if present
    if not image_url and cached_article and cached_article.get("image_url"):
        image_url = str(cached_article["image_url"]).strip() or None
    if not thumb_url and cached_article and cached_article.get("thumbnail_url"):
        thumb_url = str(cached_article["thumbnail_url"]).strip() or None

    # 5. Fast og:image lookup for sources without RSS media tags (e.g. Express Tribune)
    if not image_url and link:
        image_url = _fetch_og_image(link)

    if not thumb_url:
        thumb_url = image_url
    if not image_url:
        image_url = thumb_url

    return image_url, thumb_url


def fetch_live_news_rss() -> List[Dict[str, Any]]:
    """Fetch live news from configured Business Recorder, Tribune, and Dawn RSS feeds."""
    articles = []
    seen_urls = set()
    # Reuse FinBERT scores & cached thumbnails already saved in the cache file
    cached_list = load_live_cache()
    previous_all = {a.get("content_hash"): a for a in cached_list if a.get("content_hash")}
    previous = {k: v for k, v in previous_all.items() if v.get("sentiment_method") == "finbert"}

    for feed_info in LIVE_RSS_FEEDS:
        feed_url = feed_info["url"]
        source_name = feed_info["source"]
        category = feed_info["category"]

        try:
            parsed = feedparser.parse(feed_url)
            for entry in parsed.entries[:25]:
                link = entry.get("link", "").strip()
                if not link or link in seen_urls:
                    continue
                seen_urls.add(link)

                title = _clean_html(entry.get("title", ""))
                summary = _clean_html(entry.get("summary", entry.get("description", "")))
                full_text = f"{title}. {summary}"

                # Strict Market & Stock Impact Filter
                is_rel, rel_score, rel_domain = is_market_relevant(title, summary)
                if not is_rel:
                    continue

                # Publication timestamp
                pub_dt = None
                if "published" in entry:
                    try:
                        pub_dt = parsedate_to_datetime(entry.published)
                        if pub_dt.tzinfo is None:
                            pub_dt = pub_dt.replace(tzinfo=timezone.utc)
                    except Exception:
                        pass
                if not pub_dt:
                    pub_dt = datetime.now(timezone.utc)

                sectors = detect_sectors(full_text)
                tickers = detect_tickers(full_text)
                content_hash = hashlib.sha256(f"{title}_{link}".encode("utf-8")).hexdigest()
                old = previous.get(content_hash)
                if old is not None:
                    sentiment_info = {"label": old["sentiment"], "score": old["sentiment_score"],
                                      "confidence": old["confidence"], "method": "finbert"}
                else:
                    sentiment_info = compute_finbert_sentiment(full_text)

                now_utc = datetime.now(timezone.utc)
                minutes_offset = max(0, int((now_utc - pub_dt).total_seconds() / 60.0))
                image_url, thumbnail_url = _extract_entry_images(entry, link, previous_all.get(content_hash))

                article_obj = {
                    "source": source_name,
                    "category": rel_domain if rel_domain else category,
                    "market_domain": rel_domain,
                    "relevance_score": rel_score,
                    "title": title,
                    "summary": summary if summary else title,
                    "url": link,
                    "image_url": image_url,
                    "thumbnail_url": thumbnail_url,
                    "published_at": pub_dt.isoformat(),
                    "minutes_offset": minutes_offset,
                    "time_ago": _get_time_ago(pub_dt),
                    "sectors": ", ".join(sectors),
                    "sector_list": sectors,
                    "stocks": tickers if tickers else ["KSE100"],
                    "sentiment": sentiment_info["label"],
                    "sentiment_score": sentiment_info["score"],
                    "confidence": sentiment_info["confidence"],
                    "sentiment_method": sentiment_info.get("method", "keyword_lexicon"),
                    "content_hash": content_hash,
                    "is_live": True,
                }
                articles.append(article_obj)
        except Exception as exc:
            logger.warning("Error fetching RSS feed %s: %s", feed_url, exc)

    # Sort descending by published_at
    articles.sort(key=lambda x: x.get("published_at", ""), reverse=True)
    return articles


def purge_irrelevant_articles_from_db() -> int:
    """Purge any non-financial / non-market articles from PostgreSQL research schema."""
    if engine is None:
        return 0
    purged = 0
    try:
        with engine.connect() as conn:
            articles = conn.execute(text("SELECT article_id, title, content FROM research.news_articles")).fetchall()
            for aid, title, content in articles:
                relevant, _, _ = is_market_relevant(title, content or "")
                if not relevant:
                    conn.execute(text("DELETE FROM research.news_articles WHERE article_id = :aid"), {"aid": aid})
                    purged += 1
            conn.commit()
    except Exception as exc:
        logger.warning("Error purging irrelevant articles: %s", exc)
    return purged


def save_live_cache(articles: List[Dict[str, Any]]) -> None:
    """Save live news to cache file for frontend speed & reliability."""
    try:
        LIVE_NEWS_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        LIVE_NEWS_CACHE_PATH.write_text(json.dumps(articles, indent=2), encoding="utf-8")
        frontend_cache = config.FRONTEND_DIR / "data" / "live_news_cache.json"
        if config.FRONTEND_DIR.exists():
            frontend_cache.parent.mkdir(parents=True, exist_ok=True)
            frontend_cache.write_text(json.dumps(articles, indent=2), encoding="utf-8")
    except Exception as exc:
        logger.warning("Failed to write live news cache: %s", exc)


def load_live_cache() -> List[Dict[str, Any]]:
    """Load cached live news if present."""
    if LIVE_NEWS_CACHE_PATH.exists():
        try:
            return json.loads(LIVE_NEWS_CACHE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return []


def sync_live_news_to_db() -> Dict[str, Any]:
    """Fetch live news feeds and persist to PostgreSQL research schema and JSON cache."""
    live_articles = fetch_live_news_rss()
    if not live_articles:
        return {"status": "no_news_fetched", "count": 0}

    # Save fast cache
    save_live_cache(live_articles)

    db_inserted = 0
    db_updated = 0

    if engine is not None:
        try:
            with engine.connect() as conn:
                # Ensure unique index exists matching the conflict target
                conn.execute(text("""
                    CREATE UNIQUE INDEX IF NOT EXISTS uq_news_articles_canonical_url
                        ON research.news_articles (canonical_url)
                        WHERE canonical_url IS NOT NULL;
                """))

                # 1. Ensure news sources exist
                sources = set(a["source"] for a in live_articles)
                for src in sources:
                    conn.execute(text("""
                        INSERT INTO research.news_sources (source_name, source_url, source_type)
                        VALUES (:name, :url, 'news')
                        ON CONFLICT (source_name) DO NOTHING
                    """), {"name": src, "url": f"https://www.{src.lower().replace(' ', '')}.com"})

                # Map source names to IDs
                source_rows = conn.execute(text("SELECT source_name, news_source_id FROM research.news_sources")).fetchall()
                source_id_map = {r[0]: r[1] for r in source_rows}

                # Stock map
                stock_rows = conn.execute(text("SELECT symbol, stock_id FROM market.stocks")).fetchall()
                stock_id_map = {r[0].upper(): r[1] for r in stock_rows}

                for art in live_articles:
                    src_id = source_id_map.get(art["source"])
                    pub_dt = datetime.fromisoformat(art["published_at"])
                    metadata_json = json.dumps({
                        "summary": art["summary"],
                        "sectors": art["sector_list"],
                        "sentiment": art["sentiment"],
                        "confidence": art["confidence"],
                        "category": art["category"],
                        "image_url": art.get("image_url"),
                        "thumbnail_url": art.get("thumbnail_url"),
                    })

                    res = conn.execute(text("""
                        INSERT INTO research.news_articles (
                            news_source_id, canonical_url, title, content, content_hash,
                            language, published_at, metadata
                        ) VALUES (
                            :src_id, :url, :title, :content, :chash,
                            'en', :pub_at, CAST(:meta AS jsonb)
                        )
                        ON CONFLICT (canonical_url) WHERE canonical_url IS NOT NULL DO UPDATE SET
                            title = EXCLUDED.title,
                            content = EXCLUDED.content,
                            metadata = EXCLUDED.metadata
                        RETURNING article_id
                    """), {
                        "src_id": src_id,
                        "url": art["url"],
                        "title": art["title"],
                        "content": art["summary"],
                        "chash": art["content_hash"],
                        "pub_at": pub_dt,
                        "meta": metadata_json,
                    })

                    row = res.fetchone()
                    if row:
                        article_id = row[0]
                        db_inserted += 1

                        # Insert sentiment
                        conn.execute(text("""
                            INSERT INTO research.news_sentiments (
                                article_id, sentiment_label, sentiment_score, confidence
                            ) VALUES (
                                :aid, :label, :score, :conf
                            )
                        """), {
                            "aid": article_id,
                            "label": art["sentiment"].lower() if art["sentiment"].lower() in ('positive', 'neutral', 'negative') else ('positive' if art["sentiment"] == 'BULLISH' else ('negative' if art["sentiment"] == 'BEARISH' else 'neutral')),
                            "score": art["sentiment_score"],
                            "conf": art["confidence"] / 100.0,
                        })

                        # Link stocks
                        for sym in art["stocks"]:
                            sid = stock_id_map.get(sym.upper())
                            if sid:
                                conn.execute(text("""
                                    INSERT INTO research.article_stock_links (
                                        article_id, stock_id, relevance_score, link_method
                                    ) VALUES (
                                        :aid, :sid, 0.90, 'regex_ticker_match'
                                    )
                                    ON CONFLICT (article_id, stock_id) DO NOTHING
                                """), {"aid": article_id, "sid": sid})

                conn.commit()
        except Exception as exc:
            logger.error("Error writing live news to PostgreSQL: %s", exc)

    return {
        "status": "success",
        "live_articles_fetched": len(live_articles),
        "db_inserted": db_inserted,
        "cache_file": str(LIVE_NEWS_CACHE_PATH),
    }


def seed_historical_news_to_db() -> Dict[str, Any]:
    """Ingest historical news from financial_news_historical_2002_2026.csv into PostgreSQL."""
    if not HISTORICAL_CSV_PATH.exists():
        return {"error": f"File not found: {HISTORICAL_CSV_PATH}"}

    if engine is None:
        return {"error": "PostgreSQL engine not connected"}

    inserted = 0
    skipped = 0

    try:
        with engine.connect() as conn:
            # 1. Ensure standard sources
            standard_sources = ["Dawn", "Business Recorder", "The Express Tribune", "Profit", "The News"]
            for s in standard_sources:
                conn.execute(text("""
                    INSERT INTO research.news_sources (source_name, source_type)
                    VALUES (:s, 'news')
                    ON CONFLICT (source_name) DO NOTHING
                """), {"s": s})

            source_rows = conn.execute(text("SELECT source_name, news_source_id FROM research.news_sources")).fetchall()
            source_id_map = {r[0]: r[1] for r in source_rows}

            stock_rows = conn.execute(text("SELECT symbol, stock_id FROM market.stocks")).fetchall()
            stock_id_map = {r[0].upper(): r[1] for r in stock_rows}

            # Ensure unique index exists matching the conflict target
            conn.execute(text("""
                CREATE UNIQUE INDEX IF NOT EXISTS uq_news_articles_canonical_url
                    ON research.news_articles (canonical_url)
                    WHERE canonical_url IS NOT NULL;
            """))

            with open(HISTORICAL_CSV_PATH, "r", encoding="utf-8-sig", errors="replace") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    url = (row.get("url") or "").strip()
                    title = (row.get("headline") or row.get("title") or "").strip()
                    if not title:
                        skipped += 1
                        continue

                    publisher = (row.get("publisher") or "Dawn").strip()
                    src_id = source_id_map.get(publisher) or source_id_map.get("Dawn")

                    summary = (row.get("summary") or "").strip()
                    article_text = (row.get("article_text") or summary).strip()
                    pub_str = (row.get("published_at") or "").strip()
                    symbols_raw = (row.get("symbols_mentioned") or "").strip()
                    sector_raw = (row.get("relevant_sector_or_market") or "").strip()

                    try:
                        pub_dt = datetime.fromisoformat(pub_str)
                    except Exception:
                        pub_dt = datetime(2020, 1, 1, tzinfo=timezone.utc)

                    content_hash = hashlib.sha256(f"{title}_{url}".encode("utf-8")).hexdigest()
                    sentiment_info = compute_finbert_sentiment(f"{title}. {summary}")

                    meta = json.dumps({
                        "summary": summary,
                        "symbols_mentioned": symbols_raw,
                        "relevant_sector": sector_raw,
                        "historical": True,
                    })

                    res = conn.execute(text("""
                        INSERT INTO research.news_articles (
                            news_source_id, canonical_url, title, content, content_hash,
                            language, published_at, metadata
                        ) VALUES (
                            :src_id, :url, :title, :content, :chash,
                            'en', :pub_at, CAST(:meta AS jsonb)
                        )
                        ON CONFLICT (canonical_url) WHERE canonical_url IS NOT NULL DO UPDATE SET
                            title = EXCLUDED.title
                        RETURNING article_id
                    """), {
                        "src_id": src_id,
                        "url": url if url else f"urn:historical:{content_hash}",
                        "title": title,
                        "content": article_text,
                        "chash": content_hash,
                        "pub_at": pub_dt,
                        "meta": meta,
                    })

                    art_row = res.fetchone()
                    if art_row:
                        aid = art_row[0]
                        inserted += 1

                        # Sentiment
                        conn.execute(text("""
                            INSERT INTO research.news_sentiments (
                                article_id, sentiment_label, sentiment_score, confidence
                            ) VALUES (
                                :aid, :label, :score, :conf
                            )
                        """), {
                            "aid": aid,
                            "label": sentiment_info["label"].lower() if sentiment_info["label"].lower() in ('positive', 'neutral', 'negative') else ('positive' if sentiment_info["label"] == 'BULLISH' else 'neutral'),
                            "score": sentiment_info["score"],
                            "conf": sentiment_info["confidence"] / 100.0,
                        })

                        # Link symbols
                        cand_symbols = re.findall(r"\b[A-Z]{3,8}\b", f"{symbols_raw} {title}")
                        for sym in cand_symbols:
                            sid = stock_id_map.get(sym)
                            if sid:
                                conn.execute(text("""
                                    INSERT INTO research.article_stock_links (
                                        article_id, stock_id, relevance_score, link_method
                                    ) VALUES (
                                        :aid, :sid, 0.95, 'historical_tag'
                                    )
                                    ON CONFLICT (article_id, stock_id) DO NOTHING
                                """), {"aid": aid, "sid": sid})

            conn.commit()

        return {
            "status": "success",
            "historical_articles_inserted": inserted,
            "skipped": skipped,
        }
    except Exception as exc:
        logger.error("Error seeding historical news: %s", exc)
        return {"error": str(exc)}


def get_live_catalysts(ticker: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return live news formatted specifically for FinBERT Market Catalysts."""
    articles = load_live_cache()
    if not articles:
        articles = fetch_live_news_rss()
        save_live_cache(articles)

    catalysts = []
    for a in articles:
        catalysts.append({
            "title": a["title"],
            "source": a["source"],
            "minutesOffset": a.get("minutes_offset", 30),
            "sentiment": a["sentiment"],
            "conf": a["confidence"],
            "sectors": a.get("sectors", "Market Wide"),
            "stocks": a.get("stocks", ["KSE100"]),
            "desc": a.get("summary", a["title"]),
            "url": a.get("url", ""),
            "time_ago": a.get("time_ago", "Recently"),
        })

    if ticker:
        ticker_up = ticker.upper()
        # Sort so that articles matching ticker or KSE100 come first
        catalysts.sort(key=lambda c: (
            0 if ticker_up in c["stocks"] else (1 if "KSE100" in c["stocks"] else 2)
        ))

    return catalysts


def _ticker_variants(ticker: str) -> set:
    """Match ENGRO / ENGROH style suffix variants used by the stock page."""
    t = (ticker or "").strip().upper()
    if not t:
        return set()
    return {t, t.rstrip("H") if t.endswith("H") and len(t) > 2 else t, t + "H"}


def get_live_news(limit: int = 15, source: Optional[str] = None, sector: Optional[str] = None, ticker: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return live news items filtered by limit, source, sector and (optionally) a single stock ticker."""
    articles = load_live_cache()
    if not articles or not any(a.get("image_url") or a.get("thumbnail_url") for a in articles[:5]):
        fresh = fetch_live_news_rss()
        if fresh:
            articles = fresh
            save_live_cache(articles)

    filtered = articles
    if source:
        src_clean = source.strip().lower()
        filtered = [a for a in filtered if src_clean in a["source"].lower()]

    if sector:
        sec_clean = sector.strip().lower()
        filtered = [a for a in filtered if sec_clean in a.get("sectors", "").lower()]

    if ticker:
        # Stock-specific view: keep ONLY articles that explicitly mention this ticker.
        # The generic "KSE100" market tag is intentionally NOT a match here.
        variants = _ticker_variants(ticker)
        filtered = [
            a for a in filtered
            if variants.intersection({str(x).upper() for x in a.get("stocks", [])})
        ]

    return filtered[:limit]