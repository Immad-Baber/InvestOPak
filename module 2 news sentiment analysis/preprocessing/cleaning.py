"""Article cleaning, timestamp/URL normalization, text coverage tagging, and validity checks."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import pandas as pd

from data_sources.schema_mapper import CanonicalArticle
from .language_detection import detect_language
from .text_normalization import normalize_financial_text

PKT_TZ = timezone(timedelta(hours=5), name="PKT")

TRACKING_QUERY_PARAMS = frozenset(
    {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid", "gclid", "ref", "source"}
)

# Fixes smashed time patterns observed in Business Recorder data like "12 Oct, 202604:28pm"
SMASHED_YEAR_TIME_RE = re.compile(r"(\b\d{4})(\d{2}:\d{2}\s*(?:am|pm)?)", flags=re.IGNORECASE)

# Boilerplate headlines that are not genuine news headlines
BOILERPLATE_HEADLINE_RE = re.compile(
    # Last two alternatives: Mettis site navigation links that the scraper stored as "news".
    r"^(?:e-?paper\s*\||404\s+not\s+found|page\s+not\s+found|access\s+denied|subscribe\s+now|home\s*-\s*"
    r"|reach\s+your\s+target\s+audience|contact\s+our\s+editorial\s+board)",
    flags=re.IGNORECASE,
)


# Mettis Global pages were scraped with the title and first paragraph joined without a space:
# "Tasdeeq IPO: Real Moat, Rosy MathTasdeeq Information Services Limited, ...". The join shows
# up as a lowercase letter / ")" / digit directly followed by a capitalised word.
_GLUED_JOIN_RE = re.compile(r"(?<=[a-z0-9)?!])(?=[A-Z][a-z])")


def split_glued_headline(headline: str, min_head: int = 15, min_tail: int = 40) -> Tuple[str, str]:
    """Split a Mettis "TitleFirst paragraph..." string into (title, paragraph).

    Only splits when the title part is >= min_head chars and the remainder is >= min_tail
    chars, so normal words such as "YouTube" or "iPhone" inside a short title are untouched.
    """
    for m in _GLUED_JOIN_RE.finditer(headline or ""):
        head, tail = headline[: m.start()].strip(), headline[m.start():].strip()
        if len(head) >= min_head and len(tail) >= min_tail:
            return head, tail
    return headline, ""


def normalize_url(url: str) -> str:
    """Canonicalize URLs by removing tracking params, fragments, and trailing slashes."""
    if not url or not url.strip():
        return ""
    raw = url.strip()
    try:
        parsed = urlparse(raw)
        scheme = (parsed.scheme or "https").lower()
        netloc = parsed.netloc.lower()
        if netloc.startswith("www."):
            netloc = netloc[4:]
        path = re.sub(r"/+", "/", parsed.path).rstrip("/")
        filtered_q = [
            (k, v) for k, v in parse_qsl(parsed.query, keep_blank_values=False)
            if k.lower() not in TRACKING_QUERY_PARAMS
        ]
        query = urlencode(sorted(filtered_q))
        return urlunparse((scheme, netloc, path, "", query, ""))
    except Exception:
        return raw.lower().rstrip("/")


def parse_timestamp_pkt(raw_ts: Optional[str]) -> Optional[str]:
    """Parse heterogeneous publication timestamps into ISO-8601 timezone-aware PKT (+05:00).

    Returns None when timestamp is missing or unparseable (never fabricates dates).
    """
    if not raw_ts or not str(raw_ts).strip():
        return None
    s = str(raw_ts).strip()
    s = SMASHED_YEAR_TIME_RE.sub(r"\1 \2", s)

    # Pure YYYY-MM-DD date string -> midnight PKT (explicitly aware)
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        try:
            dt = datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=PKT_TZ)
            return dt.isoformat()
        except ValueError:
            return None

    try:
        ts = pd.to_datetime(s, errors="coerce")
        if pd.isna(ts):
            return None
        dt = ts.to_pydatetime()
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=PKT_TZ)
        else:
            dt = dt.astimezone(PKT_TZ)
        # Guard against obviously corrupt years (e.g. 1900 or 2099)
        if dt.year < 1995 or dt.year > 2030:
            return None
        return dt.isoformat()
    except Exception:
        return None


@dataclass
class CleanedArticle:
    """Cleaned, normalized article preserving original text alongside cleaned fields."""

    article_id: str
    dataset_origin: str
    source: str
    original_url: str
    canonical_url: str
    raw_published_at: Optional[str]
    publication_timestamp: Optional[str]  # ISO-8601 with +05:00 or None
    publication_date: Optional[str]       # YYYY-MM-DD or None
    timestamp_precision: str              # "DATETIME", "DATE_ONLY", or "MISSING"

    original_headline: str
    original_summary: str
    original_body: str

    clean_headline: str
    clean_summary: str
    clean_body: str
    analysis_text: str                    # Text fed to NLP models
    text_coverage: str                    # "FULL_TEXT", "HEADLINE_AND_SUMMARY", "HEADLINE_ONLY"
    char_length: int
    word_count: int

    language: str
    language_confidence: float

    is_valid: bool
    invalid_reason: Optional[str] = None

    # Dedup fields filled by ArticleDeduplicator
    is_exact_duplicate: bool = False
    is_near_duplicate: bool = False
    syndication_cluster_id: Optional[str] = None
    is_canonical_in_cluster: bool = True

    # Carry-over provenance metadata (read-only)
    existing_tickers: List[str] = field(default_factory=list)
    existing_companies: List[str] = field(default_factory=list)
    existing_sector: Optional[str] = None
    existing_unverified_sentiment: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ArticleCleaner:
    """Reusable preprocessing cleaner for PSX financial news."""

    def __init__(self, min_char_length: int = 12, min_word_count: int = 3) -> None:
        self.min_char_length = min_char_length
        self.min_word_count = min_word_count

    def clean(self, article: CanonicalArticle) -> CleanedArticle:
        clean_hl = normalize_financial_text(article.headline)
        clean_sum = normalize_financial_text(article.summary)
        clean_body = normalize_financial_text(article.body)

        if "mettis" in (article.source or "").lower():
            clean_hl, glued_tail = split_glued_headline(clean_hl)
            if glued_tail and glued_tail.lower() not in (clean_sum or "").lower():
                # The cut-off paragraph is real article text: keep it as (the start of) the summary.
                clean_sum = f"{glued_tail} {clean_sum}".strip()

        # Handle boilerplate headlines like "E-Paper| October 14, 2026" when body/summary has actual story
        if BOILERPLATE_HEADLINE_RE.match(clean_hl) and (clean_summary_or_body := (clean_sum or clean_body)):
            # Extract first sentence of summary/body as usable headline while preserving original_headline
            first_sent = re.split(r"(?<=[.!?])\s+", clean_summary_or_body, maxsplit=1)[0][:180].strip()
            if len(first_sent) >= 20:
                clean_hl = first_sent

        # Remove duplicated summary if identical to headline
        if clean_sum and clean_hl and clean_sum.lower() == clean_hl.lower():
            clean_sum = ""
        if clean_body and clean_hl and clean_body.lower() == clean_hl.lower():
            clean_body = ""

        # Classify text coverage explicitly
        if len(clean_body) >= 60:
            text_coverage = "FULL_TEXT"
            parts = [clean_hl]
            if clean_sum and clean_sum.lower() not in clean_body.lower()[:300]:
                parts.append(clean_sum)
            parts.append(clean_body)
            analysis_text = ". ".join(p for p in parts if p).strip()
        elif len(clean_sum) >= 30:
            text_coverage = "HEADLINE_AND_SUMMARY"
            analysis_text = f"{clean_hl}. {clean_sum}".strip(". ").strip()
        else:
            text_coverage = "HEADLINE_ONLY"
            analysis_text = clean_hl

        char_len = len(analysis_text)
        word_cnt = len(analysis_text.split())

        # Timestamp parsing & precision tracking
        pub_iso = parse_timestamp_pkt(article.raw_published_at)
        if pub_iso is None:
            ts_precision = "MISSING"
            pub_date = None
        elif article.raw_published_at and re.fullmatch(r"\d{4}-\d{2}-\d{2}", str(article.raw_published_at).strip()):
            ts_precision = "DATE_ONLY"
            pub_date = pub_iso[:10]
        else:
            ts_precision = "DATETIME"
            pub_date = pub_iso[:10]

        # Language detection
        lang_res = detect_language(analysis_text)

        # Validity checks
        is_valid = True
        invalid_reason: Optional[str] = None
        if not analysis_text or char_len < self.min_char_length:
            is_valid = False
            invalid_reason = f"text_too_short(<{self.min_char_length}_chars)"
        elif word_cnt < self.min_word_count:
            is_valid = False
            invalid_reason = f"too_few_words(<{self.min_word_count}_words)"
        elif BOILERPLATE_HEADLINE_RE.match(analysis_text):
            is_valid = False
            invalid_reason = "boilerplate_or_error_page"

        return CleanedArticle(
            article_id=article.article_id,
            dataset_origin=article.dataset_origin,
            source=normalize_financial_text(article.source) or "Unknown",
            original_url=article.url,
            canonical_url=normalize_url(article.url),
            raw_published_at=article.raw_published_at,
            publication_timestamp=pub_iso,
            publication_date=pub_date,
            timestamp_precision=ts_precision,
            original_headline=article.headline,
            original_summary=article.summary,
            original_body=article.body,
            clean_headline=clean_hl,
            clean_summary=clean_sum,
            clean_body=clean_body,
            analysis_text=analysis_text,
            text_coverage=text_coverage,
            char_length=char_len,
            word_count=word_cnt,
            language=lang_res.language,
            language_confidence=lang_res.confidence,
            is_valid=is_valid,
            invalid_reason=invalid_reason,
            existing_tickers=list(article.existing_tickers),
            existing_companies=list(article.existing_companies),
            existing_sector=article.existing_sector,
            existing_unverified_sentiment=article.existing_sentiment_label,
        )

    def clean_batch(self, articles: List[CanonicalArticle]) -> List[CleanedArticle]:
        return [self.clean(a) for a in articles]
