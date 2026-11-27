"""Schema mapper converting heterogeneous PSX news datasets to one canonical record format.

Handles all observed schemas across the repository without mutating source files:
- master_news_corpus_complete.csv: news_id, source, published_at, headline, summary, url, tickers, companies, ...
- news_articles_clean.csv: article_id, headline, summary, article_text, publisher, url, published_at
- financial_news.csv / financial_news_historical_2002_2026.csv: headline, summary, published_at, publisher, url, symbols_mentioned, article_text
- live_news_cache.json: source, category, title, link/url, published/date, summary
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd


@dataclass
class CanonicalArticle:
    """Unified, source-agnostic representation of a news article."""

    article_id: str
    headline: str
    summary: str
    body: str
    raw_published_at: Optional[str]
    source: str
    url: str
    dataset_origin: str
    raw_language: Optional[str] = None
    existing_tickers: List[str] = field(default_factory=list)
    existing_companies: List[str] = field(default_factory=list)
    existing_sector: Optional[str] = None
    existing_sentiment_label: Optional[str] = None
    existing_sentiment_is_verified: bool = False  # Strictly False unless human-audited

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _clean_str(val: Any) -> str:
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return ""
    s = str(val).strip()
    if s.lower() in ("nan", "none", "null", "n/a"):
        return ""
    return s


def _split_list_field(val: Any) -> List[str]:
    s = _clean_str(val)
    if not s or s.upper() in ("MARKET_WIDE", "NONE", "N/A", "UNKNOWN"):
        return []
    parts = re.split(r"[,|;]+", s)
    return [p.strip() for p in parts if p.strip() and p.strip().upper() != "MARKET_WIDE"]


def _generate_stable_id(origin: str, url: str, headline: str, published_at: str) -> str:
    basis = f"{url}|{headline}|{published_at}" if url else f"{origin}|{headline}|{published_at}"
    digest = hashlib.sha256(basis.encode("utf-8", errors="ignore")).hexdigest()[:16]
    prefix = re.sub(r"[^a-z0-9]+", "_", origin.lower()).strip("_")[:20] or "news"
    return f"{prefix}_{digest}"


class SchemaMapper:
    """Maps rows from diverse tabular/JSON news datasets into CanonicalArticle records."""

    HEADLINE_KEYS = ("headline", "title", "news_headline")
    SUMMARY_KEYS = ("summary", "description", "snippet", "abstract")
    BODY_KEYS = ("article_text", "body", "content", "full_text", "text")
    DATE_KEYS = ("published_at", "published", "pub_date", "date", "timestamp", "created_at")
    SOURCE_KEYS = ("source", "publisher", "outlet", "media_source")
    URL_KEYS = ("url", "link", "article_url")
    ID_KEYS = ("news_id", "article_id", "id")
    TICKER_KEYS = ("tickers", "symbols_mentioned", "ticker", "symbol", "symbols")
    COMPANY_KEYS = ("companies", "company_name", "company")
    SECTOR_KEYS = ("primary_sector", "relevant_sector_or_market", "sector", "category")
    SENTIMENT_KEYS = ("sentiment_label", "sentiment")
    LANG_KEYS = ("language", "lang")

    @classmethod
    def _first_present(cls, row: Dict[str, Any], keys: tuple) -> str:
        lower_map = {str(k).lower(): v for k, v in row.items()}
        for k in keys:
            if k in lower_map:
                v = _clean_str(lower_map[k])
                if v:
                    return v
        return ""

    @classmethod
    def map_record(cls, row: Dict[str, Any], dataset_origin: str) -> CanonicalArticle:
        headline = cls._first_present(row, cls.HEADLINE_KEYS)
        summary = cls._first_present(row, cls.SUMMARY_KEYS)
        body = cls._first_present(row, cls.BODY_KEYS)
        raw_pub = cls._first_present(row, cls.DATE_KEYS) or None
        source = cls._first_present(row, cls.SOURCE_KEYS) or dataset_origin
        url = cls._first_present(row, cls.URL_KEYS)
        raw_id = cls._first_present(row, cls.ID_KEYS)
        article_id = (
            f"{dataset_origin}:{raw_id}"
            if raw_id and raw_id.isdigit()
            else (raw_id or _generate_stable_id(dataset_origin, url, headline, raw_pub or ""))
        )

        # Avoid treating placeholder ellipsis as real summary
        if summary in ("...", "…"):
            summary = ""

        # If summary is an exact copy of headline and body is absent, keep summary="" so
        # downstream clearly classifies text_coverage as HEADLINE_ONLY rather than overclaiming body text.
        if summary and headline and summary.strip().lower() == headline.strip().lower():
            summary = ""

        existing_tickers = _split_list_field(cls._first_present(row, cls.TICKER_KEYS))
        existing_companies = _split_list_field(cls._first_present(row, cls.COMPANY_KEYS))
        existing_sector = cls._first_present(row, cls.SECTOR_KEYS) or None
        existing_sentiment = cls._first_present(row, cls.SENTIMENT_KEYS) or None
        raw_lang = cls._first_present(row, cls.LANG_KEYS) or None

        return CanonicalArticle(
            article_id=article_id,
            headline=headline,
            summary=summary,
            body=body,
            raw_published_at=raw_pub,
            source=source,
            url=url,
            dataset_origin=dataset_origin,
            raw_language=raw_lang,
            existing_tickers=existing_tickers,
            existing_companies=existing_companies,
            existing_sector=existing_sector,
            existing_sentiment_label=existing_sentiment,
            existing_sentiment_is_verified=False,
        )

    @classmethod
    def map_dataframe(cls, df: pd.DataFrame, dataset_origin: str) -> List[CanonicalArticle]:
        records = df.to_dict(orient="records")
        return [cls.map_record(r, dataset_origin=dataset_origin) for r in records]
