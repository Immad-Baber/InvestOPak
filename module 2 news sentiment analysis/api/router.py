"""Standalone FastAPI router for Module 2: News Intelligence & Sentiment Analysis.

Endpoints:
- POST /api/module2/sentiment/analyze
- GET  /api/module2/news/{ticker}
- GET  /api/module2/sentiment/{ticker}
- GET  /api/module2/events/{ticker}
- GET  /api/module2/health
"""

from __future__ import annotations

import re

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
from sentiment.aggregation import _to_utc_dt  # fast, cached ISO timestamp parser
from fastapi import APIRouter, HTTPException, Query

from config.settings import Module2Settings, get_settings
from data_sources.schema_mapper import CanonicalArticle
from entity_linking.relevance_classifier import RelevanceClassifier
from entity_linking.ticker_mapper import PSXTickerMapper
from events.event_classifier import FinancialEventClassifier
from explainability.evidence_extractor import EvidenceExtractor
from preprocessing.cleaning import ArticleCleaner, parse_timestamp_pkt
from sentiment.aggregation import SentimentAggregator
from sentiment.inference import SentimentInferenceEngine
from .schemas import (
    AnalyzeArticleRequest,
    AnalyzeArticleResponse,
    HealthResponse,
    TickerEventsResponse,
    TickerNewsResponse,
    TickerSentimentResponse,
)

router = APIRouter(prefix="/api/module2", tags=["Module 2 — News Intelligence & Sentiment"])


class Module2ServiceContainer:
    """Lazy-initialized runtime container for Module 2 API endpoints."""

    def __init__(
        self,
        settings: Optional[Module2Settings] = None,
        processed_jsonl_path: Optional[Path] = None,
        default_backend: str = "finbert",
    ) -> None:
        self.settings = settings or get_settings()
        self.processed_jsonl_path = processed_jsonl_path or (
            self.settings.processed_data_dir / "processed_articles.jsonl"
        )
        self.default_backend = default_backend
        self.cleaner = ArticleCleaner()
        self.ticker_mapper = PSXTickerMapper()
        self.relevance = RelevanceClassifier()
        self.events = FinancialEventClassifier()
        self.evidence = EvidenceExtractor()
        self.aggregator = SentimentAggregator(
            windows_days=self.settings.aggregation_windows_days,
            recency_half_life_days=self.settings.recency_half_life_days,
            relevance_weights=self.settings.relevance_weights,
        )
        self._finbert_engine = SentimentInferenceEngine(backend="finbert", settings=self.settings)
        self._lexicon_engine = SentimentInferenceEngine(backend="lexicon", settings=self.settings)
        self._records_cache: Optional[List[Dict[str, Any]]] = None
        self._cache_mtime: float = -1.0

    def get_engine(self, backend: str) -> SentimentInferenceEngine:
        if backend == "lexicon":
            return self._lexicon_engine
        return self._finbert_engine

    def load_processed_records(self) -> List[Dict[str, Any]]:
        if not self.processed_jsonl_path.exists():
            return []
        mtime = self.processed_jsonl_path.stat().st_mtime
        if self._records_cache is not None and mtime == self._cache_mtime:
            return self._records_cache
        records: List[Dict[str, Any]] = []
        with self.processed_jsonl_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        self._records_cache = records
        self._cache_mtime = mtime
        return records

    def latest_timestamp_and_version(self, records: List[Dict[str, Any]]) -> tuple[Optional[str], Optional[str]]:
        latest_ts = None
        model_ver = None
        for r in records:
            ts = r.get("publication_timestamp")
            if ts and (latest_ts is None or ts > latest_ts):
                latest_ts = ts
            if not model_ver and r.get("model_version"):
                model_ver = r["model_version"]
        return latest_ts, model_ver


_SERVICE: Optional[Module2ServiceContainer] = None


def get_service() -> Module2ServiceContainer:
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = Module2ServiceContainer()
    return _SERVICE


def set_service(container: Module2ServiceContainer) -> None:
    """Allow test suites to inject an isolated synthetic service container."""
    global _SERVICE
    _SERVICE = container


def _validate_ticker_or_404(svc: Module2ServiceContainer, raw_ticker: str):
    resolved = svc.ticker_mapper.resolve_ticker(raw_ticker)
    if not resolved:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown PSX ticker '{raw_ticker}'. Verify symbol against PSX company directory.",
        )
    entry = svc.ticker_mapper.get_entry(resolved)
    return resolved, entry


def _parse_as_of_or_400(as_of: Optional[str]) -> str:
    if not as_of:
        return datetime.now(timezone.utc).isoformat()
    parsed = parse_timestamp_pkt(as_of)
    if not parsed:
        raise HTTPException(status_code=400, detail=f"Invalid as_of timestamp: '{as_of}'. Use ISO-8601 format.")
    return parsed


@router.get("/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    svc = get_service()
    records = svc.load_processed_records()
    latest_ts, _ = svc.latest_timestamp_and_version(records)
    return HealthResponse(
        status="ok",
        module="module 2 news sentiment analysis",
        version="1.0.0",
        isolation_mode="strict_read_only_sources",
        finbert_loaded=svc._finbert_engine.finbert.is_loaded,
        finbert_device=svc._finbert_engine.finbert.device,
        finbert_model_version=svc._finbert_engine.finbert.model_version,
        finbert_load_error=svc._finbert_engine.finbert.load_error,
        processed_articles_count=len(records),
        known_psx_tickers_count=len(svc.ticker_mapper.entries),
        data_freshness_latest_timestamp=latest_ts,
    )


@router.post("/sentiment/analyze", response_model=AnalyzeArticleResponse)
def analyze_article(payload: AnalyzeArticleRequest) -> AnalyzeArticleResponse:
    svc = get_service()
    canonical = CanonicalArticle(
        article_id=payload.article_id or f"live_{int(datetime.now(timezone.utc).timestamp()*1000)}",
        headline=payload.headline,
        summary=payload.summary or "",
        body=payload.body or "",
        raw_published_at=payload.published_at,
        source=payload.source or "api_submission",
        url=payload.url or "",
        dataset_origin="api_live",
    )
    cleaned = svc.cleaner.clean(canonical)
    if not cleaned.is_valid:
        raise HTTPException(status_code=422, detail=f"Article rejected by preprocessing: {cleaned.invalid_reason}")

    engine = svc.get_engine(payload.use_model or svc.default_backend)
    try:
        pred = engine.predict_batch(
            [cleaned.analysis_text],
            languages=[cleaned.language],
            text_coverages=[cleaned.text_coverage],
        )[0]
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Sentiment model inference failed: {type(exc).__name__}: {exc}")

    link_res = svc.relevance.link_and_classify(
        headline=cleaned.clean_headline,
        body=cleaned.clean_body or cleaned.clean_summary,
    )
    comp_sents = engine.predict_company_sentiments(
        analysis_text=cleaned.analysis_text,
        article_pred=pred,
        companies=link_res.companies,
    )
    ev_res = svc.events.classify(cleaned.analysis_text)
    evid = svc.evidence.extract(
        article_id=cleaned.article_id,
        analysis_text=cleaned.analysis_text,
        original_url=cleaned.original_url,
        publication_timestamp=cleaned.publication_timestamp,
        source=cleaned.source,
        sentiment=pred.sentiment,
        companies=link_res.companies,
        events=ev_res.events,
    )

    return AnalyzeArticleResponse(
        article_id=cleaned.article_id,
        publication_timestamp=cleaned.publication_timestamp,
        source=cleaned.source,
        language=cleaned.language,
        language_confidence=cleaned.language_confidence,
        text_coverage=cleaned.text_coverage,
        scope=link_res.scope,
        sectors=link_res.sectors,
        companies=[c.to_dict() for c in link_res.companies],
        sentiment=pred.sentiment,
        sentiment_probabilities=pred.probabilities,
        sentiment_confidence=pred.confidence,
        company_sentiments=[cs.to_dict() for cs in comp_sents],
        event_types=ev_res.event_types,
        events=[e.to_dict() for e in ev_res.events],
        evidence=evid.to_dict(),
        model_name=pred.model_name,
        model_version=pred.model_version,
        inference_timestamp=pred.inference_timestamp,
        reliability_limitations=pred.reliability_limitations,
    )


@router.post("/sentiment/refresh")
def refresh_live_news(dry_run: bool = Query(False, description="Fetch and count only; write nothing")) -> Dict[str, Any]:
    """Fetch today's PSX news from RSS, score it with FinBERT, and refresh point-in-time features.

    Used for the live demo (and by schedulers). Reuses the already-loaded FinBERT engine so the
    model is not reloaded on every call. The JSONL cache reloads automatically afterwards because
    load_processed_records() watches the file's modification time.
    """
    from dataclasses import asdict

    from ingestion.fetch_daily_news import run_ingestion

    svc = get_service()
    report = run_ingestion(dry_run=dry_run, settings=svc.settings, sentiment_engine=svc.get_engine("finbert"))
    return asdict(report)


_SECTOR_STOPWORDS = {"companies", "company", "and", "the", "of", "sector"}


def _sector_tokens(name: str) -> frozenset:
    """'OIL & GAS EXPLORATION COMPANIES' -> {'oil', 'gas', 'exploration'} (case/wording-insensitive)."""
    return frozenset(w for w in re.split(r"[^a-z0-9]+", (name or "").lower()) if w and w not in _SECTOR_STOPWORDS)


def _sector_matches(target: frozenset, article_sector: str) -> bool:
    """Same sector if one name's words contain the other's (registry and articles name sectors differently)."""
    other = _sector_tokens(article_sector)
    return bool(target) and len(other) >= 2 and (target <= other or other <= target) or (bool(target) and other == target)


@router.get("/news/{ticker}", response_model=TickerNewsResponse)
def get_company_news(
    ticker: str,
    as_of: Optional[str] = Query(default=None, description="Point-in-time ISO-8601 upper bound"),
    include_duplicates: bool = Query(default=False, description="Include syndicated duplicate copies"),
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=20, ge=1, le=100),
    fallback: str = Query(default="none", pattern="^(none|sector|market)$",
                          description="If the company has no linked articles: 'sector' -> its sector's news "
                                      "(then market-wide), 'market' -> market-wide news, 'none' -> empty list"),
) -> TickerNewsResponse:
    svc = get_service()
    try:
        resolved, entry = _validate_ticker_or_404(svc, ticker)
    except HTTPException as exc:
        # Stocks outside the news registry still get market-wide news when a fallback is requested.
        if fallback == "none" or exc.status_code != 404:
            raise
        resolved, entry = ticker.strip().upper(), None
    as_of_iso = _parse_as_of_or_400(as_of)
    as_of_dt = pd.to_datetime(as_of_iso, utc=True)

    records = svc.load_processed_records()
    latest_ts, model_ver = svc.latest_timestamp_and_version(records)

    matched: List[Dict[str, Any]] = []
    for r in records:
        tickers = [t.upper() for t in (r.get("tickers") or [])]
        if resolved not in tickers:
            continue
        if not include_duplicates and not r.get("is_canonical_in_cluster", True):
            continue
        pub_dt = _to_utc_dt(r.get("publication_timestamp"))
        if pd.isna(pub_dt) or pub_dt > as_of_dt:
            continue
        matched.append(r)

    news_scope = "company"
    if not matched and fallback != "none":
        def visible(r: Dict[str, Any]) -> bool:
            if not include_duplicates and not r.get("is_canonical_in_cluster", True):
                return False
            pub = _to_utc_dt(r.get("publication_timestamp"))
            return not pd.isna(pub) and pub <= as_of_dt

        target = _sector_tokens(entry.sector if entry else "")
        if fallback == "sector" and target:
            matched = [r for r in records if r.get("scope") != "OTHER" and visible(r)
                       and any(_sector_matches(target, s) for s in (r.get("sectors") or []))]
            news_scope = "sector"
        if not matched:
            matched = [r for r in records if r.get("scope") == "MARKET_WIDE" and visible(r)]
            news_scope = "market"

    matched.sort(key=lambda x: str(x.get("publication_timestamp") or ""), reverse=True)
    start = (page - 1) * limit
    page_items = matched[start : start + limit]

    return TickerNewsResponse(
        ticker=resolved,
        company_name=entry.company_name if entry else resolved,
        sector=entry.sector if entry else "Unknown",
        as_of=as_of_iso,
        total_matching_articles=len(matched),
        page=page,
        limit=limit,
        model_version=model_ver,
        data_freshness_latest_timestamp=latest_ts,
        items=page_items,
        news_scope=news_scope,
    )


@router.get("/sentiment/{ticker}", response_model=TickerSentimentResponse)
def get_company_sentiment(
    ticker: str,
    as_of: Optional[str] = Query(default=None, description="Point-in-time ISO-8601 timestamp"),
) -> TickerSentimentResponse:
    svc = get_service()
    resolved, entry = _validate_ticker_or_404(svc, ticker)
    as_of_iso = _parse_as_of_or_400(as_of)

    records = svc.load_processed_records()
    latest_ts, model_ver = svc.latest_timestamp_and_version(records)
    agg = svc.aggregator.aggregate_for_ticker(records=records, ticker=resolved, as_of=as_of_iso)

    return TickerSentimentResponse(
        ticker=resolved,
        company_name=entry.company_name if entry else resolved,
        sector=entry.sector if entry else "Unknown",
        as_of=as_of_iso,
        model_version=model_ver,
        data_freshness_latest_timestamp=latest_ts,
        aggregation=agg.to_dict(),
    )


@router.get("/events/{ticker}", response_model=TickerEventsResponse)
def get_company_events(
    ticker: str,
    as_of: Optional[str] = Query(default=None, description="Point-in-time ISO-8601 timestamp"),
    event_type: Optional[str] = Query(default=None, description="Filter by specific event category"),
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=20, ge=1, le=100),
) -> TickerEventsResponse:
    svc = get_service()
    resolved, entry = _validate_ticker_or_404(svc, ticker)
    as_of_iso = _parse_as_of_or_400(as_of)
    as_of_dt = pd.to_datetime(as_of_iso, utc=True)

    records = svc.load_processed_records()
    ev_counter: Counter = Counter()
    items: List[Dict[str, Any]] = []

    for r in records:
        if resolved not in [t.upper() for t in (r.get("tickers") or [])]:
            continue
        if not r.get("is_canonical_in_cluster", True):
            continue
        pub_dt = _to_utc_dt(r.get("publication_timestamp"))
        if pd.isna(pub_dt) or pub_dt > as_of_dt:
            continue
        evs = r.get("event_types") or []
        if event_type and event_type.upper() not in [e.upper() for e in evs]:
            continue
        for e in evs:
            ev_counter[e] += 1
        items.append(
            {
                "article_id": r.get("article_id"),
                "publication_timestamp": r.get("publication_timestamp"),
                "source": r.get("source"),
                "headline": r.get("clean_headline"),
                "url": r.get("original_url"),
                "sentiment": r.get("sentiment"),
                "event_types": evs,
                "events": r.get("events", []),
            }
        )

    items.sort(key=lambda x: str(x.get("publication_timestamp") or ""), reverse=True)
    start = (page - 1) * limit
    return TickerEventsResponse(
        ticker=resolved,
        company_name=entry.company_name if entry else resolved,
        as_of=as_of_iso,
        total_event_articles=len(items),
        event_type_counts=dict(ev_counter.most_common()),
        page=page,
        limit=limit,
        items=items[start : start + limit],
    )
