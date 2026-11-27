"""Pydantic v2 request & response schemas for the standalone Module 2 FastAPI service."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field, field_validator


class AnalyzeArticleRequest(BaseModel):
    headline: str = Field(..., min_length=3, max_length=1000, description="News article headline")
    body: Optional[str] = Field(default="", max_length=50000, description="Optional full article body")
    summary: Optional[str] = Field(default="", max_length=5000, description="Optional article summary")
    source: Optional[str] = Field(default="api_submission", max_length=200)
    url: Optional[str] = Field(default="", max_length=2000)
    published_at: Optional[str] = Field(default=None, description="ISO-8601 publication timestamp")
    article_id: Optional[str] = Field(default=None, max_length=200)
    use_model: Optional[str] = Field(
        default="finbert",
        description="Sentiment backend: 'finbert' (default) or 'lexicon'",
    )

    @field_validator("headline")
    @classmethod
    def headline_not_blank(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("headline must not be blank")
        return v.strip()

    @field_validator("use_model")
    @classmethod
    def validate_model(cls, v: Optional[str]) -> str:
        val = (v or "finbert").strip().lower()
        if val not in ("finbert", "lexicon", "multilingual"):
            raise ValueError("use_model must be one of: 'finbert', 'lexicon', 'multilingual'")
        return val


class SentimentProbabilities(BaseModel):
    POSITIVE: float = Field(..., ge=0.0, le=1.0)
    NEGATIVE: float = Field(..., ge=0.0, le=1.0)
    NEUTRAL: float = Field(..., ge=0.0, le=1.0)


class CompanyLinkItem(BaseModel):
    ticker: str
    company_name: str
    sector: str
    relevance: str
    confidence: float
    match_type: str
    matched_text: str
    in_headline: bool
    mention_count: int


class CompanySentimentItem(BaseModel):
    ticker: str
    company_name: str
    sector: str
    relevance: str
    sentiment: str
    probabilities: SentimentProbabilities
    confidence: float
    is_company_specific_window: bool
    is_uncertain: bool
    context_excerpt: str
    notes: List[str] = Field(default_factory=list)


class AnalyzeArticleResponse(BaseModel):
    article_id: str
    publication_timestamp: Optional[str]
    source: str
    language: str
    language_confidence: float
    text_coverage: str
    scope: str
    sectors: List[str]
    companies: List[CompanyLinkItem]
    sentiment: str
    sentiment_probabilities: SentimentProbabilities
    sentiment_confidence: float
    company_sentiments: List[CompanySentimentItem]
    event_types: List[str]
    events: List[Dict[str, Any]]
    evidence: Dict[str, Any]
    model_name: str
    model_version: str
    inference_timestamp: str
    reliability_limitations: List[str]


class TickerNewsResponse(BaseModel):
    ticker: str
    company_name: str
    sector: str
    as_of: str
    total_matching_articles: int
    page: int
    limit: int
    model_version: Optional[str]
    data_freshness_latest_timestamp: Optional[str]
    items: List[Dict[str, Any]]
    # "company" = articles naming this company; "sector" / "market" = fallback used because the
    # company itself has no linked articles (most small PSX companies are rarely in the news).
    news_scope: str = "company"


class TickerSentimentResponse(BaseModel):
    ticker: str
    company_name: str
    sector: str
    as_of: str
    model_version: Optional[str]
    data_freshness_latest_timestamp: Optional[str]
    aggregation: Dict[str, Any]


class TickerEventsResponse(BaseModel):
    ticker: str
    company_name: str
    as_of: str
    total_event_articles: int
    event_type_counts: Dict[str, int]
    page: int
    limit: int
    items: List[Dict[str, Any]]


class HealthResponse(BaseModel):
    status: str
    module: str
    version: str
    isolation_mode: str
    finbert_loaded: bool
    finbert_device: str
    finbert_model_version: str
    finbert_load_error: Optional[str]
    processed_articles_count: int
    known_psx_tickers_count: int
    data_freshness_latest_timestamp: Optional[str]
