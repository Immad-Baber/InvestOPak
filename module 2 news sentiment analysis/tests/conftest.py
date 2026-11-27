"""Shared pytest configuration & synthetic-only fixtures for Module 2 tests."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

MODULE_ROOT = Path(__file__).resolve().parent.parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))


@pytest.fixture
def synthetic_processed_jsonl(tmp_path: Path) -> Path:
    """Create a synthetic processed_articles.jsonl strictly inside pytest tmp_path."""
    records = [
        {
            "article_id": "syn_001",
            "publication_timestamp": "2026-10-10T10:00:00+05:00",
            "publication_date": "2026-10-10",
            "source": "Synthetic Business Times",
            "original_url": "https://example.com/ogdc-profit-jump",
            "canonical_url": "https://example.com/ogdc-profit-jump",
            "language": "en",
            "clean_headline": "OGDC net profit surges 24% YoY, declares Rs 3.50 interim dividend",
            "text_coverage": "FULL_TEXT",
            "syndication_cluster_id": "cluster_syn_1",
            "is_canonical_in_cluster": True,
            "scope": "COMPANY_SPECIFIC",
            "sectors": ["Oil & Gas Exploration Companies"],
            "companies": [{"ticker": "OGDC", "company_name": "Oil & Gas Development Company Limited", "sector": "Oil & Gas Exploration Companies", "relevance": "PRIMARY", "confidence": 0.96}],
            "tickers": ["OGDC"],
            "sentiment": "POSITIVE",
            "sentiment_probabilities": {"POSITIVE": 0.88, "NEGATIVE": 0.04, "NEUTRAL": 0.08},
            "sentiment_confidence": 0.88,
            "company_sentiments": [
                {
                    "ticker": "OGDC",
                    "sentiment": "POSITIVE",
                    "probabilities": {"POSITIVE": 0.88, "NEGATIVE": 0.04, "NEUTRAL": 0.08},
                    "confidence": 0.88,
                    "relevance": "PRIMARY",
                    "context_excerpt": "OGDC net profit surges 24% YoY, declares Rs 3.50 interim dividend",
                }
            ],
            "event_types": ["PROFIT_INCREASE", "DIVIDEND_ANNOUNCEMENT", "EARNINGS_ANNOUNCEMENT"],
            "events": [{"event_type": "PROFIT_INCREASE", "confidence": 0.92, "rule_name": "profit_up", "matched_phrase": "profit surges"}],
            "model_version": "finbert_prosusai_v1",
        },
        {
            "article_id": "syn_002_dup",
            "publication_timestamp": "2026-10-10T11:30:00+05:00",
            "publication_date": "2026-10-10",
            "source": "Synthetic Wire Copy",
            "original_url": "https://wire.example.com/ogdc-profit-jump-copy",
            "canonical_url": "https://wire.example.com/ogdc-profit-jump-copy",
            "language": "en",
            "clean_headline": "OGDC net profit surges 24% YoY, declares Rs 3.50 interim dividend",
            "text_coverage": "HEADLINE_ONLY",
            "syndication_cluster_id": "cluster_syn_1",  # Same cluster as syn_001!
            "is_canonical_in_cluster": False,
            "scope": "COMPANY_SPECIFIC",
            "sectors": ["Oil & Gas Exploration Companies"],
            "companies": [{"ticker": "OGDC", "relevance": "PRIMARY", "confidence": 0.95}],
            "tickers": ["OGDC"],
            "sentiment": "POSITIVE",
            "sentiment_probabilities": {"POSITIVE": 0.85, "NEGATIVE": 0.05, "NEUTRAL": 0.10},
            "sentiment_confidence": 0.85,
            "company_sentiments": [
                {
                    "ticker": "OGDC",
                    "sentiment": "POSITIVE",
                    "probabilities": {"POSITIVE": 0.85, "NEGATIVE": 0.05, "NEUTRAL": 0.10},
                    "confidence": 0.85,
                    "relevance": "PRIMARY",
                    "context_excerpt": "OGDC net profit surges 24% YoY",
                }
            ],
            "event_types": ["PROFIT_INCREASE", "DIVIDEND_ANNOUNCEMENT"],
            "events": [],
            "model_version": "finbert_prosusai_v1",
        },
        {
            "article_id": "syn_003_risk",
            "publication_timestamp": "2026-10-12T09:00:00+05:00",
            "publication_date": "2026-10-12",
            "source": "Synthetic Business Times",
            "original_url": "https://example.com/ogdc-circular-debt",
            "canonical_url": "https://example.com/ogdc-circular-debt",
            "language": "en",
            "clean_headline": "Circular debt buildup weighs on OGDC receivables and liquidity",
            "text_coverage": "HEADLINE_ONLY",
            "syndication_cluster_id": "cluster_syn_2",
            "is_canonical_in_cluster": True,
            "scope": "COMPANY_SPECIFIC",
            "sectors": ["Oil & Gas Exploration Companies"],
            "companies": [{"ticker": "OGDC", "relevance": "PRIMARY", "confidence": 0.94}],
            "tickers": ["OGDC"],
            "sentiment": "NEGATIVE",
            "sentiment_probabilities": {"POSITIVE": 0.05, "NEGATIVE": 0.86, "NEUTRAL": 0.09},
            "sentiment_confidence": 0.86,
            "company_sentiments": [
                {
                    "ticker": "OGDC",
                    "sentiment": "NEGATIVE",
                    "probabilities": {"POSITIVE": 0.05, "NEGATIVE": 0.86, "NEUTRAL": 0.09},
                    "confidence": 0.86,
                    "relevance": "PRIMARY",
                    "context_excerpt": "Circular debt buildup weighs on OGDC receivables",
                }
            ],
            "event_types": ["DEBT_FINANCING"],
            "events": [{"event_type": "DEBT_FINANCING", "confidence": 0.87, "rule_name": "financing", "matched_phrase": "Circular debt"}],
            "model_version": "finbert_prosusai_v1",
        },
        {
            "article_id": "syn_004_future",
            "publication_timestamp": "2026-10-20T14:00:00+05:00",  # Future relative to 2026-10-15!
            "publication_date": "2026-10-20",
            "source": "Synthetic Future Wire",
            "original_url": "https://example.com/ogdc-future",
            "canonical_url": "https://example.com/ogdc-future",
            "language": "en",
            "clean_headline": "OGDC announces major gas discovery in Sindh",
            "text_coverage": "HEADLINE_ONLY",
            "syndication_cluster_id": "cluster_syn_3",
            "is_canonical_in_cluster": True,
            "scope": "COMPANY_SPECIFIC",
            "sectors": ["Oil & Gas Exploration Companies"],
            "companies": [{"ticker": "OGDC", "relevance": "PRIMARY", "confidence": 0.96}],
            "tickers": ["OGDC"],
            "sentiment": "POSITIVE",
            "sentiment_probabilities": {"POSITIVE": 0.92, "NEGATIVE": 0.02, "NEUTRAL": 0.06},
            "sentiment_confidence": 0.92,
            "company_sentiments": [
                {
                    "ticker": "OGDC",
                    "sentiment": "POSITIVE",
                    "probabilities": {"POSITIVE": 0.92, "NEGATIVE": 0.02, "NEUTRAL": 0.06},
                    "confidence": 0.92,
                    "relevance": "PRIMARY",
                    "context_excerpt": "OGDC announces major gas discovery",
                }
            ],
            "event_types": ["CONTRACT_PROJECT"],
            "events": [],
            "model_version": "finbert_prosusai_v1",
        },
        {
            "article_id": "syn_005_missing_ts",
            "publication_timestamp": None,
            "publication_date": None,
            "source": "Synthetic Undated",
            "original_url": "https://example.com/ogdc-undated",
            "canonical_url": "https://example.com/ogdc-undated",
            "language": "en",
            "clean_headline": "OGDC routine notice without timestamp",
            "text_coverage": "HEADLINE_ONLY",
            "syndication_cluster_id": "cluster_syn_4",
            "is_canonical_in_cluster": True,
            "scope": "COMPANY_SPECIFIC",
            "sectors": ["Oil & Gas Exploration Companies"],
            "companies": [{"ticker": "OGDC", "relevance": "PRIMARY", "confidence": 0.90}],
            "tickers": ["OGDC"],
            "sentiment": "NEUTRAL",
            "sentiment_probabilities": {"POSITIVE": 0.10, "NEGATIVE": 0.10, "NEUTRAL": 0.80},
            "sentiment_confidence": 0.80,
            "company_sentiments": [],
            "event_types": ["OTHER_UNKNOWN"],
            "events": [],
            "model_version": "finbert_prosusai_v1",
        },
    ]
    path = tmp_path / "synthetic_processed_articles.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    return path
