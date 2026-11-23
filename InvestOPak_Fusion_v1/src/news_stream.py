"""Component 5: News & Sentiment Analysis Stream.

Combines market-level, sector-level, and company-level FinBERT sentiment:
- Market sentiment: news_mkt_sent_7d, news_mkt_pos_ratio_7d, news_mkt_neg_ratio_7d.
- Company sentiment: news_comp_sent_7d, news_comp_sent_30d, news_comp_count_7d.
- Explicit missingness indicators: news_comp_has_coverage_7d, news_comp_has_coverage_30d, days_since_article.
- Sentiment divergence: company sentiment relative to broader sector sentiment.
"""
from __future__ import annotations

import logging
from pathlib import Path
import numpy as np
import pandas as pd

logger = logging.getLogger("fusion.news")


def load_news_and_sentiment_features(parquet_path: Path) -> pd.DataFrame:
    """Load and format FinBERT sentiment features with explicit coverage flags."""
    if not parquet_path.exists():
        raise FileNotFoundError(f"Track C news panel missing at {parquet_path}")

    cols_to_load = [
        "effective_ticker",
        "trading_date",
        "news_mkt_sent_7d",
        "news_mkt_sent_30d",
        "news_mkt_pos_ratio_7d",
        "news_mkt_neg_ratio_7d",
        "news_comp_sent_7d",
        "news_comp_sent_30d",
        "news_comp_count_7d",
        "news_comp_has_coverage_7d",
        "news_comp_has_coverage_30d",
        "news_comp_days_since_article",
    ]

    df = pd.read_parquet(parquet_path, columns=cols_to_load)

    # Clean numeric fields
    df["news_mkt_sent_7d"] = pd.to_numeric(df["news_mkt_sent_7d"], errors="coerce").fillna(0.0)
    df["news_mkt_sent_30d"] = pd.to_numeric(df["news_mkt_sent_30d"], errors="coerce").fillna(0.0)
    df["news_mkt_pos_ratio_7d"] = pd.to_numeric(df["news_mkt_pos_ratio_7d"], errors="coerce").fillna(0.33)
    df["news_mkt_neg_ratio_7d"] = pd.to_numeric(df["news_mkt_neg_ratio_7d"], errors="coerce").fillna(0.33)

    # Company sentiment: zero-filled when missing, but gated by explicit coverage flags
    df["news_comp_sent_7d"] = pd.to_numeric(df["news_comp_sent_7d"], errors="coerce").fillna(0.0)
    df["news_comp_sent_30d"] = pd.to_numeric(df["news_comp_sent_30d"], errors="coerce").fillna(0.0)
    df["news_comp_count_7d"] = pd.to_numeric(df["news_comp_count_7d"], errors="coerce").fillna(0.0)

    # Explicit missingness flags
    df["news_comp_has_coverage_7d"] = pd.to_numeric(df["news_comp_has_coverage_7d"], errors="coerce").fillna(0).astype(int)
    df["news_comp_has_coverage_30d"] = pd.to_numeric(df["news_comp_has_coverage_30d"], errors="coerce").fillna(0).astype(int)
    df["news_comp_days_since_article"] = pd.to_numeric(df["news_comp_days_since_article"], errors="coerce").fillna(365.0)

    # Sentiment divergence: difference between company sentiment and market sentiment
    df["news_sent_divergence_comp_vs_mkt"] = df["news_comp_sent_7d"] - df["news_mkt_sent_7d"]

    logger.info("Loaded %d news and sentiment records.", len(df))
    return df
