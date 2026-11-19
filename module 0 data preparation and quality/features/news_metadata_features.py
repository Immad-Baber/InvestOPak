"""Category D — Clean News Metadata Feature Preparation (Section 11).

STRICT RULE: Generates metadata features ONLY (NO new sentiment predictions in Module 0!).
Features produced per `(date)` (market-wide) and per `(ticker, date)` (where validated
ticker links exist from read-only Module 2 or raw metadata):
- daily_news_count (canonical deduplicated clusters only)
- rolling_7d_news_count & rolling_30d_news_count
- source_diversity_7d (distinct news outlets in last 7 days)
- headline_only_ratio_7d
- days_since_last_news
- validated_event_count_7d (if read-only Module 2 event output exists)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd


def extract_news_metadata_features(
    cleaned_news: pd.DataFrame,
    module2_processed_parquet: Optional[Path] = None,
    utc_offset: str = "+05:00",
    market_close_pkt: str = "15:30:00",
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Build market-level and company-level daily news metadata features (ZERO sentiment inference)."""
    if cleaned_news.empty:
        return pd.DataFrame(), pd.DataFrame(), {"market_daily_rows": 0, "company_daily_rows": 0}

    # Strictly use canonical deduplicated, PIT-eligible news only
    canon = cleaned_news[(cleaned_news["is_canonical_in_cluster"] == True) & (cleaned_news["is_pit_eligible"] == True)].copy()
    if canon.empty:
        return pd.DataFrame(), pd.DataFrame(), {"market_daily_rows": 0, "company_daily_rows": 0}

    canon["pub_date_dt"] = pd.to_datetime(canon["publication_date"])
    canon["is_headline_only"] = (canon["text_coverage"] == "HEADLINE_ONLY").astype(float)

    # 1. Market-wide daily news metadata features
    mkt_daily = (
        canon.groupby("pub_date_dt", as_index=False)
        .agg(
            daily_news_count=("article_id", "count"),
            daily_unique_sources=("source", "nunique"),
            daily_headline_only_ratio=("is_headline_only", "mean"),
        )
        .sort_values("pub_date_dt")
        .reset_index(drop=True)
    )
    # Causal rolling 7-calendar-day and 30-calendar-day metadata counts
    mkt_idx = mkt_daily.set_index("pub_date_dt")
    mkt_daily["rolling_7d_news_count"] = mkt_idx["daily_news_count"].rolling("7D", min_periods=1).sum().to_numpy()
    mkt_daily["rolling_30d_news_count"] = mkt_idx["daily_news_count"].rolling("30D", min_periods=1).sum().to_numpy()
    mkt_daily["rolling_7d_headline_only_ratio"] = mkt_idx["daily_headline_only_ratio"].rolling("7D", min_periods=1).mean().round(4).to_numpy()
    mkt_daily["trading_date"] = mkt_daily["pub_date_dt"].dt.strftime("%Y-%m-%d")
    mkt_daily["available_from_timestamp"] = mkt_daily["trading_date"] + f"T{market_close_pkt}{utc_offset}"
    mkt_daily = mkt_daily.drop(columns=["pub_date_dt"])

    # 2. Company-level news metadata features (read-only join with existing Module 2 ticker/event links if present)
    comp_daily = pd.DataFrame()
    if module2_processed_parquet and module2_processed_parquet.exists():
        m2 = pd.read_parquet(module2_processed_parquet)
        if not m2.empty and "tickers_pipe" in m2.columns:
            m2_valid = m2[
                (m2["is_canonical_in_cluster"] == True)
                & (m2["publication_date"].notna())
                & (m2["tickers_pipe"].fillna("").str.strip() != "")
            ].copy()
            if not m2_valid.empty:
                m2_valid["ticker_list"] = m2_valid["tickers_pipe"].str.split("|")
                m2_valid["has_specific_event"] = (
                    ~m2_valid["event_types_pipe"].fillna("OTHER_UNKNOWN").isin(["OTHER_UNKNOWN", ""])
                ).astype(int)
                m2_valid["is_headline_only"] = (m2_valid["text_coverage"] == "HEADLINE_ONLY").astype(float)
                exp = m2_valid.explode("ticker_list").rename(columns={"ticker_list": "canonical_ticker"})
                exp["canonical_ticker"] = exp["canonical_ticker"].str.strip().str.upper()
                exp["pub_date_dt"] = pd.to_datetime(exp["publication_date"])

                rows = []
                for sym, g in exp.groupby("canonical_ticker", sort=True):
                    gd = (
                        g.groupby("pub_date_dt", as_index=False)
                        .agg(
                            company_daily_news_count=("article_id", "count"),
                            company_daily_sources=("source", "nunique"),
                            company_daily_event_count=("has_specific_event", "sum"),
                            company_headline_only_ratio=("is_headline_only", "mean"),
                        )
                        .sort_values("pub_date_dt")
                        .reset_index(drop=True)
                    )
                    g_idx = gd.set_index("pub_date_dt")
                    gd["company_news_count_7d"] = g_idx["company_daily_news_count"].rolling("7D", min_periods=1).sum().to_numpy()
                    gd["company_news_count_30d"] = g_idx["company_daily_news_count"].rolling("30D", min_periods=1).sum().to_numpy()
                    gd["company_event_count_7d"] = g_idx["company_daily_event_count"].rolling("7D", min_periods=1).sum().to_numpy()
                    gd["days_since_prev_company_news"] = gd["pub_date_dt"].diff().dt.days
                    gd["canonical_ticker"] = sym
                    gd["trading_date"] = gd["pub_date_dt"].dt.strftime("%Y-%m-%d")
                    gd["available_from_timestamp"] = gd["trading_date"] + f"T{market_close_pkt}{utc_offset}"
                    rows.append(gd.drop(columns=["pub_date_dt"]))
                if rows:
                    comp_daily = pd.concat(rows, ignore_index=True)

    stats = {
        "market_daily_rows": len(mkt_daily),
        "company_daily_rows": len(comp_daily),
        "unique_companies_with_news_metadata": int(comp_daily["canonical_ticker"].nunique()) if not comp_daily.empty else 0,
        "new_sentiment_generated": False,
    }
    return mkt_daily, comp_daily, stats
