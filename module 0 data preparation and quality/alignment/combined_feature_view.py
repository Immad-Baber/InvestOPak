"""Reusable Cross-Dataset Point-in-Time Feature View & Loader Interface (Section 12).

Combines Module 0's cleaned, versioned Technical, PIT-Eligible Fundamental, and
News Metadata features aligned strictly on `(canonical_ticker, trading_date, prediction_timestamp)`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import pandas as pd

from config.settings import Module0Settings, get_settings
from features.fundamental_features import FUNDAMENTAL_FEATURE_COLUMNS
from .point_in_time import assert_zero_pit_leakage, point_in_time_asof_join


def build_aligned_pit_feature_view(
    technical_features_df: pd.DataFrame,
    pit_fundamental_features_df: pd.DataFrame,
    company_news_meta_df: pd.DataFrame,
    market_news_meta_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Construct a strictly point-in-time aligned panel across market/technical, fundamentals, and news metadata."""
    if technical_features_df.empty:
        return pd.DataFrame(), {"rows": 0, "pit_leakage_audit": {"passed": True}}

    base = technical_features_df.copy()
    if "canonical_ticker" not in base.columns and "effective_ticker" in base.columns:
        base["canonical_ticker"] = base["effective_ticker"]
    base["prediction_timestamp"] = base["available_from_timestamp"]

    # 1. Backward PIT join of VERIFIED-PUBLICATION-DATE fundamentals ONLY (max staleness 400 days)
    fund_cols = [c for c in FUNDAMENTAL_FEATURE_COLUMNS if c in pit_fundamental_features_df.columns]
    if not pit_fundamental_features_df.empty and fund_cols:
        fund_src = pit_fundamental_features_df.copy()
        fund_src["canonical_ticker"] = fund_src["canonical_ticker"].fillna(fund_src["original_ticker"])
        aligned = point_in_time_asof_join(
            base_df=base,
            feature_df=fund_src,
            entity_col="canonical_ticker",
            prediction_ts_col="prediction_timestamp",
            feature_avail_ts_col="available_from_timestamp",
            feature_value_cols=fund_cols,
            prefix="fund_",
            tolerance_days=400,
        )
    else:
        aligned = base.copy()
        aligned["fund_available_from_timestamp"] = pd.NaT

    aligned["has_verified_pit_fundamental"] = aligned["fund_available_from_timestamp"].notna()

    # 2. Backward PIT join of Company-Level News Metadata (max staleness 30 days)
    comp_news_cols = [
        "company_daily_news_count",
        "company_news_count_7d",
        "company_news_count_30d",
        "company_event_count_7d",
        "company_headline_only_ratio",
    ]
    if not company_news_meta_df.empty:
        aligned = point_in_time_asof_join(
            base_df=aligned,
            feature_df=company_news_meta_df,
            entity_col="canonical_ticker",
            prediction_ts_col="prediction_timestamp",
            feature_avail_ts_col="available_from_timestamp",
            feature_value_cols=[c for c in comp_news_cols if c in company_news_meta_df.columns],
            prefix="news_",
            tolerance_days=30,
        )
    else:
        aligned["news_available_from_timestamp"] = pd.NaT

    # 3. Backward PIT join of Market-Wide Daily News Metadata (by date)
    if not market_news_meta_df.empty:
        mkt_cols = ["trading_date", "daily_news_count", "rolling_7d_news_count", "rolling_30d_news_count", "rolling_7d_headline_only_ratio"]
        mkt_sub = market_news_meta_df[[c for c in mkt_cols if c in market_news_meta_df.columns]].rename(
            columns={
                "daily_news_count": "mkt_daily_news_count",
                "rolling_7d_news_count": "mkt_news_count_7d",
                "rolling_30d_news_count": "mkt_news_count_30d",
                "rolling_7d_headline_only_ratio": "mkt_news_headline_only_ratio_7d",
            }
        )
        aligned = aligned.merge(mkt_sub, on="trading_date", how="left")

    # Formal post-join PIT non-leakage audit
    pit_audit = assert_zero_pit_leakage(
        aligned,
        prediction_ts_col="prediction_timestamp",
        feature_avail_ts_cols=["available_from_timestamp", "fund_available_from_timestamp", "news_available_from_timestamp"],
    )

    stats = {
        "aligned_rows": int(len(aligned)),
        "unique_tickers": int(aligned["canonical_ticker"].nunique()),
        "rows_with_20d_tech_ready": int(aligned["is_warmup_complete_20d"].sum()) if "is_warmup_complete_20d" in aligned.columns else 0,
        "rows_with_verified_pit_fundamental": int(aligned["has_verified_pit_fundamental"].sum()),
        "rows_with_company_news_metadata": int(aligned["news_available_from_timestamp"].notna().sum()) if "news_available_from_timestamp" in aligned.columns else 0,
        "pit_leakage_audit": pit_audit,
    }
    return aligned, stats


class PointInTimeFeatureStore:
    """Clean read-only interface for downstream InvestOPak modules to load Module 0 versioned outputs."""

    def __init__(self, version: Optional[str] = None, settings: Optional[Module0Settings] = None) -> None:
        self.settings = settings or get_settings()
        self.version = version or self.settings.dataset_version

    def _path(self, base: Path, name: str) -> Path:
        return base / self.version / f"{name}.parquet"

    def load_cleaned_market(self) -> pd.DataFrame:
        return pd.read_parquet(self._path(self.settings.cleaned_dir, "market_ohlcv_kse100_cleaned"))

    def load_cleaned_fundamentals(self, pit_eligible_only: bool = True) -> pd.DataFrame:
        df = pd.read_parquet(self._path(self.settings.cleaned_dir, "fundamentals_statements_cleaned"))
        return df[df["is_pit_eligible"] == True].copy() if pit_eligible_only else df

    def load_cleaned_news(self, canonical_only: bool = True) -> pd.DataFrame:
        df = pd.read_parquet(self._path(self.settings.cleaned_dir, "news_cleaned"))
        return df[df["is_canonical_in_cluster"] == True].copy() if canonical_only else df

    def load_company_registry(self) -> pd.DataFrame:
        return pd.read_parquet(self._path(self.settings.cleaned_dir, "company_registry_canonical"))

    def load_aligned_feature_view(self, ticker: Optional[str] = None, as_of: Optional[str] = None) -> pd.DataFrame:
        df = pd.read_parquet(self._path(self.settings.features_dir, "aligned_pit_feature_view"))
        if ticker:
            df = df[df["canonical_ticker"] == ticker.strip().upper()]
        if as_of:
            as_of_utc = pd.to_datetime(as_of, utc=True)
            pred_utc = pd.to_datetime(df["prediction_timestamp"], utc=True)
            df = df[pred_utc <= as_of_utc]
        return df.reset_index(drop=True)
