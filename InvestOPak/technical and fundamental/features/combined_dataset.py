"""Combined Technical + Fundamental Dataset Builder for Module 1.

Fuses technical indicators and point-in-time financial ratios into an ML-ready
matrix with strictly validated 20-trading-day forward prediction targets.
Prevents any target lookahead leakage.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import pandas as pd

try:
    from ..config import settings
    from ..data_sources.database_connector import ReadOnlyDatabaseConnector
    from ..data_sources.data_validator import DataValidator
    from .point_in_time_alignment import align_point_in_time_statements
    from .technical_features import compute_technical_features
    from .psx_portal_adapter import PSXPortalStatementAdapter
except (ImportError, ValueError):
    from config import settings
    from data_sources.database_connector import ReadOnlyDatabaseConnector
    from data_sources.data_validator import DataValidator
    from features.point_in_time_alignment import align_point_in_time_statements
    from features.technical_features import compute_technical_features
    from features.psx_portal_adapter import PSXPortalStatementAdapter

logger = logging.getLogger("investopak.module1.dataset")


def build_stock_dataset(
    symbol: str,
    db_connector: Optional[ReadOnlyDatabaseConnector] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build a complete point-in-time combined dataset for a single stock."""
    connector = db_connector or ReadOnlyDatabaseConnector()
    sym = symbol.strip().upper()

    # 1. Load and validate OHLCV
    raw_candles = connector.load_ohlcv(sym)
    if raw_candles.empty:
        return pd.DataFrame(), {"status": "EMPTY_CANDLES"}

    candles, val_metrics = DataValidator.validate_ohlcv(raw_candles, sym)
    if candles.empty or len(candles) < (settings.PREDICTION_HORIZON_DAYS + 30):
        return pd.DataFrame(), {"status": "INSUFFICIENT_DATA", "metrics": val_metrics}

    # 2. Extract technical features
    tech_df, tech_cols = compute_technical_features(candles)

    # 3. Load statements and metadata (PostgreSQL + DPS PSX Official)
    stmts_df = connector.load_financial_statements(sym)
    portal_adapter = PSXPortalStatementAdapter()
    stmts_df = portal_adapter.get_combined_statements(sym, stmts_df)

    meta = connector.get_stock_metadata(sym)
    sector = meta.get("sector", "Equities")

    # 4. Point-in-time fundamental alignment
    combined_df, fund_cols = align_point_in_time_statements(tech_df, stmts_df, sym, sector)

    # 5. Compute 20-trading-day forward target
    # Day t close compared with day t+20 close
    horizon = settings.PREDICTION_HORIZON_DAYS
    combined_df["future_close"] = combined_df["close"].shift(-horizon)
    combined_df["future_20_day_return_pct"] = (
        (combined_df["future_close"] / combined_df["close"] - 1.0) * 100.0
    )

    # Classification label: 0=BEARISH, 1=SIDEWAYS, 2=BULLISH
    conditions = [
        combined_df["future_20_day_return_pct"] < settings.BEARISH_THRESHOLD_PCT,
        (combined_df["future_20_day_return_pct"] >= settings.BEARISH_THRESHOLD_PCT) &
        (combined_df["future_20_day_return_pct"] <= settings.BULLISH_THRESHOLD_PCT),
        combined_df["future_20_day_return_pct"] > settings.BULLISH_THRESHOLD_PCT
    ]
    choices = [0, 1, 2]
    combined_df["future_direction"] = pd.Series(
        pd.NA, index=combined_df.index, dtype="Int64"
    )
    for cond, choice in zip(conditions, choices):
        combined_df.loc[cond, "future_direction"] = choice

    combined_df["ticker"] = sym
    combined_df["sector"] = sector
    combined_df["prediction_timestamp"] = combined_df["date"].astype(str) + " 16:00:00+05:00"

    # Drop the trailing horizon rows where forward target is unknown (to avoid training leakage)
    labeled_df = combined_df.dropna(subset=["future_20_day_return_pct"]).copy()
    labeled_df["future_direction"] = labeled_df["future_direction"].astype(int)

    metadata = {
        "symbol": sym,
        "sector": sector,
        "total_candles": len(candles),
        "labeled_samples": len(labeled_df),
        "unlabeled_inference_samples": len(combined_df) - len(labeled_df),
        "technical_feature_count": len(tech_cols),
        "fundamental_feature_count": len(fund_cols),
        "technical_features": tech_cols,
        "fundamental_features": fund_cols,
        "start_date": str(candles["date"].iloc[0].date()),
        "end_date": str(candles["date"].iloc[-1].date()),
        "status": "SUCCESS"
    }

    return combined_df, metadata


def build_universe_dataset(
    tickers: Optional[List[str]] = None,
    db_connector: Optional[ReadOnlyDatabaseConnector] = None,
    save_cache: bool = True
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Build a pooled multi-stock historical dataset across benchmark or all active PSX stocks."""
    connector = db_connector or ReadOnlyDatabaseConnector()
    target_tickers = tickers or settings.BENCHMARK_TICKERS

    frames: List[pd.DataFrame] = []
    meta_records: Dict[str, Any] = {}
    all_tech_cols: List[str] = []
    all_fund_cols: List[str] = []

    logger.info("Building universe dataset across %d tickers...", len(target_tickers))
    for t in target_tickers:
        df, meta = build_stock_dataset(t, connector)
        if not df.empty and meta["status"] == "SUCCESS":
            # Only pool rows where future label is known
            labeled = df.dropna(subset=["future_20_day_return_pct"]).copy()
            if not labeled.empty:
                frames.append(labeled)
                meta_records[t] = meta
                if not all_tech_cols:
                    all_tech_cols = meta["technical_features"]
                    all_fund_cols = meta["fundamental_features"]

    if not frames:
        return pd.DataFrame(), {"status": "EMPTY_UNIVERSE"}

    pooled = pd.concat(frames, ignore_index=True)
    # Sort chronologically for time-series purity
    pooled["date_dt"] = pd.to_datetime(pooled["date"])
    pooled = pooled.sort_values(["date_dt", "ticker"]).reset_index(drop=True)
    pooled = pooled.drop(columns=["date_dt"])

    universe_meta = {
        "ticker_count": len(meta_records),
        "tickers": list(meta_records.keys()),
        "total_samples": len(pooled),
        "class_distribution": {str(k): int(v) for k, v in pooled["future_direction"].value_counts().to_dict().items()},
        "mean_20d_return": float(pooled["future_20_day_return_pct"].mean()),
        "std_20d_return": float(pooled["future_20_day_return_pct"].std()),
        "start_date": str(pooled["date"].min()),
        "end_date": str(pooled["date"].max()),
        "technical_features": all_tech_cols,
        "fundamental_features": all_fund_cols,
        "combined_features": all_tech_cols + all_fund_cols
    }

    if save_cache:
        try:
            cache_file = settings.PROCESSED_DATA_DIR / "combined_universe_dataset.parquet"
            pooled.to_parquet(cache_file, index=False)
            meta_file = settings.METADATA_DIR / "combined_universe_metadata.json"
            with open(meta_file, "w", encoding="utf-8") as f:
                json.dump(universe_meta, f, indent=2, default=str)
            logger.info("Saved pooled dataset (%d rows) to %s", len(pooled), cache_file)
        except Exception as exc:
            logger.warning("Could not cache dataset to parquet: %s", exc)

    return pooled, universe_meta


class CombinedDatasetBuilder:
    """Enterprise dataset construction pipeline for InvestOPak."""

    def __init__(self, db_connector: Optional[ReadOnlyDatabaseConnector] = None):
        self.connector = db_connector or ReadOnlyDatabaseConnector()

    def build_stock_dataset(self, symbol: str) -> Tuple[pd.DataFrame, Dict[str, Any]]:
        return build_stock_dataset(symbol, self.connector)

    def build_universe_dataset(
        self, tickers: Optional[List[str]] = None
    ) -> Tuple[pd.DataFrame, List[str], List[str], List[str]]:
        df, meta = build_universe_dataset(tickers, self.connector)
        tech_cols = meta.get("technical_features", [])
        fund_cols = meta.get("fundamental_features", [])
        comb_cols = meta.get("combined_features", [])
        return df, tech_cols, fund_cols, comb_cols

