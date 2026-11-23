"""Duplicate-OHLCV Replay Detector for PSX Market Ingestion Pipelines.

Detects upstream scraper replays, timestamp glitches, or synthetic quote duplicates
where identical OHLCV vectors are re-inserted on different trading dates.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("v3.replay_detector")


def detect_duplicate_ohlcv_replays(
    ohlcv_df: pd.DataFrame,
    min_matching_tickers: int = 5,
    min_volume_threshold: float = 1000.0,
    ohlcv_cols: Tuple[str, ...] = ("open", "high", "low", "close", "volume"),
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Scan OHLCV dataset for multi-ticker quote replays across different trading dates.
    
    A scraping replay occurs when a scraper re-reads or re-inserts market data from an
    earlier date under a new date timestamp. Because real market trading rarely produces
    identical (open, high, low, close, volume) tuples across 5+ tickers simultaneously,
    a multi-scrip match on distinct dates is a definitive signature of data corruption.
    
    Parameters
    ----------
    ohlcv_df : pd.DataFrame
        Historical market bars with ['effective_ticker', 'trading_date'] + ohlcv_cols.
    min_matching_tickers : int
        Minimum number of distinct tickers sharing identical quotes to flag a replay date pair.
    min_volume_threshold : float
        Minimum volume required to count a match (filters out trivial zero-volume days).
    ohlcv_cols : tuple of str
        The price and volume columns required to match.
        
    Returns
    -------
    Tuple[pd.DataFrame, Dict[str, Any]]
        - DataFrame of flagged date pairs with count of matching tickers and tickers list.
        - Summary dictionary of detected replay events.
    """
    cols_to_check = ["effective_ticker"] + list(ohlcv_cols)
    for c in cols_to_check + ["trading_date"]:
        if c not in ohlcv_df.columns:
            raise ValueError(f"Required column '{c}' missing from ohlcv_df.")

    # Filter to active trading bars with volume above threshold
    active = ohlcv_df[ohlcv_df["volume"] >= min_volume_threshold].copy()
    active["trading_date_str"] = active["trading_date"].astype(str)

    # Find duplicates on (ticker, open, high, low, close, volume) across distinct dates
    dup_mask = active.duplicated(subset=cols_to_check, keep=False)
    dups = active[dup_mask].sort_values(cols_to_check + ["trading_date_str"])

    if len(dups) == 0:
        return pd.DataFrame(), {
            "total_duplicate_bars": 0,
            "flagged_replay_date_pairs": 0,
            "is_clean": True,
        }

    # Group by exact OHLCV signature to find paired dates
    date_pair_matches: Dict[Tuple[str, str], Set[str]] = {}

    for _, grp in dups.groupby(cols_to_check):
        dates = sorted(grp["trading_date_str"].unique())
        if len(dates) > 1:
            tk = grp["effective_ticker"].iloc[0]
            for i in range(len(dates)):
                for j in range(i + 1, len(dates)):
                    pair = (dates[i], dates[j])
                    if pair not in date_pair_matches:
                        date_pair_matches[pair] = set()
                    date_pair_matches[pair].add(tk)

    records = []
    for (d1, d2), tickers in date_pair_matches.items():
        if len(tickers) >= min_matching_tickers:
            records.append({
                "earlier_date": d1,
                "replayed_date": d2,
                "matching_ticker_count": len(tickers),
                "matching_tickers": sorted(list(tickers)),
                "is_replay_suspect": True,
            })

    df_flags = pd.DataFrame(records)
    if not df_flags.empty:
        df_flags = df_flags.sort_values("matching_ticker_count", ascending=False).reset_index(drop=True)

    summary = {
        "total_duplicate_bars": int(dup_mask.sum()),
        "flagged_replay_date_pairs": len(df_flags),
        "is_clean": bool(len(df_flags) == 0),
        "suspect_date_pairs": df_flags[["earlier_date", "replayed_date", "matching_ticker_count"]].to_dict(orient="records") if not df_flags.empty else [],
    }
    return df_flags, summary


def clean_duplicate_ohlcv_replays(
    ohlcv_df: pd.DataFrame,
    min_matching_tickers: int = 5,
    min_volume_threshold: float = 1000.0,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Automatically detect and excise replayed date bars from the dataset."""
    df_flags, summary = detect_duplicate_ohlcv_replays(
        ohlcv_df,
        min_matching_tickers=min_matching_tickers,
        min_volume_threshold=min_volume_threshold,
    )
    if df_flags.empty:
        return ohlcv_df.copy(), summary

    # Identify all corrupt replayed dates
    replayed_dates = set(df_flags["replayed_date"].unique())
    initial_rows = len(ohlcv_df)
    clean_df = ohlcv_df[~ohlcv_df["trading_date"].astype(str).isin(replayed_dates)].copy().reset_index(drop=True)
    excised_rows = initial_rows - len(clean_df)

    summary["replayed_dates_removed"] = sorted(list(replayed_dates))
    summary["rows_excised"] = excised_rows
    logger.info("Excised %d rows across %d replayed dates: %s", excised_rows, len(replayed_dates), replayed_dates)
    return clean_df, summary
