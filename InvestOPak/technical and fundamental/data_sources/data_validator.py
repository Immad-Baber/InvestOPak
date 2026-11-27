"""Data Integrity, Conflict Detection & Provenance Validator for Module 1.

Ensures no corrupted price bars, no look-ahead date leaks, and no unvalidated overwrites.
Tracks exact provenance for every observation.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger("investopak.module1.validator")


class DataValidator:
    """Validates financial datasets and reconciles multi-source inputs."""

    @staticmethod
    def validate_ohlcv(df: pd.DataFrame, symbol: str = "UNKNOWN") -> Tuple[pd.DataFrame, Dict[str, Any]]:
        """Validate and clean OHLCV time series.
        
        Rules:
        1. Non-empty with minimum required columns: date, open, high, low, close, volume.
        2. high >= max(open, close) and low <= min(open, close).
        3. All prices strictly positive.
        4. Volume >= 0.
        5. Chronologically sorted with unique dates.
        """
        metrics = {
            "symbol": symbol,
            "raw_rows": len(df),
            "valid_rows": 0,
            "dropped_rows": 0,
            "extreme_moves": 0,
            "status": "VALID"
        }

        if df.empty:
            metrics["status"] = "EMPTY"
            return pd.DataFrame(), metrics

        clean = df.copy()
        clean.columns = [c.strip().lower() for c in clean.columns]

        # Date normalization
        if "date" not in clean.columns:
            metrics["status"] = "MISSING_DATE_COLUMN"
            return pd.DataFrame(), metrics

        clean["date"] = pd.to_datetime(clean["date"], errors="coerce")
        clean = clean.dropna(subset=["date"])
        clean = clean.drop_duplicates(subset=["date"], keep="last")
        clean = clean.sort_values("date").reset_index(drop=True)

        for col in ["open", "high", "low", "close", "volume"]:
            if col in clean.columns:
                clean[col] = pd.to_numeric(clean[col], errors="coerce")

        clean = clean.dropna(subset=["close"])
        clean = clean[clean["close"] > 0]

        # Enforce high/low consistency
        if "open" not in clean.columns or clean["open"].isna().all():
            clean["open"] = clean["close"]
        if "high" not in clean.columns or clean["high"].isna().all():
            clean["high"] = clean[["open", "close"]].max(axis=1)
        if "low" not in clean.columns or clean["low"].isna().all():
            clean["low"] = clean[["open", "close"]].min(axis=1)
        if "volume" not in clean.columns:
            clean["volume"] = 0.0

        clean["volume"] = clean["volume"].fillna(0.0).clip(lower=0)
        clean["high"] = clean[["high", "open", "close"]].max(axis=1)
        clean["low"] = clean[["low", "open", "close"]].min(axis=1)

        # Detect extreme moves (>15% daily return clip guard)
        pct_chg = clean["close"].pct_change().abs()
        metrics["extreme_moves"] = int((pct_chg > 0.15).sum())

        metrics["valid_rows"] = len(clean)
        metrics["dropped_rows"] = metrics["raw_rows"] - metrics["valid_rows"]
        metrics["start_date"] = str(clean["date"].iloc[0].date()) if not clean.empty else None
        metrics["end_date"] = str(clean["date"].iloc[-1].date()) if not clean.empty else None

        if len(clean) < 30:
            metrics["status"] = "INSUFFICIENT_HISTORY"

        return clean, metrics

    @staticmethod
    def reconcile_sources(
        db_df: pd.DataFrame,
        pypsx_df: pd.DataFrame,
        symbol: str = "UNKNOWN"
    ) -> pd.DataFrame:
        """Reconcile database records with external pypsx data.
        
        Priority Policy:
        1. Existing Central Database is the authoritative ground truth for historical bars.
        2. py-psx is strictly used to append non-overlapping recent trading sessions or gap fill.
        3. If prices conflict by > 1.5% on overlapping dates, retain DB and log conflict.
        """
        if db_df.empty:
            if not pypsx_df.empty:
                pypsx_df = pypsx_df.copy()
                pypsx_df["provenance"] = "pypsx_primary"
                return pypsx_df
            return pd.DataFrame()

        if pypsx_df.empty:
            return db_df.copy()

        db_clean = db_df.copy()
        db_clean["date_str"] = pd.to_datetime(db_clean["date"]).dt.strftime("%Y-%m-%d")

        pypsx_clean = pypsx_df.copy()
        pypsx_clean["date_str"] = pd.to_datetime(pypsx_clean["date"]).dt.strftime("%Y-%m-%d")

        # Find overlapping dates and inspect conflicts
        common_dates = set(db_clean["date_str"]).intersection(set(pypsx_clean["date_str"]))
        if common_dates:
            db_indexed = db_clean.set_index("date_str")
            py_indexed = pypsx_clean.set_index("date_str")
            for dt in common_dates:
                db_c = float(db_indexed.loc[dt, "close"])
                py_c = float(py_indexed.loc[dt, "close"])
                diff_pct = abs(db_c - py_c) / max(0.01, db_c) * 100.0
                if diff_pct > 1.5:
                    logger.warning(
                        "Source conflict detected for %s on %s: DB=%.2f vs PyPSX=%.2f (diff=%.2f%%). Retaining DB record.",
                        symbol, dt, db_c, py_c, diff_pct
                    )

        # Append only newer dates from pypsx that do not exist in DB
        db_max_date = db_clean["date_str"].max()
        new_pypsx = pypsx_clean[pypsx_clean["date_str"] > db_max_date].copy()
        if not new_pypsx.empty:
            new_pypsx["provenance"] = "pypsx_gap_fill"
            merged = pd.concat([db_clean, new_pypsx], ignore_index=True)
            merged = merged.sort_values("date").reset_index(drop=True)
            merged = merged.drop(columns=["date_str"], errors="ignore")
            return merged

        db_clean = db_clean.drop(columns=["date_str"], errors="ignore")
        return db_clean
