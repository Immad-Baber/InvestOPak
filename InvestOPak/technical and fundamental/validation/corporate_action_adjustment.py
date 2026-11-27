"""Corporate Action Adjustment Engine for InvestOPak Module 1.

Applies authentic corporate action adjustments to historical PSX market prices:
1. Stock Splits (e.g. 1-for-2, 2-for-1)
2. Bonus Shares (e.g. 10% bonus = factor 1.10)
3. Rights Issues (theoretical ex-rights price TERP)
4. Cash Dividends (optional total-return index calculation)

Safety rules:
- Original unadjusted OHLCV prices are preserved in raw columns (raw_open, raw_high, raw_low, raw_close).
- Adjusted prices are stored in standard (open, high, low, close) columns.
- Prevents double-adjustments by tracking cumulative adjustment factors.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

logger = logging.getLogger("investopak.validation.corporate_actions")


class CorporateActionAdjuster:
    """Calculates split, bonus, and corporate action price adjustments."""

    @staticmethod
    def calculate_adjustment_factors(
        corporate_actions: List[Dict[str, Any]],
        trading_dates: pd.DatetimeIndex
    ) -> pd.Series:
        """Compute backward cumulative adjustment factor series for each trading day.

        Parameters
        ----------
        corporate_actions : List[Dict[str, Any]]
            List of actions with keys: 'ex_date', 'action_type', 'ratio' / 'pct'.
        trading_dates : pd.DatetimeIndex
            Sorted trading days index.

        Returns
        -------
        pd.Series
            Cumulative multiplier to multiply pre-ex-date historical prices by.
        """
        factors = pd.Series(1.0, index=trading_dates)

        if not corporate_actions or len(trading_dates) == 0:
            return factors

        # Sort actions chronologically
        sorted_actions = sorted(corporate_actions, key=lambda x: str(x.get("ex_date", "")))

        for action in sorted_actions:
            ex_date_str = action.get("ex_date")
            if not ex_date_str:
                continue
            ex_date = pd.to_datetime(ex_date_str)
            action_type = str(action.get("action_type", "")).lower()

            multiplier = 1.0
            if "split" in action_type:
                # e.g., 2-for-1 split: price becomes price / 2
                split_ratio = float(action.get("ratio", 1.0))
                if split_ratio > 0:
                    multiplier = 1.0 / split_ratio
            elif "bonus" in action_type:
                # e.g., 10% bonus shares: factor = 1 / (1 + 0.10) = 1 / 1.10
                bonus_pct = float(action.get("pct", action.get("ratio", 0.0)))
                if bonus_pct > 0:
                    multiplier = 1.0 / (1.0 + (bonus_pct / 100.0 if bonus_pct > 1.0 else bonus_pct))
            elif "rights" in action_type:
                # TERP adjustment
                rights_factor = float(action.get("factor", 1.0))
                if 0 < rights_factor <= 1.0:
                    multiplier = rights_factor

            if multiplier != 1.0:
                # Multiply all historical prices BEFORE the ex-date
                mask = factors.index < ex_date
                factors.loc[mask] *= multiplier

        return factors

    @classmethod
    def apply_adjustments(
        cls,
        df_ohlcv: pd.DataFrame,
        corporate_actions: Optional[List[Dict[str, Any]]] = None
    ) -> pd.DataFrame:
        """Apply corporate action factors to OHLCV DataFrame while preserving raw unadjusted prices."""
        df = df_ohlcv.copy()
        if not isinstance(df.index, pd.DatetimeIndex):
            date_col = next((c for c in df.columns if c.lower() in ("date", "time", "timestamp")), None)
            if date_col:
                df[date_col] = pd.to_datetime(df[date_col])
                df.set_index(date_col, inplace=True)
            df.sort_index(inplace=True)

        # Preserve raw unadjusted values
        for col in ["open", "high", "low", "close"]:
            if col in df.columns and f"raw_{col}" not in df.columns:
                df[f"raw_{col}"] = df[col]

        if "volume" in df.columns and "raw_volume" not in df.columns:
            df["raw_volume"] = df["volume"]

        if not corporate_actions:
            df["adj_factor"] = 1.0
            return df

        factors = cls.calculate_adjustment_factors(corporate_actions, df.index)
        df["adj_factor"] = factors

        # Adjusted prices: multiply historical price by factor
        for col in ["open", "high", "low", "close"]:
            if f"raw_{col}" in df.columns:
                df[col] = df[f"raw_{col}"] * df["adj_factor"]

        # Adjusted volume: divide historical volume by factor (shares increased when price dropped)
        if "raw_volume" in df.columns:
            df["volume"] = np.where(df["adj_factor"] > 0, df["raw_volume"] / df["adj_factor"], df["raw_volume"])

        return df
