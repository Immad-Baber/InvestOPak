"""Production Feature Pipeline for InvestOPak Technical Reference Model.

Ensures exact feature parity with the training pipeline in InvestOPak_Fusion_v1.src.technical_stream.
Provides strict input validation, missing-data handling, and causal time-series feature generation.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from .config import FEATURE_NAMES

logger = logging.getLogger("production.pipeline")


class FeatureValidationError(Exception):
    """Raised when input data violates production schema requirements."""
    pass


def validate_input_dataframe(df: pd.DataFrame, is_panel: bool = False) -> None:
    """Validate that input dataframe satisfies minimal candle schema requirements."""
    required_cols = ["trading_date", "close", "volume"]
    if is_panel:
        required_cols.append("effective_ticker")

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise FeatureValidationError(f"Missing required columns for feature extraction: {missing}")

    if len(df) == 0:
        raise FeatureValidationError("Input dataframe is empty.")

    # Check for non-numeric close or volume
    if not np.issubdtype(df["close"].dtype, np.number):
        try:
            pd.to_numeric(df["close"])
        except Exception as e:
            raise FeatureValidationError(f"Invalid non-numeric values in 'close': {e}")


def compute_production_features_from_panel(
    panel_df: pd.DataFrame,
    kse_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Compute the 14 reference technical features on a cross-sectional panel with strict feature parity."""
    validate_input_dataframe(panel_df, is_panel=True)
    df = panel_df.copy().sort_values(["effective_ticker", "trading_date"]).reset_index(drop=True)

    # 1. Merge KSE-100 benchmark index for market-relative returns
    if kse_df is not None and not kse_df.empty:
        kse_sub = kse_df[["trading_date", "close"]].rename(columns={"close": "kse_close"}).copy()
        kse_sub = kse_sub.sort_values("trading_date").reset_index(drop=True)
        kse_sub["kse_ret_20d"] = kse_sub["kse_close"].pct_change(20) * 100.0
        kse_sub["kse_ret_1d"] = kse_sub["kse_close"].pct_change(1) * 100.0
        df = pd.merge(df, kse_sub[["trading_date", "kse_ret_20d", "kse_ret_1d"]], on="trading_date", how="left")
    else:
        # Default market return to 0.0 if benchmark is omitted
        df["kse_ret_20d"] = 0.0
        df["kse_ret_1d"] = 0.0

    # 2. Stock-level technical indicators per ticker
    out_dfs = []
    for tk, grp in df.groupby("effective_ticker"):
        g = grp.copy().sort_values("trading_date").reset_index(drop=True)
        c = pd.to_numeric(g["close"], errors="coerce")
        v = pd.to_numeric(g["volume"], errors="coerce")

        g["ret_1d"] = c.pct_change(1) * 100.0
        g["ret_5d"] = c.pct_change(5) * 100.0
        g["ret_20d"] = c.pct_change(20) * 100.0
        g["vol_20d"] = g["ret_1d"].rolling(20, min_periods=5).std() * np.sqrt(252)

        # Distance to moving averages
        sma_20 = c.rolling(20, min_periods=5).mean()
        sma_50 = c.rolling(50, min_periods=10).mean()
        sma_200 = c.rolling(200, min_periods=20).mean()

        g["dist_sma_20"] = (c - sma_20) / sma_20.replace(0, np.nan) * 100.0
        g["dist_sma_50"] = (c - sma_50) / sma_50.replace(0, np.nan) * 100.0
        g["dist_sma_200"] = (c - sma_200) / sma_200.replace(0, np.nan) * 100.0

        # Volume ratio
        vol_ma_20 = v.rolling(20, min_periods=5).mean()
        g["vol_ratio_20d"] = v / vol_ma_20.replace(0, np.nan)

        # Relative return vs KSE-100
        g["rel_ret_20d_vs_kse100"] = g["ret_20d"] - g["kse_ret_20d"].fillna(0.0)

        # Rolling 60-day Beta to KSE-100
        if "kse_ret_1d" in g.columns and g["kse_ret_1d"].notna().sum() >= 15:
            cov_60 = g["ret_1d"].rolling(60, min_periods=15).cov(g["kse_ret_1d"])
            var_60 = g["kse_ret_1d"].rolling(60, min_periods=15).var()
            g["rolling_beta_60d"] = cov_60 / var_60.replace(0, np.nan)
        else:
            g["rolling_beta_60d"] = 1.0

        out_dfs.append(g)

    panel_with_tech = pd.concat(out_dfs, ignore_index=True)

    # 3. Daily Cross-Sectional Percentile Ranks across active universe
    cs_dfs = []
    for dt, grp in panel_with_tech.groupby("trading_date"):
        g = grp.copy()
        n = len(g)
        if n >= 5:
            g["cs_rank_ret_20d"] = g["ret_20d"].rank(pct=True)
            g["cs_rank_volume"] = g["vol_ratio_20d"].rank(pct=True)
            g["cs_rank_volatility"] = g["vol_20d"].rank(pct=True)
            g["cs_rank_rel_ret"] = g["rel_ret_20d_vs_kse100"].rank(pct=True)
        else:
            g["cs_rank_ret_20d"] = 0.5
            g["cs_rank_volume"] = 0.5
            g["cs_rank_volatility"] = 0.5
            g["cs_rank_rel_ret"] = 0.5
        cs_dfs.append(g)

    final_df = pd.concat(cs_dfs, ignore_index=True)

    # Fill remaining NaNs causally with neutral heuristics
    for col in FEATURE_NAMES:
        if col in final_df.columns:
            if "cs_rank" in col:
                final_df[col] = final_df[col].fillna(0.5)
            elif col == "rolling_beta_60d":
                final_df[col] = final_df[col].fillna(1.0)
            elif col == "vol_ratio_20d":
                final_df[col] = final_df[col].fillna(1.0)
            else:
                final_df[col] = final_df[col].fillna(0.0)

    return final_df


def extract_features_for_single_ticker(
    ticker_candles: pd.DataFrame,
    kse_candles: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Generate features for a single ticker given historical candles.
    
    If cross-sectional peer data is unavailable, applies neutral median ranks (0.5).
    """
    validate_input_dataframe(ticker_candles, is_panel=False)
    df = ticker_candles.copy().sort_values("trading_date").reset_index(drop=True)
    c = pd.to_numeric(df["close"], errors="coerce")
    v = pd.to_numeric(df["volume"], errors="coerce")

    df["ret_1d"] = c.pct_change(1) * 100.0
    df["ret_5d"] = c.pct_change(5) * 100.0
    df["ret_20d"] = c.pct_change(20) * 100.0
    df["vol_20d"] = df["ret_1d"].rolling(20, min_periods=5).std() * np.sqrt(252)

    sma_20 = c.rolling(20, min_periods=5).mean()
    sma_50 = c.rolling(50, min_periods=10).mean()
    sma_200 = c.rolling(200, min_periods=20).mean()

    df["dist_sma_20"] = (c - sma_20) / sma_20.replace(0, np.nan) * 100.0
    df["dist_sma_50"] = (c - sma_50) / sma_50.replace(0, np.nan) * 100.0
    df["dist_sma_200"] = (c - sma_200) / sma_200.replace(0, np.nan) * 100.0

    vol_ma_20 = v.rolling(20, min_periods=5).mean()
    df["vol_ratio_20d"] = v / vol_ma_20.replace(0, np.nan)

    if kse_candles is not None and not kse_candles.empty:
        kse_sub = kse_candles[["trading_date", "close"]].rename(columns={"close": "kse_close"}).copy()
        kse_sub["kse_ret_20d"] = kse_sub["kse_close"].pct_change(20) * 100.0
        kse_sub["kse_ret_1d"] = kse_sub["kse_close"].pct_change(1) * 100.0
        merged = pd.merge(df, kse_sub, on="trading_date", how="left")
        df["rel_ret_20d_vs_kse100"] = merged["ret_20d"] - merged["kse_ret_20d"].fillna(0.0)
        cov_60 = merged["ret_1d"].rolling(60, min_periods=15).cov(merged["kse_ret_1d"])
        var_60 = merged["kse_ret_1d"].rolling(60, min_periods=15).var()
        df["rolling_beta_60d"] = cov_60 / var_60.replace(0, np.nan)
    else:
        df["rel_ret_20d_vs_kse100"] = df["ret_20d"]
        df["rolling_beta_60d"] = 1.0

    # Cross-sectional ranks default to neutral 0.5 in isolated single-stock inference
    df["cs_rank_ret_20d"] = 0.5
    df["cs_rank_volume"] = 0.5
    df["cs_rank_volatility"] = 0.5
    df["cs_rank_rel_ret"] = 0.5

    # Fill NaNs
    df["rolling_beta_60d"] = df["rolling_beta_60d"].fillna(1.0)
    df["vol_ratio_20d"] = df["vol_ratio_20d"].fillna(1.0)
    for col in FEATURE_NAMES:
        if col not in df.columns:
            df[col] = 0.0
        else:
            df[col] = df[col].fillna(0.0)

    return df
