"""Component 3: Technical Analysis & Cross-Sectional Ranking Stream.

Computes:
- Stock-level momentum and volatility factors.
- Market-relative features (relative return vs KSE-100, rolling 60-day beta).
- Daily cross-sectional percentile ranks across the active stock universe.
- Candlestick pattern signals.
"""
from __future__ import annotations

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger("fusion.technical")


def generate_technical_and_cross_sectional_features(
    panel_df: pd.DataFrame,
    kse_df: pd.DataFrame,
) -> pd.DataFrame:
    """Generate comprehensive technical and cross-sectional features for all stocks."""
    df = panel_df.copy().sort_values(["effective_ticker", "trading_date"]).reset_index(drop=True)

    # 1. Merge KSE-100 benchmark index for market relative returns
    kse_sub = kse_df[["trading_date", "close"]].rename(columns={"close": "kse_close"})
    kse_sub["kse_ret_20d"] = kse_sub["kse_close"].pct_change(20) * 100.0
    kse_sub["kse_ret_1d"] = kse_sub["kse_close"].pct_change(1) * 100.0

    df = pd.merge(df, kse_sub, on="trading_date", how="left")

    # 2. Stock-level technical indicators per ticker
    out_dfs = []
    for tk, grp in df.groupby("effective_ticker"):
        g = grp.copy().sort_values("trading_date").reset_index(drop=True)
        c = g["close"].astype(float)
        v = g["volume"].astype(float)

        g["ret_1d"] = c.pct_change(1) * 100.0
        g["ret_5d"] = c.pct_change(5) * 100.0
        g["ret_20d"] = c.pct_change(20) * 100.0
        g["vol_20d"] = g["ret_1d"].rolling(20).std() * np.sqrt(252)

        # Distance to moving averages
        sma_20 = c.rolling(20).mean()
        sma_50 = c.rolling(50).mean()
        sma_200 = c.rolling(200).mean()

        g["dist_sma_20"] = (c - sma_20) / sma_20 * 100.0
        g["dist_sma_50"] = (c - sma_50) / sma_50 * 100.0
        g["dist_sma_200"] = (c - sma_200) / sma_200 * 100.0

        # Volume ratio
        vol_ma_20 = v.rolling(20).mean()
        g["vol_ratio_20d"] = v / vol_ma_20.replace(0, np.nan)

        # Relative return vs KSE-100
        g["rel_ret_20d_vs_kse100"] = g["ret_20d"] - g["kse_ret_20d"]

        # Rolling 60-day Beta to KSE-100
        cov_60 = g["ret_1d"].rolling(60).cov(g["kse_ret_1d"])
        var_60 = g["kse_ret_1d"].rolling(60).var()
        g["rolling_beta_60d"] = cov_60 / var_60.replace(0, np.nan)

        out_dfs.append(g)

    panel_with_tech = pd.concat(out_dfs, ignore_index=True)

    # 3. Daily Cross-Sectional Percentile Ranks across the 102 tickers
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

    tech_cols = [
        "effective_ticker",
        "trading_date",
        "ret_1d",
        "ret_5d",
        "ret_20d",
        "vol_20d",
        "dist_sma_20",
        "dist_sma_50",
        "dist_sma_200",
        "vol_ratio_20d",
        "rel_ret_20d_vs_kse100",
        "rolling_beta_60d",
        "cs_rank_ret_20d",
        "cs_rank_volume",
        "cs_rank_volatility",
        "cs_rank_rel_ret",
    ]

    return final_df[tech_cols]
