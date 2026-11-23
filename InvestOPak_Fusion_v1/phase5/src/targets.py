"""Multi-Horizon Forward Return and Target Construction Engine for Phase 5.

Implements:
1. Multi-horizon forward returns: 5-session, 10-session, 20-session.
2. Target 1: Fixed Symmetrical Three-Class (Square-root scaled: +/-1.5% for 5d, +/-2.1% for 10d, +/-3.0% for 20d).
3. Target 2: Volatility-Adjusted Three-Class (Z-score relative to rolling 20-day realized volatility).
4. Target 3: Cross-Sectional Rank Tercile (Balanced 33.3% per class daily).
5. Target 4: Continuous Future Return.
"""
from __future__ import annotations

import logging
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger("phase5.targets")


def build_multi_horizon_targets(df_raw: pd.DataFrame) -> pd.DataFrame:
    """Compute 5d, 10d, and 20d forward returns and all target variants."""
    df = df_raw.copy().sort_values(["effective_ticker", "trading_date"]).reset_index(drop=True)

    # 1. Forward Returns per ticker
    out_dfs = []
    for tk, grp in df.groupby("effective_ticker"):
        g = grp.copy().sort_values("trading_date").reset_index(drop=True)
        c = g["adj_close"].astype(float)
        ret1 = g["ret_1d"].astype(float) if "ret_1d" in g.columns else c.pct_change(1) * 100.0

        # Rolling daily volatility (% per day)
        vol_daily = ret1.rolling(20, min_periods=10).std().replace(0, np.nan)

        # 5-session forward return
        g["fwd_ret_5d"] = (c.shift(-5) - c) / c * 100.0
        # 10-session forward return
        g["fwd_ret_10d"] = (c.shift(-10) - c) / c * 100.0
        # 20-session forward return
        g["fwd_ret_20d"] = (c.shift(-20) - c) / c * 100.0

        # Volatility-adjusted Z-scores
        g["vol_expected_5d"] = vol_daily * np.sqrt(5.0)
        g["vol_expected_10d"] = vol_daily * np.sqrt(10.0)
        g["vol_expected_20d"] = vol_daily * np.sqrt(20.0)

        g["z_ret_5d"] = (g["fwd_ret_5d"] / g["vol_expected_5d"]).clip(-5.0, 5.0)
        g["z_ret_10d"] = (g["fwd_ret_10d"] / g["vol_expected_10d"]).clip(-5.0, 5.0)
        g["z_ret_20d"] = (g["fwd_ret_20d"] / g["vol_expected_20d"]).clip(-5.0, 5.0)

        out_dfs.append(g)

    panel = pd.concat(out_dfs, ignore_index=True)

    # 2. Daily Cross-Sectional Rank Terciles
    cs_dfs = []
    for dt, grp in panel.groupby("trading_date"):
        g = grp.copy()
        for h in [5, 10, 20]:
            fwd_col = f"fwd_ret_{h}d"
            rank_col = f"cs_rank_fwd_{h}d"
            tercile_col = f"target_rank_tercile_{h}d"

            if g[fwd_col].notna().sum() >= 5:
                ranks = g[fwd_col].rank(pct=True)
                g[rank_col] = ranks
                # 0 = Bottom tercile (Bearish relative to cross-section)
                # 1 = Middle tercile (Neutral)
                # 2 = Top tercile (Bullish relative to cross-section)
                g[tercile_col] = np.where(ranks <= (1.0 / 3.0), 0, np.where(ranks >= (2.0 / 3.0), 2, 1))
            else:
                g[rank_col] = np.nan
                g[tercile_col] = np.nan
        cs_dfs.append(g)

    final_df = pd.concat(cs_dfs, ignore_index=True)

    # 3. Target 1: Fixed Symmetrical Three-Class
    # Horizon-scaled thresholds: 5d = +/-1.5%, 10d = +/-2.1%, 20d = +/-3.0%
    thresholds = {5: 1.5, 10: 2.1, 20: 3.0}
    for h, th in thresholds.items():
        col_fwd = f"fwd_ret_{h}d"
        col_tgt = f"target_fixed_cls_{h}d"
        final_df[col_tgt] = np.where(
            final_df[col_fwd] < -th,
            0,
            np.where(final_df[col_fwd] > th, 2, 1),
        )
        final_df.loc[final_df[col_fwd].isna(), col_tgt] = np.nan

    # 4. Target 2: Volatility-Adjusted Three-Class (+/- 0.5 expected moves)
    for h in [5, 10, 20]:
        col_z = f"z_ret_{h}d"
        col_tgt = f"target_vol_adj_cls_{h}d"
        final_df[col_tgt] = np.where(
            final_df[col_z] < -0.5,
            0,
            np.where(final_df[col_z] > 0.5, 2, 1),
        )
        final_df.loc[final_df[col_z].isna(), col_tgt] = np.nan

    return final_df
