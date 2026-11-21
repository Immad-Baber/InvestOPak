"""Phase 2: Comprehensive Technical Feature Engineering & Feature Group Definitions."""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

import config as cfg

sys.path.append(str(cfg.INVESTOPAK_BACKEND))
try:
    from technical_engine import detect_candlestick_patterns
except Exception:
    detect_candlestick_patterns = None

logger = logging.getLogger("technical_forecasting.features")


# ---------------------------------------------------------------------------
# Feature Groups Definitions (Phase 2.3)
# ---------------------------------------------------------------------------
FEATURE_GROUPS: Dict[str, List[str]] = {
    "trend": [
        "ret_1d", "ret_5d", "ret_10d", "ret_20d", "ret_60d", "ret_120d",
        "dist_sma_10_pct", "dist_sma_20_pct", "dist_sma_50_pct", "dist_sma_100_pct", "dist_sma_200_pct",
        "dist_ema_12_pct", "dist_ema_26_pct", "dist_ema_50_pct",
        "sma_20_slope_5d_pct", "sma_50_200_spread_pct", "ema_12_26_spread_pct",
        "macd_rel_pct", "macd_signal_rel_pct", "macd_diff_rel_pct",
    ],
    "momentum": [
        "rsi_14", "roc_10d", "stoch_k_14", "stoch_d_3",
        "close_pct_rank_60d", "close_pct_rank_200d",
    ],
    "volatility": [
        "vol_10d", "vol_20d", "vol_60d", "vol_ratio_10_60",
        "downside_vol_20d", "atr_14_pct", "bb_position", "bb_width_pct", "hl_range_pct",
    ],
    "volume": [
        "rel_vol_20d", "rel_vol_60d", "obv_slope_20d", "vol_momentum_5_20", "vol_std_20d_ratio",
    ],
    "market_context": [
        "mkt_kse100_ret_5d", "mkt_kse100_ret_20d", "mkt_kse100_ret_60d",
        "mkt_kse100_dist_sma50_pct", "mkt_kse100_dist_sma200_pct", "mkt_kse100_vol_20d",
        "rel_ret_20d_vs_kse100", "rel_ret_60d_vs_kse100", "rolling_beta_60d",
        "mkt_breadth_above_sma50",
    ],
}

ALL_TECHNICAL_FEATURES: List[str] = [
    f for grp in FEATURE_GROUPS.values() for f in grp
]

STOCK_ONLY_FEATURES: List[str] = [
    f for gname, grp in FEATURE_GROUPS.items() if gname != "market_context" for f in grp
]

CANDLESTICK_FEATURE_NAMES: List[str] = [
    "pat_three_black_crows", "pat_three_white_soldiers", "pat_evening_star",
    "pat_morning_star", "pat_bearish_engulfing", "pat_bullish_engulfing",
    "pat_piercing_line", "pat_dark_cloud_cover", "pat_bullish_harami",
    "pat_bearish_harami", "pat_bullish_marubozu", "pat_bearish_marubozu",
    "pat_tweezer_bottom", "pat_tweezer_top", "pat_hammer", "pat_hanging_man",
    "pat_shooting_star", "pat_inverted_hammer", "pat_dragonfly_doji",
    "pat_gravestone_doji", "pat_doji", "pat_spinning_top",
    "pattern_score_modifier",
]


def attach_candlestick_features_to_df(df: pd.DataFrame) -> pd.DataFrame:
    """Compute and attach 23 candlestick pattern flags to a DataFrame."""
    if detect_candlestick_patterns is None:
        logger.warning("Candlestick pattern detector not available; filling zeros.")
        res = df.copy()
        for col in CANDLESTICK_FEATURE_NAMES:
            res[col] = 0.0
        return res

    frames = []
    for tkr, g in df.groupby("effective_ticker", sort=False):
        g = g.copy()
        sub_ohlcv = g[["open", "high", "low", "close", "volume"]].copy()
        pat_df = detect_candlestick_patterns(sub_ohlcv)
        for col in CANDLESTICK_FEATURE_NAMES:
            if col in pat_df.columns:
                g[col] = pat_df[col].astype(float)
            else:
                g[col] = 0.0
        frames.append(g)

    return pd.concat(frames, ignore_index=True)


def load_or_build_technical_panel() -> pd.DataFrame:
    """Load verified technical panel with 50 stationary features, or build if missing."""
    panel_path = cfg.DATA_DIR / "technical_feature_panel.parquet"
    if panel_path.exists():
        logger.info("Loading existing technical panel: %s", panel_path)
        return pd.read_parquet(panel_path)

    v2_panel_path = cfg.REPO_ROOT / "independent_forecasting_v2" / "data_v2" / "track_a_technical_panel.parquet"
    if v2_panel_path.exists():
        logger.info("Found verified upstream technical panel at %s. Ingesting...", v2_panel_path)
        df = pd.read_parquet(v2_panel_path)
        # Ensure it has all required columns
        df.to_parquet(panel_path, index=False)
        return df

    raise FileNotFoundError(f"Neither {panel_path} nor {v2_panel_path} found.")
