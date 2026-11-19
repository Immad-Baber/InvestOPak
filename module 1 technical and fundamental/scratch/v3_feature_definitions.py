"""Dataset builder and feature engineering pipeline for V3 Retraining."""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger("investopak.v3_builder")

def compute_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute 21 stationary technical indicators using authentic raw prices."""
    out = df.copy()
    close = out["raw_close"]
    high = out["raw_high"]
    low = out["raw_low"]
    open_p = out["raw_open"]
    vol = out["volume"]

    # Moving averages
    ema20 = close.ewm(span=20, adjust=False).mean()
    ema50 = close.ewm(span=50, adjust=False).mean()
    ema200 = close.ewm(span=200, adjust=False).mean()

    out["tech_dist_ema20_pct"] = ((close / ema20 - 1.0) * 100.0).clip(-50, 100)
    out["tech_dist_ema50_pct"] = ((close / ema50 - 1.0) * 100.0).clip(-60, 150)
    out["tech_dist_ema200_pct"] = ((close / ema200 - 1.0) * 100.0).clip(-70, 200)
    out["tech_ema20_over_ema50"] = ((ema20 / ema50 - 1.0) * 100.0).clip(-30, 50)
    out["tech_ema50_over_ema200"] = ((ema50 / ema200 - 1.0) * 100.0).clip(-40, 60)

    # Momentum / Returns
    out["tech_ret_5d"] = ((close / close.shift(5) - 1.0) * 100.0).clip(-50, 100)
    out["tech_ret_10d"] = ((close / close.shift(10) - 1.0) * 100.0).clip(-60, 150)
    out["tech_ret_20d"] = ((close / close.shift(20) - 1.0) * 100.0).clip(-70, 200)

    # Volatility / ATR
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()
    out["tech_atr_pct"] = ((atr14 / close) * 100.0).clip(0, 30)

    # Historical volatility
    log_ret = np.log(close / close.shift(1).replace(0, np.nan)).fillna(0)
    out["tech_hist_vol_10d"] = (log_ret.rolling(10).std() * np.sqrt(252) * 100.0).clip(0, 200)
    out["tech_hist_vol_20d"] = (log_ret.rolling(20).std() * np.sqrt(252) * 100.0).clip(0, 200)

    # Bollinger Bands
    sma20 = close.rolling(20).mean()
    std20 = close.rolling(20).std()
    upper = sma20 + 2 * std20
    lower = sma20 - 2 * std20
    out["tech_bb_bandwidth"] = (((upper - lower) / sma20) * 100.0).clip(0, 100)
    out["tech_bb_pctb"] = (((close - lower) / (upper - lower).replace(0, np.nan))).clip(-0.5, 1.5)

    # Volume ratio
    vol_sma20 = vol.rolling(20).mean()
    out["tech_vol_ratio_20d"] = (vol / vol_sma20.replace(0, np.nan)).clip(0, 20)

    # RSI 14
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["tech_rsi_14"] = (100.0 - (100.0 / (1.0 + rs))).fillna(50.0).clip(0, 100)

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal_line = macd_line.ewm(span=9, adjust=False).mean()
    out["tech_macd_hist_pct"] = (((macd_line - signal_line) / close) * 100.0).clip(-20, 20)

    # Stochastic %K and %D
    low14 = low.rolling(14).min()
    high14 = high.rolling(14).max()
    stoch_k = ((close - low14) / (high14 - low14).replace(0, np.nan) * 100.0).clip(0, 100)
    out["tech_stoch_k"] = stoch_k
    out["tech_stoch_d"] = stoch_k.rolling(3).mean().clip(0, 100)

    # Directional Movement (+DI, -DI, ADX)
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr_sum = tr.rolling(14).sum().replace(0, np.nan)
    plus_di = (pd.Series(plus_dm, index=out.index).rolling(14).sum() / tr_sum * 100.0).clip(0, 100)
    minus_di = (pd.Series(minus_dm, index=out.index).rolling(14).sum() / tr_sum * 100.0).clip(0, 100)
    dx = ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan) * 100.0).fillna(0)
    out["tech_plus_di"] = plus_di
    out["tech_minus_di"] = minus_di
    out["tech_adx_14"] = dx.rolling(14).mean().clip(0, 100)

    return out

TECH_COLS = [
    "tech_dist_ema20_pct", "tech_dist_ema50_pct", "tech_dist_ema200_pct",
    "tech_ema20_over_ema50", "tech_ema50_over_ema200",
    "tech_adx_14", "tech_plus_di", "tech_minus_di",
    "tech_rsi_14", "tech_macd_hist_pct", "tech_stoch_k", "tech_stoch_d",
    "tech_ret_5d", "tech_ret_10d", "tech_ret_20d",
    "tech_atr_pct", "tech_bb_pctb", "tech_bb_bandwidth",
    "tech_hist_vol_10d", "tech_hist_vol_20d", "tech_vol_ratio_20d"
]

FUND_COLS = [
    "fund_has_data", "fund_is_bank",
    "fund_pe_ratio", "fund_ps_ratio", "fund_net_margin_pct",
    "fund_yoy_rev_growth", "fund_yoy_ni_growth",
    "fund_days_since_filing", "fund_is_stale",
    "fund_has_balance_sheet", "fund_pb_ratio", "fund_roe_pct",
    "fund_roa_pct", "fund_debt_to_equity", "fund_ocf_to_ni"
]

COMBINED_COLS = TECH_COLS + FUND_COLS
