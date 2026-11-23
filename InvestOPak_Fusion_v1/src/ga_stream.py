"""Component 2: Genetic Algorithm Multi-Horizon Technical Indicator Stream.

Computes technical indicators across the genetic search space defined in backend/ga.py:
- Short-horizon parameters: RSI(9), MACD(8, 17, 9), EMA(10, 30), BB(14, 2.0), ATR(10)
- Medium-horizon parameters: RSI(14), MACD(12, 26, 9), EMA(20, 50), BB(20, 2.0), ATR(14)
- Long-horizon parameters: RSI(21), MACD(19, 39, 9), EMA(50, 200), BB(30, 2.0), ATR(20)
- Multi-horizon spreads & divergences: captures regime transitions and momentum curvature.
"""
from __future__ import annotations

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger("fusion.ga")


def _ema(s: pd.Series, span: int) -> pd.Series:
    """Exponential Moving Average."""
    return s.ewm(span=span, adjust=False, min_periods=span).mean()


def _wilder_rma(s: pd.Series, n: int) -> pd.Series:
    """Wilder's Running Moving Average."""
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def _rsi(close: pd.Series, n: int) -> pd.Series:
    """Relative Strength Index."""
    delta = close.diff()
    gain = _wilder_rma(delta.clip(lower=0), n)
    loss = _wilder_rma((-delta).clip(lower=0), n)
    rs = gain / loss.replace(0, np.nan)
    res = 100.0 - (100.0 / (1.0 + rs))
    res[(loss == 0) & gain.notna()] = 100.0
    return res


def _macd_hist(close: pd.Series, fast: int, slow: int, signal: int) -> pd.Series:
    """Normalized MACD Histogram."""
    line = _ema(close, fast) - _ema(close, slow)
    sig = line.ewm(span=signal, adjust=False, min_periods=signal).mean()
    hist = line - sig
    return (hist / close.replace(0, np.nan)) * 100.0


def _bb_pctb(close: pd.Series, period: int, std_mult: float = 2.0) -> pd.Series:
    """Bollinger Bands %B."""
    mid = close.rolling(period, min_periods=period).mean()
    std = close.rolling(period, min_periods=period).std()
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    denom = upper - lower
    return (close - lower) / denom.replace(0, np.nan)


def _atr_pct(high: pd.Series, low: pd.Series, close: pd.Series, period: int) -> pd.Series:
    """Average True Range as % of close."""
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = _wilder_rma(tr, period)
    return (atr / close.replace(0, np.nan)) * 100.0


def generate_ga_technical_features(df_stock: pd.DataFrame) -> pd.DataFrame:
    """Compute GA multi-horizon indicator family on a single stock's OHLCV series.
    
    Guarantees strict temporal causality: all rolling windows look backward only.
    """
    df = df_stock.copy().sort_values("trading_date").reset_index(drop=True)
    c = df["close"].astype(float)
    h = df["high"].astype(float)
    l = df["low"].astype(float)

    # 1. Multi-horizon RSIs
    rsi_s = _rsi(c, 9)
    rsi_m = _rsi(c, 14)
    rsi_l = _rsi(c, 21)

    df["ga_rsi_9"] = rsi_s
    df["ga_rsi_14"] = rsi_m
    df["ga_rsi_21"] = rsi_l
    df["ga_rsi_spread_s_m"] = rsi_s - rsi_m
    df["ga_rsi_spread_m_l"] = rsi_m - rsi_l

    # 2. Multi-horizon MACDs
    df["ga_macd_hist_short"] = _macd_hist(c, fast=8, slow=17, signal=9)
    df["ga_macd_hist_medium"] = _macd_hist(c, fast=12, slow=26, signal=9)
    df["ga_macd_hist_long"] = _macd_hist(c, fast=19, slow=39, signal=9)

    # 3. Multi-horizon EMA spreads
    ema_10 = _ema(c, 10)
    ema_30 = _ema(c, 30)
    ema_50 = _ema(c, 50)
    ema_200 = _ema(c, 200)

    df["ga_ema_spread_short"] = ((ema_10 - ema_30) / c) * 100.0
    df["ga_ema_spread_long"] = ((ema_50 - ema_200) / c) * 100.0

    # 4. Multi-horizon Bollinger %B
    df["ga_bb_pctb_short"] = _bb_pctb(c, period=14, std_mult=2.0)
    df["ga_bb_pctb_long"] = _bb_pctb(c, period=30, std_mult=2.0)

    # 5. Multi-horizon ATR %
    df["ga_atr_pct_short"] = _atr_pct(h, l, c, period=10)
    df["ga_atr_pct_long"] = _atr_pct(h, l, c, period=20)

    feature_cols = [
        "ga_rsi_9",
        "ga_rsi_14",
        "ga_rsi_21",
        "ga_rsi_spread_s_m",
        "ga_rsi_spread_m_l",
        "ga_macd_hist_short",
        "ga_macd_hist_medium",
        "ga_macd_hist_long",
        "ga_ema_spread_short",
        "ga_ema_spread_long",
        "ga_bb_pctb_short",
        "ga_bb_pctb_long",
        "ga_atr_pct_short",
        "ga_atr_pct_long",
    ]

    return df[["effective_ticker", "trading_date"] + feature_cols]
