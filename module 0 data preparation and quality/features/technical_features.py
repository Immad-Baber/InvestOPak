"""Category B — Technical Feature Extraction (Strictly Causal, Warm-Up Preserving).

Computes clean, reproducible, post-close technical indicators directly from Module 0's
cleaned OHLCV dataset without modifying InvestOPak's existing `indicators.py`.

Strict anti-leakage rules:
- Every rolling window uses strictly causal lookback (`t` uses only `<= t`).
- Warm-up periods are explicitly preserved as `NaN` (NEVER backfilled with future values
  or distorted with `min_periods=1` on 20/50/200-day SMAs).
- Exposes explicit `available_from_timestamp` (`POST_CLOSE`, `15:30:00+05:00`) and
  `is_warmup_complete` indicator.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

TECHNICAL_FEATURE_COLUMNS: List[str] = [
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "momentum_10d",
    "volatility_20d",
    "sma_20",
    "sma_50",
    "sma_200",
    "ema_12",
    "ema_20",
    "ema_26",
    "ema_50",
    "dist_sma_20_pct",
    "dist_sma_50_pct",
    "dist_sma_200_pct",
    "dist_ema_20_pct",
    "rsi_14",
    "macd_line",
    "macd_signal",
    "macd_diff",
    "bb_middle",
    "bb_upper",
    "bb_lower",
    "bb_position",
    "atr_14",
    "obv",
    "volume_ratio_20d",
]


def _compute_ticker_technicals(g: pd.DataFrame) -> pd.DataFrame:
    df = g.sort_values("trading_date").copy()
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    vol = df["volume"].astype(float)
    prev_close = close.shift(1)

    # Returns & momentum
    df["ret_1d"] = close.pct_change(1)
    df["ret_5d"] = close.pct_change(5)
    df["ret_20d"] = close.pct_change(20)
    df["momentum_10d"] = close / close.shift(10) - 1.0
    df["volatility_20d"] = df["ret_1d"].rolling(20, min_periods=20).std()

    # Strictly warm-up-preserving SMAs (min_periods == window!)
    df["sma_20"] = close.rolling(20, min_periods=20).mean()
    df["sma_50"] = close.rolling(50, min_periods=50).mean()
    df["sma_200"] = close.rolling(200, min_periods=200).mean()

    # Causal EMAs with explicit warm-up min_periods
    df["ema_12"] = close.ewm(span=12, adjust=False, min_periods=12).mean()
    df["ema_20"] = close.ewm(span=20, adjust=False, min_periods=20).mean()
    df["ema_26"] = close.ewm(span=26, adjust=False, min_periods=26).mean()
    df["ema_50"] = close.ewm(span=50, adjust=False, min_periods=50).mean()

    # Relative distances
    df["dist_sma_20_pct"] = (close - df["sma_20"]) / df["sma_20"].replace(0, np.nan)
    df["dist_sma_50_pct"] = (close - df["sma_50"]) / df["sma_50"].replace(0, np.nan)
    df["dist_sma_200_pct"] = (close - df["sma_200"]) / df["sma_200"].replace(0, np.nan)
    df["dist_ema_20_pct"] = (close - df["ema_20"]) / df["ema_20"].replace(0, np.nan)

    # Wilder RSI-14 (strictly warm-up preserved for first 14 periods)
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # When avg_loss == 0 and avg_gain > 0 -> RSI = 100; when both 0 -> RSI = 50
    rsi = np.where((avg_loss == 0) & (avg_gain > 0), 100.0, rsi)
    rsi = np.where((avg_loss == 0) & (avg_gain == 0), 50.0, rsi)
    df["rsi_14"] = pd.Series(rsi, index=df.index).where(avg_gain.notna())

    # MACD (12, 26, 9)
    df["macd_line"] = df["ema_12"] - df["ema_26"]
    df["macd_signal"] = df["macd_line"].ewm(span=9, adjust=False, min_periods=9).mean()
    df["macd_diff"] = df["macd_line"] - df["macd_signal"]

    # Bollinger Bands (20, 2)
    bb_mid = df["sma_20"]
    bb_std = close.rolling(20, min_periods=20).std(ddof=0)
    df["bb_middle"] = bb_mid
    df["bb_upper"] = bb_mid + 2.0 * bb_std
    df["bb_lower"] = bb_mid - 2.0 * bb_std
    band_w = (df["bb_upper"] - df["bb_lower"]).replace(0, np.nan)
    df["bb_position"] = (close - df["bb_lower"]) / band_w

    # ATR-14 (True Range using strictly causal prev_close)
    tr1 = (high - low).abs()
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    # Only valid when true range inputs exist
    df["atr_14"] = tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()

    # OBV (On-Balance Volume)
    direction = np.sign(delta.fillna(0.0))
    df["obv"] = (direction * vol.fillna(0.0)).cumsum()

    # Volume ratio vs causal 20-day rolling mean
    vol_ma20 = vol.rolling(20, min_periods=20).mean().replace(0, np.nan)
    df["volume_ratio_20d"] = vol / vol_ma20

    # Replace any inadvertent inf with NaN and record warm-up completion flags
    for col in TECHNICAL_FEATURE_COLUMNS:
        df[col] = pd.to_numeric(df[col], errors="coerce").replace([np.inf, -np.inf], np.nan)

    df["is_warmup_complete_20d"] = df["sma_20"].notna() & df["rsi_14"].notna() & df["atr_14"].notna()
    df["is_warmup_complete_200d"] = df["sma_200"].notna()
    return df


def compute_clean_technical_features(cleaned_ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Compute standardized, leak-free, warm-up-preserving technical features for all tickers."""
    if cleaned_ohlcv.empty:
        return pd.DataFrame()

    key_col = "effective_ticker" if "effective_ticker" in cleaned_ohlcv.columns else "symbol"
    parts = [_compute_ticker_technicals(g) for _, g in cleaned_ohlcv.groupby(key_col, sort=False)]
    out = pd.concat(parts, ignore_index=True)
    return out
