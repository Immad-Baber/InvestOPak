"""Technical Analysis Feature Engineering for InvestOPak Module 1.

Computes mathematical technical indicators from historical OHLCV candles without
using future data. Indicators are calculated as of prediction day close.
Also provides the independent 0-100 Technical Score for reporting (kept separate from ML features).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger("investopak.module1.technical")


def _rma(s: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing (Running Moving Average)."""
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def compute_technical_features(df: pd.DataFrame) -> Tuple[pd.DataFrame, List[str]]:
    """Compute mathematical technical indicators.
    
    Returns:
        (DataFrame with technical feature columns, list of technical feature column names)
    """
    if df.empty or len(df) < 15:
        return df.copy(), []

    out = df.copy()
    c = out["close"].astype(float)
    h = out["high"].astype(float)
    l = out["low"].astype(float)
    o = out["open"].astype(float)
    v = out["volume"].astype(float).fillna(0.0)

    features: List[str] = []

    # 1. Moving Averages (Trend)
    out["tech_sma_20"] = c.rolling(20, min_periods=5).mean()
    out["tech_sma_50"] = c.rolling(50, min_periods=10).mean()
    out["tech_sma_200"] = c.rolling(200, min_periods=20).mean()

    out["tech_ema_12"] = c.ewm(span=12, adjust=False, min_periods=5).mean()
    out["tech_ema_20"] = c.ewm(span=20, adjust=False, min_periods=5).mean()
    out["tech_ema_26"] = c.ewm(span=26, adjust=False, min_periods=10).mean()
    out["tech_ema_50"] = c.ewm(span=50, adjust=False, min_periods=15).mean()
    out["tech_ema_200"] = c.ewm(span=200, adjust=False, min_periods=20).mean()

    # Price to Moving Average Distance ratios (%)
    out["tech_dist_ema20_pct"] = ((c - out["tech_ema_20"]) / out["tech_ema_20"] * 100.0).fillna(0.0)
    out["tech_dist_ema50_pct"] = ((c - out["tech_ema_50"]) / out["tech_ema_50"] * 100.0).fillna(0.0)
    out["tech_dist_ema200_pct"] = ((c - out["tech_ema_200"]) / out["tech_ema_200"] * 100.0).fillna(0.0)
    out["tech_ema20_over_ema50"] = (out["tech_ema_20"] / out["tech_ema_50"].replace(0, np.nan) - 1.0).fillna(0.0)
    out["tech_ema50_over_ema200"] = (out["tech_ema_50"] / out["tech_ema_200"].replace(0, np.nan) - 1.0).fillna(0.0)

    features.extend([
        "tech_dist_ema20_pct", "tech_dist_ema50_pct", "tech_dist_ema200_pct",
        "tech_ema20_over_ema50", "tech_ema50_over_ema200"
    ])

    # 2. MACD (12, 26, 9)
    out["tech_macd_line"] = out["tech_ema_12"] - out["tech_ema_26"]
    out["tech_macd_signal"] = out["tech_macd_line"].ewm(span=9, adjust=False, min_periods=1).mean()
    out["tech_macd_hist"] = out["tech_macd_line"] - out["tech_macd_signal"]
    out["tech_macd_hist_pct"] = (out["tech_macd_hist"] / c.replace(0, np.nan) * 100.0).fillna(0.0)

    features.extend(["tech_macd_line", "tech_macd_signal", "tech_macd_hist", "tech_macd_hist_pct"])

    # 3. RSI (14)
    delta = c.diff()
    gain = _rma(delta.clip(lower=0), 14)
    loss = _rma((-delta).clip(lower=0), 14)
    rs = gain / loss.replace(0, np.nan)
    rsi_series = 100.0 - (100.0 / (1.0 + rs))
    rsi_series[(loss == 0) & gain.notna()] = 100.0
    out["tech_rsi_14"] = rsi_series.fillna(50.0)

    features.append("tech_rsi_14")

    # 4. Bollinger Bands (20, 2.0 std)
    bb_mid = out["tech_sma_20"]
    bb_std = c.rolling(20, min_periods=5).std(ddof=0).fillna(0.0)
    bb_upper = bb_mid + 2.0 * bb_std
    bb_lower = bb_mid - 2.0 * bb_std
    bb_range = (bb_upper - bb_lower).replace(0, np.nan)

    out["tech_bb_pctb"] = ((c - bb_lower) / bb_range).fillna(0.5)
    out["tech_bb_bandwidth"] = (bb_range / bb_mid.replace(0, np.nan)).fillna(0.0)

    features.extend(["tech_bb_pctb", "tech_bb_bandwidth"])

    # 5. ATR (14) and Volatility
    prev_close = c.shift(1).fillna(c)
    tr = pd.concat([
        (h - l),
        (h - prev_close).abs(),
        (l - prev_close).abs()
    ], axis=1).max(axis=1)
    atr = _rma(tr, 14).fillna(tr)
    out["tech_atr_14"] = atr
    out["tech_atr_pct"] = (atr / c.replace(0, np.nan) * 100.0).fillna(0.0)

    # Historical log-return standard deviation (10d, 20d)
    log_ret = np.log(c / c.shift(1).replace(0, np.nan)).fillna(0.0)
    out["tech_hist_vol_10d"] = (log_ret.rolling(10, min_periods=3).std() * np.sqrt(252) * 100.0).fillna(0.0)
    out["tech_hist_vol_20d"] = (log_ret.rolling(20, min_periods=5).std() * np.sqrt(252) * 100.0).fillna(0.0)

    features.extend(["tech_atr_pct", "tech_hist_vol_10d", "tech_hist_vol_20d"])

    # 6. ADX (14)
    up = h.diff()
    down = -l.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    atr_smooth = _rma(tr, 14).replace(0, np.nan)
    plus_di = (100.0 * _rma(plus_dm, 14) / atr_smooth).fillna(0.0)
    minus_di = (100.0 * _rma(minus_dm, 14) / atr_smooth).fillna(0.0)
    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = (100.0 * (plus_di - minus_di).abs() / di_sum).fillna(0.0)
    out["tech_adx_14"] = _rma(dx, 14).fillna(0.0)
    out["tech_plus_di"] = plus_di
    out["tech_minus_di"] = minus_di

    features.extend(["tech_adx_14", "tech_plus_di", "tech_minus_di"])

    # 7. Stochastic Oscillator (14, 3)
    ll_14 = l.rolling(14, min_periods=1).min()
    hh_14 = h.rolling(14, min_periods=1).max()
    stoch_range = (hh_14 - ll_14).replace(0, np.nan)
    stoch_k = (100.0 * (c - ll_14) / stoch_range).fillna(50.0)
    out["tech_stoch_k"] = stoch_k
    out["tech_stoch_d"] = stoch_k.rolling(3, min_periods=1).mean().fillna(50.0)

    features.extend(["tech_stoch_k", "tech_stoch_d"])

    # 8. Volume Features & OBV
    vol_sma20 = v.rolling(20, min_periods=5).mean().replace(0, np.nan)
    out["tech_vol_ratio_20d"] = (v / vol_sma20).fillna(1.0)

    direction = np.sign(c.diff()).fillna(0.0)
    obv = (direction * v).cumsum()
    out["tech_obv"] = obv
    # Normalized OBV 20-day slope
    out["tech_obv_slope_20d"] = (obv - obv.shift(20)).fillna(0.0) / (vol_sma20.fillna(1.0) * 20.0 + 1.0)

    features.extend(["tech_vol_ratio_20d", "tech_obv_slope_20d"])

    # 9. Past Multi-Horizon Momentum Log-Returns
    out["tech_ret_5d"] = (c.pct_change(5) * 100.0).fillna(0.0)
    out["tech_ret_10d"] = (c.pct_change(10) * 100.0).fillna(0.0)
    out["tech_ret_20d"] = (c.pct_change(20) * 100.0).fillna(0.0)

    features.extend(["tech_ret_5d", "tech_ret_10d", "tech_ret_20d"])

    return out, features


def compute_independent_technical_score(row: pd.Series) -> Dict[str, Any]:
    """Compute the transparent 0-100 Technical Score for independent reporting.
    
    Pillars:
    - Trend (Max 35)
    - Momentum (Max 25)
    - Volatility & Strength (Max 20)
    - Volume Flow (Max 20)
    """
    trend = 0.0
    c = float(row.get("close", 0.0))
    ema20 = float(row.get("tech_ema_20", c))
    ema50 = float(row.get("tech_ema_50", c))
    ema200 = float(row.get("tech_ema_200", c))

    if c > ema20: trend += 8.0
    if c > ema50: trend += 9.0
    if c > ema200: trend += 10.0
    if ema20 > ema50: trend += 4.0
    if ema50 > ema200: trend += 4.0
    trend = min(35.0, trend)

    momentum = 0.0
    rsi = float(row.get("tech_rsi_14", 50.0))
    if 50.0 <= rsi <= 70.0: momentum += 12.0
    elif 40.0 <= rsi < 50.0: momentum += 6.0
    elif rsi > 70.0: momentum += 7.0  # overbought momentum

    macd_hist = float(row.get("tech_macd_hist", 0.0))
    if macd_hist > 0: momentum += 8.0

    stoch_k = float(row.get("tech_stoch_k", 50.0))
    if 30.0 <= stoch_k <= 80.0: momentum += 5.0
    momentum = min(25.0, momentum)

    volatility = 0.0
    adx = float(row.get("tech_adx_14", 0.0))
    plus_di = float(row.get("tech_plus_di", 0.0))
    minus_di = float(row.get("tech_minus_di", 0.0))
    if adx > 25.0 and plus_di > minus_di: volatility += 12.0
    elif adx > 20.0: volatility += 6.0

    bb_pctb = float(row.get("tech_bb_pctb", 0.5))
    if 0.2 <= bb_pctb <= 0.8: volatility += 8.0
    volatility = min(20.0, volatility)

    volume = 0.0
    vol_ratio = float(row.get("tech_vol_ratio_20d", 1.0))
    if vol_ratio > 1.2: volume += 10.0
    elif vol_ratio >= 0.8: volume += 6.0

    obv_slope = float(row.get("tech_obv_slope_20d", 0.0))
    if obv_slope > 0: volume += 10.0
    volume = min(20.0, volume)

    total = round(trend + momentum + volatility + volume, 1)
    rating = "Bullish" if total >= 65.0 else ("Bearish" if total <= 40.0 else "Neutral")

    return {
        "technical_score": total,
        "rating": rating,
        "stance": rating.upper(),
        "subscores": {
            "trend": round(trend, 1),
            "momentum": round(momentum, 1),
            "volatility": round(volatility, 1),
            "volume": round(volume, 1)
        }
    }


class TechnicalFeatureExtractor:
    """Object-oriented adapter for technical indicator feature extraction."""

    def __init__(self):
        self.feature_columns: List[str] = []

    def compute_features(self, df: pd.DataFrame) -> pd.DataFrame:
        df_out, cols = compute_technical_features(df)
        self.feature_columns = cols
        return df_out[cols] if cols else df_out

    def compute_independent_score(self, df_or_row: Any) -> Dict[str, Any]:
        if isinstance(df_or_row, pd.DataFrame):
            df_feats, _ = compute_technical_features(df_or_row)
            row = df_feats.iloc[-1]
        else:
            row = df_or_row
        return compute_independent_technical_score(row)

