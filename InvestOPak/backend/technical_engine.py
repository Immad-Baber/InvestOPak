"""InvestOPak Technical Analysis Engine.

Provides mathematical technical indicator calculations, 20 candlestick pattern
recognitions, and an independent transparent 0-100 Technical Score with granular
subscore breakdowns and explanations.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger("investopak.technical")


def _rma(s: pd.Series, n: int) -> pd.Series:
    """Wilder's smoothing (Running Moving Average)."""
    return s.ewm(alpha=1.0 / n, adjust=False, min_periods=n).mean()


def calculate_technical_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Compute comprehensive technical indicators aligned with the input price DataFrame.
    
    Expects columns: ['open', 'high', 'low', 'close', 'volume'].
    Returns a new DataFrame containing all indicators as aligned Series.
    """
    if df.empty or len(df) < 5:
        return df.copy()

    out = df.copy()
    c = out["close"].astype(float)
    h = out["high"].astype(float)
    l = out["low"].astype(float)
    o = out["open"].astype(float)
    v = out["volume"].astype(float).fillna(0.0)

    # 1. Moving Averages (SMA & EMA)
    out["sma_20"] = c.rolling(20, min_periods=20).mean()
    out["sma_50"] = c.rolling(50, min_periods=50).mean()
    out["sma_200"] = c.rolling(200, min_periods=200).mean()

    out["ema_12"] = c.ewm(span=12, adjust=False, min_periods=12).mean()
    out["ema_20"] = c.ewm(span=20, adjust=False, min_periods=20).mean()
    out["ema_26"] = c.ewm(span=26, adjust=False, min_periods=26).mean()
    out["ema_50"] = c.ewm(span=50, adjust=False, min_periods=50).mean()
    out["ema_200"] = c.ewm(span=200, adjust=False, min_periods=200).mean()

    # 2. MACD (12, 26, 9)
    out["macd_line"] = out["ema_12"] - out["ema_26"]
    out["macd_signal"] = out["macd_line"].ewm(span=9, adjust=False, min_periods=1).mean()
    out["macd_hist"] = out["macd_line"] - out["macd_signal"]

    # 3. RSI (14)
    delta = c.diff()
    gain = _rma(delta.clip(lower=0), 14)
    loss = _rma((-delta).clip(lower=0), 14)
    rs = gain / loss.replace(0, np.nan)
    rsi_series = 100 - (100 / (1 + rs))
    rsi_series[(loss == 0) & gain.notna()] = 100.0
    out["rsi_14"] = rsi_series.fillna(50.0)

    # 4. Bollinger Bands (20, 2.0 std)
    bb_mid = out["sma_20"]
    bb_std = c.rolling(20, min_periods=1).std(ddof=0).fillna(0.0)
    out["bb_upper"] = bb_mid + 2.0 * bb_std
    out["bb_lower"] = bb_mid - 2.0 * bb_std
    out["bb_mid"] = bb_mid
    bb_range = (out["bb_upper"] - out["bb_lower"]).replace(0, np.nan)
    out["bb_pctb"] = ((c - out["bb_lower"]) / bb_range).fillna(0.5)
    out["bb_bandwidth"] = ((out["bb_upper"] - out["bb_lower"]) / bb_mid.replace(0, np.nan)).fillna(0.0)

    # 5. ATR (14)
    prev_close = c.shift(1).fillna(c)
    tr = pd.concat([
        (h - l),
        (h - prev_close).abs(),
        (l - prev_close).abs()
    ], axis=1).max(axis=1)
    out["atr_14"] = _rma(tr, 14).fillna(tr)
    out["atr_pct"] = (out["atr_14"] / c.replace(0, np.nan) * 100.0).fillna(0.0)

    # 6. ADX (14)
    up = h.diff()
    down = -l.diff()
    plus_dm = pd.Series(np.where((up > down) & (up > 0), up, 0.0), index=df.index)
    minus_dm = pd.Series(np.where((down > up) & (down > 0), down, 0.0), index=df.index)
    atr_smooth = _rma(tr, 14).replace(0, np.nan)
    plus_di = (100 * _rma(plus_dm, 14) / atr_smooth).fillna(0.0)
    minus_di = (100 * _rma(minus_dm, 14) / atr_smooth).fillna(0.0)
    di_sum = (plus_di + minus_di).replace(0, np.nan)
    dx = (100 * (plus_di - minus_di).abs() / di_sum).fillna(0.0)
    out["adx_14"] = _rma(dx, 14).fillna(0.0)
    out["plus_di"] = plus_di
    out["minus_di"] = minus_di

    # 7. Stochastic Oscillator (14, 3)
    ll_14 = l.rolling(14, min_periods=1).min()
    hh_14 = h.rolling(14, min_periods=1).max()
    stoch_range = (hh_14 - ll_14).replace(0, np.nan)
    out["stoch_k"] = (100 * (c - ll_14) / stoch_range).fillna(50.0)
    out["stoch_d"] = out["stoch_k"].rolling(3, min_periods=1).mean().fillna(50.0)

    # 8. On-Balance Volume (OBV)
    direction = np.sign(c.diff().fillna(0.0))
    out["obv"] = (direction * v).cumsum()
    out["obv_ema20"] = out["obv"].ewm(span=20, adjust=False, min_periods=1).mean()

    # 9. Volume Dynamics
    out["volume_sma20"] = v.rolling(20, min_periods=1).mean()
    out["volume_ratio"] = (v / out["volume_sma20"].replace(0, np.nan)).fillna(1.0)

    # 10. Historical Percentage Returns
    out["return_1d"] = c.pct_change(1).fillna(0.0) * 100.0
    out["return_5d"] = c.pct_change(5).fillna(0.0) * 100.0
    out["return_20d"] = c.pct_change(20).fillna(0.0) * 100.0

    return out


def detect_candlestick_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized and sequential detection for 20 candlestick patterns.
    
    Returns a DataFrame with binary indicator columns for each of the 20 patterns,
    plus pattern_score_modifier and active_pattern_names.
    """
    n = len(df)
    cols = [
        "pat_three_black_crows", "pat_three_white_soldiers", "pat_evening_star",
        "pat_morning_star", "pat_bearish_engulfing", "pat_bullish_engulfing",
        "pat_piercing_line", "pat_dark_cloud_cover", "pat_bullish_harami",
        "pat_bearish_harami", "pat_bullish_marubozu", "pat_bearish_marubozu",
        "pat_tweezer_bottom", "pat_tweezer_top", "pat_hammer", "pat_hanging_man",
        "pat_shooting_star", "pat_inverted_hammer", "pat_dragonfly_doji",
        "pat_gravestone_doji", "pat_doji", "pat_spinning_top"
    ]
    res = pd.DataFrame(0, index=df.index, columns=cols)
    res["pattern_score_modifier"] = 0.0
    res["active_pattern_name"] = "None"
    res["active_pattern_type"] = "neutral"

    if n < 3:
        return res

    o = df["open"].to_numpy(dtype=float)
    h = df["high"].to_numpy(dtype=float)
    l = df["low"].to_numpy(dtype=float)
    c = df["close"].to_numpy(dtype=float)

    for i in range(2, n):
        c0, c1, c2 = c[i - 2], c[i - 1], c[i]
        o0, o1, o2 = o[i - 2], o[i - 1], o[i]
        h1, h2 = h[i - 1], h[i]
        l1, l2 = l[i - 1], l[i]

        range2 = max(0.001, h2 - l2)
        body2 = abs(c2 - o2)
        is_green2 = c2 >= o2
        is_red2 = c2 < o2
        upper_wick2 = max(0.0, h2 - max(o2, c2))
        lower_wick2 = max(0.0, min(o2, c2) - l2)

        range1 = max(0.001, h1 - l1)
        body1 = abs(c1 - o1)
        is_green1 = c1 >= o1
        is_red1 = c1 < o1
        upper_wick1 = max(0.0, h1 - max(o1, c1))
        lower_wick1 = max(0.0, min(o1, c1) - l1)

        is_green0 = c0 >= o0
        is_red0 = c0 < o0

        active_names = []
        active_types = []
        total_mod = 0.0

        # 1. Three Black Crows
        if (is_red0 and is_red1 and is_red2 and
            c2 < c1 < c0 and
            o2 <= (o1 * 1.002) and o2 >= (c1 * 0.99) and
            o1 <= (o0 * 1.002) and o1 >= (c0 * 0.99)):
            res.iat[i, res.columns.get_loc("pat_three_black_crows")] = 1
            active_names.append("Three Black Crows")
            active_types.append("bearish")
            total_mod -= 7.0

        # 2. Three White Soldiers
        if (is_green0 and is_green1 and is_green2 and
            c2 > c1 > c0 and
            o2 >= (o1 * 0.998) and o2 <= (c1 * 1.01) and
            o1 >= (o0 * 0.998) and o1 <= (c0 * 1.01)):
            res.iat[i, res.columns.get_loc("pat_three_white_soldiers")] = 1
            active_names.append("Three White Soldiers")
            active_types.append("bullish")
            total_mod += 7.0

        # 3. Evening Star
        if (is_green0 and (c0 - o0) > (h[i - 2] - l[i - 2]) * 0.35 and
            body1 < (c0 - o0) * 0.4 and
            is_red2 and c2 < ((o0 + c0) / 2.0)):
            res.iat[i, res.columns.get_loc("pat_evening_star")] = 1
            active_names.append("Evening Star")
            active_types.append("bearish")
            total_mod -= 6.0

        # 4. Morning Star
        if (is_red0 and (o0 - c0) > (h[i - 2] - l[i - 2]) * 0.35 and
            body1 < (o0 - c0) * 0.4 and
            is_green2 and c2 > ((o0 + c0) / 2.0)):
            res.iat[i, res.columns.get_loc("pat_morning_star")] = 1
            active_names.append("Morning Star")
            active_types.append("bullish")
            total_mod += 6.0

        # 5. Bearish Engulfing
        if (is_green1 and is_red2 and o2 >= (c1 * 0.995) and c2 <= (o1 * 1.005) and
            body2 > body1 and body2 >= (range2 * 0.2)):
            res.iat[i, res.columns.get_loc("pat_bearish_engulfing")] = 1
            active_names.append("Bearish Engulfing")
            active_types.append("bearish")
            total_mod -= 5.0

        # 6. Bullish Engulfing
        if (is_red1 and is_green2 and o2 <= (c1 * 1.005) and c2 >= (o1 * 0.995) and
            body2 > body1 and body2 >= (range2 * 0.2)):
            res.iat[i, res.columns.get_loc("pat_bullish_engulfing")] = 1
            active_names.append("Bullish Engulfing")
            active_types.append("bullish")
            total_mod += 5.0

        # 7. Piercing Line
        if (is_red1 and is_green2 and o2 <= (c1 * 1.002) and
            c2 > (o1 + c1) / 2.0 and c2 < o1):
            res.iat[i, res.columns.get_loc("pat_piercing_line")] = 1
            active_names.append("Piercing Line")
            active_types.append("bullish")
            total_mod += 4.0

        # 8. Dark Cloud Cover
        if (is_green1 and is_red2 and o2 >= (c1 * 0.998) and
            c2 < (o1 + c1) / 2.0 and c2 > o1):
            res.iat[i, res.columns.get_loc("pat_dark_cloud_cover")] = 1
            active_names.append("Dark Cloud Cover")
            active_types.append("bearish")
            total_mod -= 4.0

        # 9. Bullish Harami
        if (is_red1 and is_green2 and o2 >= (c1 * 0.998) and c2 <= (o1 * 1.002) and
            body2 < (body1 * 0.65)):
            res.iat[i, res.columns.get_loc("pat_bullish_harami")] = 1
            active_names.append("Bullish Harami")
            active_types.append("bullish")
            total_mod += 3.0

        # 10. Bearish Harami
        if (is_green1 and is_red2 and o2 <= (c1 * 1.002) and c2 >= (o1 * 0.998) and
            body2 < (body1 * 0.65)):
            res.iat[i, res.columns.get_loc("pat_bearish_harami")] = 1
            active_names.append("Bearish Harami")
            active_types.append("bearish")
            total_mod -= 3.0

        # 11. Bullish Marubozu
        if is_green2 and body2 >= (0.85 * range2) and range2 > 0:
            res.iat[i, res.columns.get_loc("pat_bullish_marubozu")] = 1
            active_names.append("Bullish Marubozu")
            active_types.append("bullish")
            total_mod += 5.0

        # 12. Bearish Marubozu
        if is_red2 and body2 >= (0.85 * range2) and range2 > 0:
            res.iat[i, res.columns.get_loc("pat_bearish_marubozu")] = 1
            active_names.append("Bearish Marubozu")
            active_types.append("bearish")
            total_mod -= 5.0

        # 13. Tweezer Bottom
        if (is_red1 and is_green2 and abs(l1 - l2) <= (range2 * 0.05) and
            lower_wick2 >= (0.25 * range2) and lower_wick1 >= (0.25 * range1)):
            res.iat[i, res.columns.get_loc("pat_tweezer_bottom")] = 1
            active_names.append("Tweezer Bottom")
            active_types.append("bullish")
            total_mod += 4.0

        # 14. Tweezer Top
        if (is_green1 and is_red2 and abs(h1 - h2) <= (range2 * 0.05) and
            upper_wick2 >= (0.25 * range2) and upper_wick1 >= (0.25 * range1)):
            res.iat[i, res.columns.get_loc("pat_tweezer_top")] = 1
            active_names.append("Tweezer Top")
            active_types.append("bearish")
            total_mod -= 4.0

        # 15. Hammer / Hanging Man
        if (lower_wick2 >= (2.0 * body2) and upper_wick2 <= (0.25 * range2) and
            body2 >= (0.08 * range2)):
            is_after_up = c1 > c0
            if is_after_up:
                res.iat[i, res.columns.get_loc("pat_hanging_man")] = 1
                active_names.append("Hanging Man")
                active_types.append("bearish")
                total_mod -= 3.0
            else:
                res.iat[i, res.columns.get_loc("pat_hammer")] = 1
                active_names.append("Hammer")
                active_types.append("bullish")
                total_mod += 4.0

        # 16. Inverted Hammer / Shooting Star
        if (upper_wick2 >= (2.0 * body2) and lower_wick2 <= (0.25 * range2) and
            body2 >= (0.08 * range2)):
            is_after_up = c1 > c0
            if is_after_up:
                res.iat[i, res.columns.get_loc("pat_shooting_star")] = 1
                active_names.append("Shooting Star")
                active_types.append("bearish")
                total_mod -= 4.0
            else:
                res.iat[i, res.columns.get_loc("pat_inverted_hammer")] = 1
                active_names.append("Inverted Hammer")
                active_types.append("bullish")
                total_mod += 3.0

        # 17. Dragonfly Doji
        if body2 <= (0.05 * range2) and lower_wick2 >= (0.7 * range2) and range2 > 0:
            res.iat[i, res.columns.get_loc("pat_dragonfly_doji")] = 1
            active_names.append("Dragonfly Doji")
            active_types.append("bullish")
            total_mod += 3.0

        # 18. Gravestone Doji
        if body2 <= (0.05 * range2) and upper_wick2 >= (0.7 * range2) and range2 > 0:
            res.iat[i, res.columns.get_loc("pat_gravestone_doji")] = 1
            active_names.append("Gravestone Doji")
            active_types.append("bearish")
            total_mod -= 3.0

        # 19. Standard Doji
        if body2 <= (0.08 * range2) and range2 > 0:
            res.iat[i, res.columns.get_loc("pat_doji")] = 1
            active_names.append("Doji")
            active_types.append("neutral")

        # 20. Spinning Top
        if (body2 > (0.08 * range2) and body2 <= (0.35 * range2) and
            upper_wick2 >= body2 and lower_wick2 >= body2):
            res.iat[i, res.columns.get_loc("pat_spinning_top")] = 1
            active_names.append("Spinning Top")
            active_types.append("neutral")

        if active_names:
            res.iat[i, res.columns.get_loc("active_pattern_name")] = ", ".join(active_names)
            has_bull = any(t == "bullish" for t in active_types)
            has_bear = any(t == "bearish" for t in active_types)
            if has_bull and has_bear:
                comb_type = "mixed"
            elif has_bull:
                comb_type = "bullish"
            elif has_bear:
                comb_type = "bearish"
            else:
                comb_type = "neutral"
            res.iat[i, res.columns.get_loc("active_pattern_type")] = comb_type
            res.iat[i, res.columns.get_loc("pattern_score_modifier")] = max(-7.0, min(7.0, total_mod))

    return res


def compute_technical_score(df: pd.DataFrame, idx: int = -1) -> Dict[str, Any]:
    """Compute an independent 0-100 Technical Score with complete factor explainability.
    
    Subscore Breakdown:
      1. Trend Subscore:      Max 35 points
      2. Momentum Subscore:   Max 25 points
      3. Volatility Subscore: Max 20 points
      4. Volume Flow Subscore:Max 20 points
      Candlestick Pattern Modifier: -7 to +7 points (capped within [0, 100])
    """
    if df.empty or len(df) < 5:
        return {
            "total_score": 50.0,
            "rating": "Neutral",
            "subscores": {"trend": 17.5, "momentum": 12.5, "volatility": 10.0, "volume": 10.0, "pattern_modifier": 0.0},
            "signals": [],
            "summary": "Insufficient price data for technical scoring."
        }

    # Ensure indicators are present
    if "ema_20" not in df.columns or "rsi_14" not in df.columns:
        df_ind = calculate_technical_indicators(df)
    else:
        df_ind = df

    # Patterns
    if "pattern_score_modifier" not in df_ind.columns:
        df_pat = detect_candlestick_patterns(df_ind)
        df_combined = pd.concat([df_ind, df_pat], axis=1)
    else:
        df_combined = df_ind

    row = df_combined.iloc[idx]
    close = float(row["close"])
    signals: List[str] = []

    # --- 1. Trend Subscore (Max 35) ---
    trend_score = 0.0
    ema20_raw = row.get("ema_20")
    ema50_raw = row.get("ema_50")
    ema200_raw = row.get("ema_200")

    ema20 = float(ema20_raw) if pd.notna(ema20_raw) else None
    ema50 = float(ema50_raw) if pd.notna(ema50_raw) else None
    ema200 = float(ema200_raw) if pd.notna(ema200_raw) else None

    # Trend calculation with warm-up awareness
    if ema200 is not None:
        # Full 200-period history available
        if close > ema20:
            trend_score += 8.0
            signals.append("Price above 20-day EMA (short-term bullish)")
        if close > ema50:
            trend_score += 9.0
            signals.append("Price above 50-day EMA (medium-term trend positive)")
        if close > ema200:
            trend_score += 10.0
            signals.append("Price above 200-day EMA (long-term structural bull regime)")
        elif close < ema200 * 0.95:
            signals.append("Price below 200-day EMA (long-term structural bear regime)")

        if ema20 > ema50:
            trend_score += 4.0
        if ema50 > ema200:
            trend_score += 4.0
            signals.append("Golden trend alignment: 50 EMA > 200 EMA")
        trend_score = min(35.0, trend_score)
    elif ema50 is not None:
        # Medium-term history (50 to 199 bars): scale available components (max 21 pts) to 35 pts
        raw_trend = 0.0
        if close > ema20:
            raw_trend += 8.0
            signals.append("Price above 20-day EMA (short-term bullish)")
        if close > ema50:
            raw_trend += 9.0
            signals.append("Price above 50-day EMA (medium-term trend positive)")
        if ema20 > ema50:
            raw_trend += 4.0
        trend_score = min(35.0, round(raw_trend * (35.0 / 21.0), 1))
        signals.append(f"200-day EMA un-warmed ({len(df)} bars < 200); trend score scaled proportionally from 20/50 EMAs.")
    elif ema20 is not None:
        # Short history (20 to 49 bars): scale 20-day EMA (max 8 pts) to 35 pts
        raw_trend = 8.0 if close > ema20 else 0.0
        if close > ema20:
            signals.append("Price above 20-day EMA (short-term bullish)")
        trend_score = min(35.0, round(raw_trend * (35.0 / 8.0), 1))
        signals.append(f"Short history ({len(df)} bars < 50); trend score based on 20-day EMA.")
    else:
        # Fewer than 20 bars
        trend_score = 17.5
        signals.append(f"Insufficient history for moving averages ({len(df)} bars < 20); trend unrated (neutral applied).")

    # --- 2. Momentum Subscore (Max 25) ---
    momentum_score = 0.0
    rsi_val = float(row.get("rsi_14", 50.0))
    macd_line = float(row.get("macd_line", 0.0))
    macd_sig = float(row.get("macd_signal", 0.0))
    macd_hist = float(row.get("macd_hist", 0.0))
    stoch_k = float(row.get("stoch_k", 50.0))
    stoch_d = float(row.get("stoch_d", 50.0))

    # RSI grading
    if 50.0 <= rsi_val <= 65.0:
        momentum_score += 10.0
        signals.append(f"RSI is in optimal bullish expansion zone ({rsi_val:.1f})")
    elif 65.0 < rsi_val <= 75.0:
        momentum_score += 8.0
        signals.append(f"Strong RSI momentum ({rsi_val:.1f})")
    elif rsi_val > 75.0:
        momentum_score += 4.0
        signals.append(f"RSI overbought caution ({rsi_val:.1f})")
    elif 40.0 <= rsi_val < 50.0:
        momentum_score += 6.0
    elif 30.0 <= rsi_val < 40.0:
        momentum_score += 4.0
    else:  # < 30
        momentum_score += 5.0  # Oversold rebound potential
        signals.append(f"RSI deeply oversold rebound zone ({rsi_val:.1f})")

    # MACD
    if macd_line > macd_sig:
        momentum_score += 8.0
        signals.append("MACD bullish crossover active (Line > Signal)")
    if macd_hist > 0:
        momentum_score += 4.0

    # Stochastic
    if stoch_k > stoch_d and stoch_k < 80.0:
        momentum_score += 3.0

    momentum_score = min(25.0, momentum_score)

    # --- 3. Volatility Subscore (Max 20) ---
    volatility_score = 0.0
    pctb = float(row.get("bb_pctb", 0.5))
    adx_val = float(row.get("adx_14", 20.0))
    plus_di = float(row.get("plus_di", 20.0))
    minus_di = float(row.get("minus_di", 20.0))

    if 0.5 <= pctb <= 0.85:
        volatility_score += 10.0
        signals.append("Price riding upper half of Bollinger Bands comfortably")
    elif 0.85 < pctb <= 1.05:
        volatility_score += 7.0
        signals.append("Upper Bollinger Band breakout in progress")
    elif 0.3 <= pctb < 0.5:
        volatility_score += 6.0
    elif pctb < 0.2:
        volatility_score += 4.0

    # ADX trend strength
    if adx_val >= 25.0 and plus_di > minus_di:
        volatility_score += 10.0
        signals.append(f"Strong confirmed uptrend with ADX={adx_val:.1f} (+DI > -DI)")
    elif adx_val >= 20.0:
        volatility_score += 6.0
    else:
        volatility_score += 3.0
        signals.append("Low directional trend volatility (ranging/choppy)")

    volatility_score = min(20.0, volatility_score)

    # --- 4. Volume Flow Subscore (Max 20) ---
    volume_score = 0.0
    obv_val = float(row.get("obv", 0.0))
    obv_ema = float(row.get("obv_ema20", 0.0))
    vol_ratio = float(row.get("volume_ratio", 1.0))
    ret_1d = float(row.get("return_1d", 0.0))

    if obv_val > obv_ema:
        volume_score += 12.0
        signals.append("On-Balance Volume trending above 20 EMA (institutional accumulation)")
    else:
        volume_score += 4.0

    if vol_ratio >= 1.2 and ret_1d > 0:
        volume_score += 8.0
        signals.append(f"Volume surge ({vol_ratio:.2f}x average) accompanying price advance")
    elif vol_ratio >= 0.9:
        volume_score += 5.0
    else:
        volume_score += 2.0

    volume_score = min(20.0, volume_score)

    # --- Candlestick Pattern Modifier (-7 to +7) ---
    pat_mod = float(row.get("pattern_score_modifier", 0.0))
    active_pat = str(row.get("active_pattern_name", "None"))
    active_type = str(row.get("active_pattern_type", "neutral"))

    if active_pat != "None":
        signals.append(f"Candlestick pattern confirmed: {active_pat} ({active_type.upper()})")

    # Final Score Calculation
    raw_score = trend_score + momentum_score + volatility_score + volume_score + pat_mod
    final_score = round(max(0.0, min(100.0, raw_score)), 1)

    # Categorization
    if final_score >= 80.0:
        rating = "Strong Bullish"
    elif final_score >= 60.0:
        rating = "Bullish"
    elif final_score >= 40.0:
        rating = "Neutral"
    elif final_score >= 20.0:
        rating = "Bearish"
    else:
        rating = "Strong Bearish"

    summary = (
        f"Technical score of {final_score:.1f}/100 indicates a {rating} setup. "
        f"Trend: {trend_score:.1f}/35, Momentum: {momentum_score:.1f}/25, "
        f"Volatility: {volatility_score:.1f}/20, Volume: {volume_score:.1f}/20."
    )

    return {
        "symbol": str(row.get("symbol", "")),
        "as_of_date": str(row.get("bar_date", row.name if hasattr(row, "name") else "")),
        "close_price": close,
        "total_score": final_score,
        "rating": rating,
        "subscores": {
            "trend": round(trend_score, 1),
            "momentum": round(momentum_score, 1),
            "volatility": round(volatility_score, 1),
            "volume": round(volume_score, 1),
            "pattern_modifier": round(pat_mod, 1)
        },
        "key_indicators": {
            "rsi_14": round(rsi_val, 2) if pd.notna(rsi_val) else None,
            "macd_line": round(macd_line, 2) if pd.notna(macd_line) else None,
            "macd_signal": round(macd_sig, 2) if pd.notna(macd_sig) else None,
            "macd_hist": round(macd_hist, 2) if pd.notna(macd_hist) else None,
            "ema_20": round(ema20, 2) if ema20 is not None else None,
            "ema_50": round(ema50, 2) if ema50 is not None else None,
            "ema_200": round(ema200, 2) if ema200 is not None else None,
            "bb_pctb": round(pctb, 2) if pd.notna(pctb) else None,
            "adx_14": round(adx_val, 2) if pd.notna(adx_val) else None,
            "volume_ratio": round(vol_ratio, 2) if pd.notna(vol_ratio) else None
        },
        "active_pattern": active_pat if active_pat != "None" else None,
        "signals": signals,
        "summary": summary
    }

