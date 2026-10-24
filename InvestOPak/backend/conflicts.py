"""Conflict detection rules (rule-based disconfirmation).

Identifies contradictions between price trends, momentum oscillators, volume,
and HMM regime classifications:
  1. price_vs_ema_vs_macd : Trend vs momentum divergence
  2. rsi_overbought_bullish : Overbought condition within a Bullish regime (or oversold in Bearish)
  3. obv_divergence        : Price movement unsupported by On-Balance Volume
  4. volatility_spike      : Recent ATR elevated above historical baseline
"""
from __future__ import annotations

from typing import Any, Dict, List
import pandas as pd


def detect_conflicts(
    df: pd.DataFrame,
    ind: Dict[str, Any],
    regime_info: Dict[str, Any],
    market_info: Dict[str, Any] | None = None
) -> List[Dict[str, str]]:
    """Examine indicators and regime to return active conflicts: [{rule, severity, text}]."""
    conflicts: List[Dict[str, str]] = []
    if df is None or len(df) < 20:
        return conflicts

    close = df["close"]
    last_close = float(close.iloc[-1])

    # 1. Price vs EMA vs MACD momentum
    try:
        ema_lines = ind.get("ema", {}).get("lines", {})
        macd_frame = ind.get("_macd", {}).get("frame")
        if ema_lines and macd_frame is not None and len(macd_frame) > 0:
            first_ema_series = next(iter(ema_lines.values()))
            first_ema_valid = first_ema_series.dropna()
            if len(first_ema_valid) > 0:
                fast_ema = float(first_ema_valid.iloc[-1])
                hist = float(macd_frame["hist"].dropna().iloc[-1])
                if last_close > fast_ema and hist < -0.05:
                    conflicts.append({
                        "rule": "price_vs_ema_vs_macd",
                        "severity": "caution",
                        "text": f"Price (Rs. {last_close:.2f}) trades above EMA, but MACD momentum is negative (hist: {hist:.2f}), indicating waning upside momentum."
                    })
                elif last_close < fast_ema and hist > 0.05:
                    conflicts.append({
                        "rule": "price_vs_ema_vs_macd",
                        "severity": "caution",
                        "text": f"Price (Rs. {last_close:.2f}) trades below EMA, but MACD momentum is positive (hist: {hist:.2f}), suggesting counter-trend momentum."
                    })
    except Exception:
        pass

    # 2. RSI Overbought in Bullish Regime / Oversold in Bearish Regime
    try:
        rsi_series = ind.get("rsi", {}).get("lines", {}).get("rsi")
        if rsi_series is not None:
            rsi_valid = rsi_series.dropna()
            if len(rsi_valid) > 0:
                rsi_val = float(rsi_valid.iloc[-1])
                reg_label = regime_info.get("label", "")
                if reg_label == "Bullish" and rsi_val >= 70.0:
                    conflicts.append({
                        "rule": "rsi_overbought_bullish",
                        "severity": "warning",
                        "text": f"Stock is in a Bullish regime, but RSI ({rsi_val:.1f}) is overbought (\u2265 70), indicating near-term exhaustion and pullback risk."
                    })
                elif reg_label == "Bearish" and rsi_val <= 30.0:
                    conflicts.append({
                        "rule": "rsi_oversold_bearish",
                        "severity": "caution",
                        "text": f"Stock is in a Bearish regime, but RSI ({rsi_val:.1f}) is oversold (\u2264 30), signaling potential mean-reversion bounce risk."
                    })
    except Exception:
        pass

    # 3. OBV Divergence (over 20 sessions)
    try:
        obv_series = ind.get("obv", {}).get("lines", {}).get("obv")
        if obv_series is not None and len(close) >= 20:
            obv_valid = obv_series.dropna()
            if len(obv_valid) >= 20:
                price_chg = (close.iloc[-1] / close.iloc[-20]) - 1.0
                obv_diff = obv_valid.iloc[-1] - obv_valid.iloc[-20]
                if price_chg > 0.03 and obv_diff < 0:
                    conflicts.append({
                        "rule": "obv_divergence",
                        "severity": "warning",
                        "text": "Bearish OBV divergence: Price advanced over the last 20 sessions while On-Balance Volume fell, signaling lack of institutional volume support."
                    })
                elif price_chg < -0.03 and obv_diff > 0:
                    conflicts.append({
                        "rule": "obv_divergence",
                        "severity": "caution",
                        "text": "Bullish OBV divergence: Price declined over the last 20 sessions while On-Balance Volume rose, signaling quiet volume accumulation."
                    })
    except Exception:
        pass

    # 4. Volatility Spike (ATR vs 60-day baseline)
    try:
        atr_series = ind.get("atr", {}).get("lines", {}).get("atr")
        if atr_series is not None:
            atr_valid = atr_series.dropna()
            if len(atr_valid) >= 30:
                curr_atr = float(atr_valid.iloc[-1])
                baseline_window = min(len(atr_valid), 60)
                mean_atr = float(atr_valid.iloc[-baseline_window:].mean())
                if mean_atr > 0 and curr_atr >= 1.4 * mean_atr:
                    spike_pct = int(((curr_atr / mean_atr) - 1.0) * 100)
                    conflicts.append({
                        "rule": "volatility_spike",
                        "severity": "warning",
                        "text": f"Volatility spike: Current ATR ({curr_atr:.2f}) is {spike_pct}% above its {baseline_window}-day average ({mean_atr:.2f}), widening risk bounds."
                    })
    except Exception:
        pass

    # 5. Macro Market vs Stock Regime Divergence
    try:
        if market_info:
            m_code = market_info.get("code")
            s_code = regime_info.get("code")
            if s_code == "Bullish" and m_code == "Bearish":
                conflicts.append({
                    "rule": "market_vs_stock_regime",
                    "severity": "warning",
                    "text": f"Macro headwind: Stock exhibits a Bullish setup, but the broader KSE-100 benchmark is in a Trending Bearish regime ({market_info.get('confidence', 0)}% confidence). High risk of broader market drag."
                })
            elif s_code == "Bearish" and m_code == "Bullish":
                conflicts.append({
                    "rule": "market_vs_stock_regime",
                    "severity": "caution",
                    "text": f"Macro divergence: Stock exhibits a Bearish setup despite the broader KSE-100 benchmark being in a Trending Bullish regime. Check for company-specific headwinds."
                })
    except Exception:
        pass

    return conflicts
