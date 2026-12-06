"""Turns a detected regime + the user's answers into a recommended indicator set.

Rule-based and deterministic on purpose: the LLM layer (iteration 2) may only *phrase* these
results, never invent them. Every number inside a reason string is computed from the data.
"""
from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from .indicators import PRESETS

GOAL_TO_HORIZON = {"long-term growth": "long", "short-term trading": "short", "just exploring": "medium"}
VALID_RISK = {"conservative": "Conservative", "balanced": "Balanced", "aggressive": "Aggressive"}


def resolve_horizon(goal: str | None) -> str:
    return GOAL_TO_HORIZON.get((goal or "").strip().lower(), "medium")


def resolve_risk(risk: str | None) -> str:
    return VALID_RISK.get((risk or "").strip().lower(), "Balanced")


def preset_for(goal: str | None) -> dict:
    return PRESETS[resolve_horizon(goal)]


def _pctile(series: pd.Series, value: float) -> float:
    s = series.dropna()
    return float((s < value).mean() * 100) if len(s) else 50.0


def _count_crosses(a: pd.Series, b: pd.Series, n: int) -> int:
    d = np.sign((a - b).dropna().tail(n + 1))
    return int((d.diff().abs() > 0).sum()) if len(d) > 1 else 0


# --------------------------------------------------------------------------- signals
def describe_signals(df: pd.DataFrame, ind: Dict[str, dict]) -> Dict[str, dict]:
    """Latest reading of each indicator -> {text, tone, value, ...}. tone: bullish | bearish | neutral."""
    c = df["close"]
    last = float(c.iloc[-1])
    out: Dict[str, dict] = {}

    # RSI
    r = ind["rsi"]["lines"]["rsi"].dropna()
    if len(r):
        v = float(r.iloc[-1])
        if v >= 70:   text, tone = f"Overbought ({v:.1f})", "bearish"
        elif v <= 30: text, tone = f"Oversold ({v:.1f})", "bullish"
        else:         text, tone = f"Neutral ({v:.1f})", "neutral"
        out["rsi"] = dict(text=text, tone=tone, value=round(v, 2))

    # MACD
    m = ind["_macd"]["frame"].dropna()
    if len(m):
        line, sig, hist = (float(m[k].iloc[-1]) for k in ("macd", "signal", "hist"))
        recent = np.sign(m["hist"].tail(6))
        crossed = int((recent.diff().abs() > 0).sum()) > 0
        if line > sig: text, tone = ("Bullish crossover" if crossed else "Bullish momentum"), "bullish"
        else:          text, tone = ("Bearish crossover" if crossed else "Bearish momentum"), "bearish"
        out["macd"] = dict(text=text, tone=tone, value=round(line, 4), hist=round(hist, 4))

    # Bollinger
    b = ind["_bb"]["frame"].dropna()
    if len(b):
        pctb = float(b["pctb"].iloc[-1]); bw = float(b["bandwidth"].iloc[-1])
        bw_p = _pctile(ind["_bb"]["frame"]["bandwidth"], bw)
        if pctb > 1:     text, tone = "Above upper band", "bearish"
        elif pctb > 0.8: text, tone = "Near upper band", "bearish"
        elif pctb < 0:   text, tone = "Below lower band", "bullish"
        elif pctb < 0.2: text, tone = "Near lower band", "bullish"
        else:            text, tone = "Mid-range", "neutral"
        if bw_p < 15: text += " (squeeze)"
        out["bb"] = dict(text=text, tone=tone, value=round(pctb, 3), bandwidth_pctile=round(bw_p))

    # EMA pair
    fast_name, slow_name = list(ind["ema"]["lines"].keys())
    ef, es = ind["ema"]["lines"][fast_name].dropna(), ind["ema"]["lines"][slow_name].dropna()
    if len(es):
        f_, s_ = float(ef.iloc[-1]), float(es.iloc[-1])
        if last > f_ > s_:   text, tone = "Price above both EMAs, uptrend", "bullish"
        elif last < f_ < s_: text, tone = "Price below both EMAs, downtrend", "bearish"
        else:                text, tone = "Mixed / transition", "neutral"
        out["ema"] = dict(text=text, tone=tone, value=round(f_, 2))

    # ADX
    a = ind["_adx"]["frame"].dropna()
    if len(a):
        v, pdi, mdi = (float(a[k].iloc[-1]) for k in ("adx", "plus_di", "minus_di"))
        if v >= 25:   text, tone = f"Strong trend ({v:.1f})", ("bullish" if pdi > mdi else "bearish")
        elif v >= 20: text, tone = f"Developing trend ({v:.1f})", "neutral"
        else:         text, tone = f"Weak / no trend ({v:.1f})", "neutral"
        out["adx"] = dict(text=text, tone=tone, value=round(v, 2), plus_di=round(pdi, 2), minus_di=round(mdi, 2))

    # OBV: 20-day change relative to 20 days of average volume
    o = ind["obv"]["lines"]["obv"]
    if len(o) > 21:
        avg_vol = float(df["volume"].tail(20).mean())
        chg = float(o.iloc[-1] - o.iloc[-21])
        norm = chg / (avg_vol * 20) if avg_vol > 0 else 0.0
        if norm > 0.1:    text, tone = "Accumulation (volume rising with price)", "bullish"
        elif norm < -0.1: text, tone = "Distribution (volume leaving)", "bearish"
        else:             text, tone = "Flat volume flow", "neutral"
        out["obv"] = dict(text=text, tone=tone, value=round(norm, 3))

    # ATR
    at = ind["atr"]["lines"]["atr"]
    if at.notna().any():
        pct = (at / c * 100)
        v = float(pct.dropna().iloc[-1]); p = _pctile(pct, v)
        if p >= 75:   text, tone = f"High volatility ({v:.1f}% of price)", "bearish"
        elif p <= 25: text, tone = f"Low volatility ({v:.1f}% of price)", "bullish"
        else:         text, tone = f"Normal volatility ({v:.1f}% of price)", "neutral"
        out["atr"] = dict(text=text, tone=tone, value=round(v, 2), pctile=round(p))

    # Stochastic
    s = ind["stoch"]["lines"]["k"].dropna()
    if len(s):
        v = float(s.iloc[-1])
        if v >= 80:   text, tone = f"Overbought ({v:.0f})", "bearish"
        elif v <= 20: text, tone = f"Oversold ({v:.0f})", "bullish"
        else:         text, tone = f"Neutral ({v:.0f})", "neutral"
        out["stoch"] = dict(text=text, tone=tone, value=round(v, 1))

    # SMA 50/200 (Golden / Death Cross)
    if "sma" in ind:
        s50 = ind["sma"]["lines"]["sma50"].dropna()
        s200 = ind["sma"]["lines"]["sma200"].dropna()
        if len(s50) and len(s200):
            v50, v200 = float(s50.iloc[-1]), float(s200.iloc[-1])
            spread = ((v50 - v200) / v200 * 100.0) if v200 else 0.0
            if v50 > v200 and last > v50:
                text, tone = f"Golden Cross (+{spread:.1f}%)", "bullish"
            elif v50 < v200 and last < v50:
                text, tone = f"Death Cross ({spread:.1f}%)", "bearish"
            else:
                text, tone = f"Transition ({spread:+.1f}%)", "neutral"
            out["sma"] = dict(text=text, tone=tone, value=round(spread, 2))

    # ROC 10D (%)
    if "roc" in ind:
        rc = ind["roc"]["lines"]["roc10"].dropna()
        if len(rc):
            v = float(rc.iloc[-1])
            if v >= 3.0:    text, tone = f"Positive momentum ({v:+.1f}%)", "bullish"
            elif v <= -3.0: text, tone = f"Negative momentum ({v:+.1f}%)", "bearish"
            else:           text, tone = f"Flat momentum ({v:+.1f}%)", "neutral"
            out["roc"] = dict(text=text, tone=tone, value=round(v, 2))

    # Relative Volume (20D)
    if "relvol" in ind:
        rv = ind["relvol"]["lines"]["rel_vol_20d"].dropna()
        if len(rv):
            v = float(rv.iloc[-1])
            if v >= 1.5:   text, tone = f"Volume surge ({v:.2f}x avg)", "bullish"
            elif v <= 0.6: text, tone = f"Thin volume ({v:.2f}x avg)", "neutral"
            else:          text, tone = f"Normal volume ({v:.2f}x avg)", "neutral"
            out["relvol"] = dict(text=text, tone=tone, value=round(v, 2))

    # Realized Volatility (20D Annualized %)
    if "rvol" in ind:
        vol = ind["rvol"]["lines"]["vol_20d"].dropna()
        if len(vol):
            v = float(vol.iloc[-1])
            if v >= 45.0:   text, tone = f"Elevated volatility ({v:.1f}%)", "bearish"
            elif v <= 20.0: text, tone = f"Calm regime ({v:.1f}%)", "bullish"
            else:           text, tone = f"Moderate ({v:.1f}%)", "neutral"
            out["rvol"] = dict(text=text, tone=tone, value=round(v, 1))

    # Bollinger %B
    if "bb_pctb" in ind:
        pb = ind["bb_pctb"]["lines"]["pctb"].dropna()
        if len(pb):
            v = float(pb.iloc[-1])
            if v > 0.85:   text, tone = f"Upper extreme ({v:.2f})", "bearish"
            elif v < 0.15: text, tone = f"Lower extreme ({v:.2f})", "bullish"
            else:          text, tone = f"Mid-band ({v:.2f})", "neutral"
            out["bb_pctb"] = dict(text=text, tone=tone, value=round(v, 3))

    # Distance from EMA-200 (%)
    if "dist_ema" in ind:
        de = ind["dist_ema"]["lines"]["dist_ema200"].dropna()
        if len(de):
            v = float(de.iloc[-1])
            if v >= 2.0:    text, tone = f"Above EMA-200 ({v:+.1f}%)", "bullish"
            elif v <= -2.0: text, tone = f"Below EMA-200 ({v:+.1f}%)", "bearish"
            else:           text, tone = f"Near EMA-200 ({v:+.1f}%)", "neutral"
            out["dist_ema"] = dict(text=text, tone=tone, value=round(v, 2))
    return out


# --------------------------------------------------------------------------- recommendation
def _entry(ind, id_, reason, role):
    return {"id": id_, "label": ind[id_]["label"], "params": ind[id_]["params"], "role": role, "reason": reason}


def recommend(ticker: str, df: pd.DataFrame, ind: Dict[str, dict], signals: Dict[str, dict],
              regime: dict, goal: str | None, risk: str | None) -> dict:
    code = regime["code"]
    horizon, risk = resolve_horizon(goal), resolve_risk(risk)
    c = df["close"]
    sg = signals
    trending = code in ("Bullish", "Bearish")
    direction = "up" if code == "Bullish" else "down"

    vol_high = sg.get("atr", {}).get("pctile", 50) >= 75
    adx_v = sg.get("adx", {}).get("value", float("nan"))
    rec: List[dict] = []
    avoid: List[dict] = []

    if trending:
        fast_name, slow_name = list(ind["ema"]["lines"].keys())
        n_cross = _count_crosses(c, ind["ema"]["lines"][slow_name], 60)
        above = bool(c.iloc[-1] > ind["ema"]["lines"][slow_name].iloc[-1])
        agrees = above == (code == "Bullish")
        rec.append(_entry(ind, "ema",
            f"Price is {'above' if above else 'below'} the slow EMA and crossed it {n_cross} time(s) in the last 60 trading days. "
            + ("That agrees with the regime, so the moving averages are reading a clean trend and can act as dynamic support/resistance."
               if agrees else
               f"That disagrees with the {code.lower()} regime label, so the trend may be turning. Watch this one closely."),
            "Trend direction"))
        m = sg.get("macd", {})
        macd_up = m.get("tone") == "bullish"
        rec.append(_entry(ind, "macd",
            f"MACD shows {m.get('text', 'n/a').lower()} (histogram {m.get('hist', 0):+.3f}). In a {code.lower()} regime it should point "
            f"{direction}; right now it {'agrees' if macd_up == (code == 'Bullish') else 'disagrees, which is an early sign of weakening momentum'}.",
            "Momentum confirmation"))
        rec.append(_entry(ind, "adx",
            f"ADX is {adx_v:.1f}; above 25 means the trend is strong, below 20 means it is weak. It tells you how much to trust the other trend tools right now.",
            "Trend strength"))
        # indicators that tend to mislead in trends
        r = ind["rsi"]["lines"]["rsi"].tail(60)
        extreme = int(((r > 70).sum()) if code == "Bullish" else ((r < 30).sum()))
        avoid.append({"id": "rsi", "label": ind["rsi"]["label"],
                      "reason": f"RSI sat {'above 70' if code == 'Bullish' else 'below 30'} on {extreme} of the last 60 days. In strong trends it can stay 'overbought/oversold' for a long time, so reversal signals from it are often early."})
        avoid.append({"id": "bb", "label": ind["bb"]["label"],
                      "reason": "In a trend price tends to 'walk' along one band instead of reversing from it, so band-touch signals are unreliable."})
    else:
        r = sg.get("rsi", {})
        rec.append(_entry(ind, "rsi",
            f"Sideways regime: RSI is {r.get('value', float('nan')):.1f}. In a range, readings near 30 or 70 tend to mark the bottom and top of the range, which is where reversals happen.",
            "Overbought / oversold timing"))
        b = sg.get("bb", {})
        rec.append(_entry(ind, "bb",
            f"Bollinger Bands draw the edges of the range. Price is at {b.get('value', 0):.0%} of the band width and band width is at percentile {b.get('bandwidth_pctile', 50)} "
            f"({'a squeeze often precedes a breakout' if b.get('bandwidth_pctile', 50) < 15 else 'no squeeze right now'}).",
            "Range boundaries"))
        rec.append(_entry(ind, "adx",
            f"ADX is {adx_v:.1f}. Under 20 confirms there is no trend; if it climbs above 25 the range is probably ending and range tools stop working.",
            "Breakout warning"))
        m_cross = _count_crosses(ind["_macd"]["frame"]["macd"], ind["_macd"]["frame"]["signal"], 60)
        avoid.append({"id": "macd", "label": ind["macd"]["label"],
                      "reason": f"MACD crossed its signal line {m_cross} times in the last 60 trading days. In a range these crossovers flip constantly and give many false signals."})
        fast_name, slow_name = list(ind["ema"]["lines"].keys())
        e_cross = _count_crosses(c, ind["ema"]["lines"][fast_name], 60)
        avoid.append({"id": "ema", "label": ind["ema"]["label"],
                      "reason": f"Price crossed the fast EMA {e_cross} times in the last 60 trading days. Moving-average signals whipsaw in sideways markets."})

    # --- additions driven by the data and by the user's risk preference
    ids = {e["id"] for e in rec}

    def move_from_avoid(id_):
        nonlocal avoid
        avoid = [a for a in avoid if a["id"] != id_]

    # OBV: add when volume disagrees with price (divergence)
    if len(c) > 21 and "obv" in sg:
        price_chg = float(c.iloc[-1] / c.iloc[-21] - 1) * 100
        norm = sg["obv"]["value"]
        diverge = abs(price_chg) > 1.0 and ((price_chg > 0) != (norm > 0)) and abs(norm) > 0.05
        if diverge and "obv" not in ids:
            rec.append(_entry(ind, "obv",
                f"Price moved {price_chg:+.1f}% over 20 days but volume flow points the other way ({sg['obv']['text'].lower()}). "
                f"This divergence is a warning that the move may not be backed by real buying/selling.",
                "Volume divergence warning"))
            ids.add("obv")

    # ATR: high volatility, or a conservative user
    if ("atr" not in ids) and (vol_high or risk == "Conservative"):
        a = sg.get("atr", {})
        why = (f"Volatility is high (ATR is {a.get('value', 0):.1f}% of price, percentile {a.get('pctile', 0)} of its history). "
               if vol_high else "You chose a conservative risk level. ")
        rec.append(_entry(ind, "atr", why + "ATR helps place stop-losses wide enough that normal daily swings do not knock you out.",
                          "Stop-loss sizing"))
        ids.add("atr")

    # Aggressive users keep the list lean (core + at most one extra)
    if risk == "Aggressive" and len(rec) > 4:
        rec = rec[:4]

    for e in rec:
        move_from_avoid(e["id"])

    names = ", ".join(e["label"] for e in rec)
    summary = (f"{ticker} is in a {regime['label']} regime ({regime['confidence']}% confidence, since {regime['since']}, "
               f"{regime['duration_days']} trading days). For this regime I recommend: {names}.")
    return {"horizon": horizon, "risk": risk, "summary": summary, "indicators": rec, "avoid": avoid}
