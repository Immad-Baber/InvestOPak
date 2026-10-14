"""Builds the full analysis payload the frontend needs for one stock."""
from __future__ import annotations

import math
from typing import Optional

import pandas as pd

from . import config, conflicts, data_loader, indicators, recommender, regime, storage

DRAWN = ["rsi", "macd", "bb", "ema", "adx", "obv", "atr", "stoch"]


def _arr(s: pd.Series):
    return [None if (v is None or (isinstance(v, float) and math.isnan(v))) else round(float(v), 4) for v in s.tolist()]


def analyze(ticker: str, goal: Optional[str] = None, risk: Optional[str] = None,
            days: int = config.DEFAULT_WINDOW_DAYS) -> dict:
    if not isinstance(ticker, str) or not ticker.strip():
        raise KeyError(ticker)
    ticker = ticker.upper().strip()
    df = data_loader.load_stock(ticker)                       # KeyError if unknown
    reg = regime.detect(ticker, df)                           # ValueError if too little history

    ind = indicators.compute_all(df, recommender.preset_for(goal))   # computed on FULL history (proper warm-up)
    signals = recommender.describe_signals(df, ind)
    info = regime.current_regime_info(reg["labels"], reg["conf"], reg["probs"], reg["agreement"])
    info["n_models"] = reg["n_models"]
    rec = recommender.recommend(ticker, df, ind, signals, info, goal, risk)

    n = len(df) if days <= 0 else min(days, len(df))
    win = df.iloc[-n:]
    labels = reg["labels"].reindex(win.index)
    conf = reg["conf"].reindex(win.index)

    candles = []
    for ts, row, lab, cf in zip(win.index, win.itertuples(), labels.tolist(), conf.tolist()):
        candles.append({
            "time": ts.strftime("%Y-%m-%d"),
            "open": round(float(row.open), 2), "high": round(float(row.high), 2),
            "low": round(float(row.low), 2), "close": round(float(row.close), 2),
            "volume": int(row.volume),
            "regime": lab if isinstance(lab, str) else None,
            "conf": None if (cf is None or (isinstance(cf, float) and math.isnan(cf))) else round(float(cf), 3),
        })

    series = {}
    for id_ in DRAWN:
        d = ind[id_]
        series[id_] = {
            "label": d["label"], "panel": d["panel"], "params": d["params"],
            "lines": {name: _arr(s.reindex(win.index)) for name, s in d["lines"].items()},
        }

    last, prev = float(df["close"].iloc[-1]), float(df["close"].iloc[-2])
    storage.log_prediction(ticker, df.index[-1].strftime("%Y-%m-%d"), info["code"], info["confidence"] / 100)

    market_info = None
    if ticker != "KSE100":
        try:
            m_df = data_loader.load_stock("KSE100")
            m_reg = regime.detect("KSE100", m_df)
            market_info = regime.current_regime_info(m_reg["labels"], m_reg["conf"], m_reg["probs"], m_reg["agreement"])
        except Exception:
            pass

    return {
        "ticker": ticker,
        "as_of": df.index[-1].strftime("%Y-%m-%d"),
        "last_close": round(last, 2),
        "change_pct": round((last / prev - 1) * 100, 2),
        "data_quality": data_loader.data_quality(df),
        "regime": info,
        "market_regime": market_info,
        "regime_stats": regime.regime_stats(df, reg["labels"]),
        "recommendation": rec,
        "conflicts": conflicts.detect_conflicts(df, ind, info, market_info),
        "signals": signals,
        "indicators": series,
        "candles": candles,
    }
