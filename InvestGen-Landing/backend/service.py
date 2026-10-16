"""Builds the full analysis payload the frontend needs for one stock."""
from __future__ import annotations

import json
import re
import math
from typing import Optional

import pandas as pd

from . import calibration, config, conflicts, data_loader, indicators, recommender, regime, storage

DRAWN = ["rsi", "macd", "bb", "ema", "adx", "obv", "atr", "stoch"]


def _load_ga_genome(ticker: str) -> Optional[dict]:
    """Load a saved GA genome for a ticker, or return None."""
    safe_ticker = re.sub(r'[<>:"/\\|?*]', "_", ticker.upper().strip())
    path = config.PROJECT_DIR / "docs" / "ga_results" / f"{safe_ticker}.json"

    try:
        with path.open("r", encoding="utf-8") as file:
            result = json.load(file)

        genome = result.get("best_genome")
        if result.get("ticker", "").upper().strip() != ticker.upper().strip():
            return None
        if not isinstance(genome, dict):
            return None

        required = (
            "rsi_period", "macd_fast", "macd_slow", "macd_signal",
            "ema_fast", "ema_slow", "bb_period", "bb_std_x10",
            "adx_period", "atr_period", "stoch_period", "stoch_signal",
        )
        if any(key not in genome for key in required):
            return None

        return genome
    except (OSError, ValueError, TypeError, AttributeError):
        return None


def _ga_indicator_params(genome: dict) -> dict:
    """Convert saved GA parameters into the indicator module's format."""
    return {
        "rsi": int(genome["rsi_period"]),
        "macd": (
            int(genome["macd_fast"]),
            int(genome["macd_slow"]),
            int(genome["macd_signal"]),
        ),
        "bb": (int(genome["bb_period"]), int(genome["bb_std_x10"]) / 10),
        "ema": (int(genome["ema_fast"]), int(genome["ema_slow"])),
        "adx": int(genome["adx_period"]),
        "atr": int(genome["atr_period"]),
        "stoch": (
            int(genome["stoch_period"]),
            int(genome["stoch_signal"]),
        ),
    }

def _arr(s: pd.Series):
    return [None if (v is None or (isinstance(v, float) and math.isnan(v))) else round(float(v), 4) for v in s.tolist()]


_ANALYSIS_CACHE: dict = {}


def analyze(ticker: str, goal: Optional[str] = None, risk: Optional[str] = None,
            days: int = config.DEFAULT_WINDOW_DAYS) -> dict:
    if not isinstance(ticker, str) or not ticker.strip():
        raise KeyError(ticker)
    ticker = ticker.upper().strip()
    clean_key = (ticker, goal, risk, days)
    if clean_key in _ANALYSIS_CACHE:
        return _ANALYSIS_CACHE[clean_key]

    df = data_loader.load_stock(ticker)                       # KeyError if unknown
    reg = regime.detect(ticker, df)                           # ValueError if too little history

    genome = _load_ga_genome(ticker)
    params = (
        _ga_indicator_params(genome)
        if genome is not None
        else recommender.preset_for(goal)
    )
    ind = indicators.compute_all(df, params)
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

    result = {
        "ticker": ticker,
        "as_of": df.index[-1].strftime("%Y-%m-%d"),
        "last_close": round(last, 2),
        "change_pct": round((last / prev - 1) * 100, 2),
        "data_quality": data_loader.data_quality(df),
        "regime": info,
        "calibration": calibration.calibrate_regime_prediction(info["confidence"] / 100, info["code"]),
        "market_regime": market_info,
        "regime_stats": regime.regime_stats(df, reg["labels"]),
        "recommendation": rec,
        "conflicts": conflicts.detect_conflicts(df, ind, info, market_info),
        "signals": signals,
        "indicators": series,
        "candles": candles,
    }
    _ANALYSIS_CACHE[clean_key] = result
    return result
