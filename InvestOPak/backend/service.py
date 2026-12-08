"""Builds the full analysis payload the frontend needs for one stock."""
from __future__ import annotations

import hashlib
import json
import re
import math
import threading
from typing import Optional, Tuple

import pandas as pd

from . import calibration, config, conflicts, data_loader, indicators, live_market, recommender, regime, storage

DRAWN = [
    "rsi", "macd", "bb", "ema", "sma", "adx", "obv", "atr",
    "stoch", "roc", "relvol", "rvol", "bb_pctb", "dist_ema",
]


def _load_ga_genome(ticker: str) -> Optional[dict]:
    """Load a saved GA genome for a ticker, or return None."""
    safe_ticker = re.sub(r'[<>:"/\\|?*]', "_", ticker.upper().strip())
    path = config.DOCS_DIR / "ga_results" / f"{safe_ticker}.json"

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
_ANALYSIS_CACHE_MAX = 48                      # bounded: full-history payloads are a few MB each
_TICKER_LOCKS: dict = {}
_TICKER_LOCKS_GUARD = threading.Lock()


def clear_cache():
    """Clear all in-memory analysis and candle caches."""
    with _TICKER_LOCKS_GUARD:
        _ANALYSIS_CACHE.clear()
        _CANDLE_CACHE.clear()


def _ticker_lock(ticker: str) -> threading.Lock:
    with _TICKER_LOCKS_GUARD:
        return _TICKER_LOCKS.setdefault(ticker, threading.Lock())


def analyze(ticker: str, goal: Optional[str] = None, risk: Optional[str] = None,
            days: int = config.DEFAULT_WINDOW_DAYS) -> dict:
    if not isinstance(ticker, str) or not ticker.strip():
        raise KeyError(ticker)
    ticker = ticker.upper().strip()
    if live_market.sync_single_stock(ticker):
        data_loader._frames.pop(ticker, None)
    df = data_loader.load_stock(ticker)
    sig = (len(df), str(df.index[-1]), float(df["close"].iloc[-1]))
    clean_key = (ticker, goal, risk, days)
    hit = _ANALYSIS_CACHE.get(clean_key)
    if hit and hit[0] == sig:
        return hit[1]
    # Single flight: if the chart page and the analysis panel ask for the same ticker at the same time,
    # the second request waits for the first instead of fitting the five HMMs a second time.
    with _ticker_lock(ticker):
        hit = _ANALYSIS_CACHE.get(clean_key)
        if hit and hit[0] == sig:
            return hit[1]
        result = _compute_analysis(ticker, goal, risk, days, df=df)
        while len(_ANALYSIS_CACHE) >= _ANALYSIS_CACHE_MAX:
            _ANALYSIS_CACHE.pop(next(iter(_ANALYSIS_CACHE)))
        _ANALYSIS_CACHE[clean_key] = (sig, result)
        return result


def _compute_analysis(ticker: str, goal: Optional[str], risk: Optional[str], days: int, df: Optional[pd.DataFrame] = None) -> dict:
    if df is None:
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
    info["decision_source"] = reg.get("decision_source", "hmm")     # "hmm+stacker", "hmm" or "trend_rule_fallback"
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
    try:
        storage.log_prediction(ticker, df.index[-1].strftime("%Y-%m-%d"), info["code"], info["confidence"] / 100)
    except Exception:
        # Never block live stock analysis if optional PostgreSQL logging is unavailable locally.
        pass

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
    return result


# ---- Light-weight price history for charts (no HMM, no indicators) --------------------------------
# The chart only needs OHLCV. Waiting for the full analysis (5 HMM fits) before drawing a chart was the
# main source of lag, so charts load from here and the analysis panel loads separately.
_CANDLE_CACHE: dict = {}


def _candle_body(ticker: str, df: pd.DataFrame, from_year: Optional[int], to_year: Optional[int]) -> dict:
    if from_year is not None or to_year is not None:
        lo = pd.Timestamp(year=from_year, month=1, day=1) if from_year is not None else df.index[0]
        hi = pd.Timestamp(year=to_year, month=12, day=31) if to_year is not None else df.index[-1]
        df = df.loc[(df.index >= lo) & (df.index <= hi)]
    times = df.index.strftime("%Y-%m-%d").tolist()
    rows = zip(times, df["open"].round(2).tolist(), df["high"].round(2).tolist(),
               df["low"].round(2).tolist(), df["close"].round(2).tolist(),
               df["volume"].astype("int64").tolist())
    candles = [{"time": t, "open": o, "high": h, "low": l, "close": c, "volume": v} for t, o, h, l, c, v in rows]
    return {
        "ticker": ticker,
        "rows": len(candles),
        "first_date": times[0] if times else None,
        "last_date": times[-1] if times else None,
        "candles": candles,
    }


def candles_json(ticker: str, from_year: Optional[int] = None, to_year: Optional[int] = None) -> Tuple[bytes, str]:
    """Return (JSON bytes, ETag) of the OHLCV history. KeyError if the ticker is unknown.

    The unfiltered full history is serialised once and reused until the data changes, so repeat visits
    cost a dictionary lookup (and a 304 when the browser already holds the same ETag).
    """
    ticker = ticker.upper().strip()
    if live_market.sync_single_stock(ticker):
        data_loader._frames.pop(ticker, None)
    df = data_loader.load_stock(ticker)
    sig = (len(df), str(df.index[-1]), float(df["close"].iloc[-1]), float(df["close"].iloc[0]))
    key = (ticker, from_year, to_year)
    hit = _CANDLE_CACHE.get(key)
    if hit and hit[0] == sig:
        return hit[1], hit[2]
    payload = _candle_body(ticker, df, from_year, to_year)
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    etag = '"' + hashlib.md5(body).hexdigest() + '"'
    while len(_CANDLE_CACHE) >= 64:
        _CANDLE_CACHE.pop(next(iter(_CANDLE_CACHE)))
    _CANDLE_CACHE[key] = (sig, body, etag)
    return body, etag
