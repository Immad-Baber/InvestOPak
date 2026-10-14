import numpy as np
import pandas as pd
from backend import conflicts


def _make_df(n=50, close_val=100.0):
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    return pd.DataFrame({
        "open": np.full(n, close_val),
        "high": np.full(n, close_val * 1.02),
        "low": np.full(n, close_val * 0.98),
        "close": np.full(n, close_val),
        "volume": np.full(n, 10000.0)
    }, index=dates)


def test_empty_or_short_df_returns_no_conflicts():
    df = _make_df(n=10)
    assert conflicts.detect_conflicts(df, {}, {}) == []
    assert conflicts.detect_conflicts(None, {}, {}) == []


def test_price_vs_ema_vs_macd_divergence():
    df = _make_df(n=30, close_val=120.0)
    # Price is 120, EMA is 110, MACD hist is -0.5 (bearish momentum despite price above EMA)
    ind = {
        "ema": {"lines": {"ema20": pd.Series(np.full(30, 110.0), index=df.index)}},
        "_macd": {"frame": pd.DataFrame({"hist": np.full(30, -0.5)}, index=df.index)}
    }
    c = conflicts.detect_conflicts(df, ind, {"label": "Sideways"})
    rules = [x["rule"] for x in c]
    assert "price_vs_ema_vs_macd" in rules


def test_rsi_overbought_in_bullish_regime():
    df = _make_df(n=30)
    ind = {
        "rsi": {"lines": {"rsi": pd.Series(np.full(30, 78.5), index=df.index)}}
    }
    c = conflicts.detect_conflicts(df, ind, {"label": "Bullish"})
    rules = [x["rule"] for x in c]
    assert "rsi_overbought_bullish" in rules
    assert any("78.5" in x["text"] for x in c)


def test_rsi_oversold_in_bearish_regime():
    df = _make_df(n=30)
    ind = {
        "rsi": {"lines": {"rsi": pd.Series(np.full(30, 22.0), index=df.index)}}
    }
    c = conflicts.detect_conflicts(df, ind, {"label": "Bearish"})
    rules = [x["rule"] for x in c]
    assert "rsi_oversold_bearish" in rules


def test_obv_divergence():
    n = 30
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    # Price rises 10% from day -20 to last day
    close = np.linspace(100.0, 115.0, n)
    df = pd.DataFrame({
        "open": close, "high": close * 1.01, "low": close * 0.99,
        "close": close, "volume": np.full(n, 5000.0)
    }, index=dates)
    # OBV drops
    obv_vals = np.linspace(50000.0, 10000.0, n)
    ind = {
        "obv": {"lines": {"obv": pd.Series(obv_vals, index=dates)}}
    }
    c = conflicts.detect_conflicts(df, ind, {"label": "Sideways"})
    rules = [x["rule"] for x in c]
    assert "obv_divergence" in rules


def test_volatility_spike():
    n = 60
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    df = _make_df(n=n)
    # Baseline ATR is 2.0, recent spikes to 4.5
    atr_vals = np.full(n, 2.0)
    atr_vals[-1] = 4.5
    ind = {
        "atr": {"lines": {"atr": pd.Series(atr_vals, index=dates)}}
    }
    c = conflicts.detect_conflicts(df, ind, {"label": "Sideways"})
    rules = [x["rule"] for x in c]
    assert "volatility_spike" in rules


def test_macro_market_conflict():
    df = _make_df(n=30)
    stock_regime = {"code": "Bullish", "label": "Bullish"}
    market_regime = {"code": "Bearish", "label": "Trending Bearish", "confidence": 75}
    c = conflicts.detect_conflicts(df, {}, stock_regime, market_regime)
    rules = [x["rule"] for x in c]
    assert "market_vs_stock_regime" in rules
    assert any("Macro headwind" in x["text"] for x in c)
