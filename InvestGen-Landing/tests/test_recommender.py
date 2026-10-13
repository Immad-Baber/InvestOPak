import numpy as np
import pandas as pd
from backend import indicators, recommender


def _make_sample_df():
    n = 60
    dates = pd.date_range("2024-01-01", periods=n, freq="D")
    base = np.linspace(100.0, 150.0, n)
    return pd.DataFrame({
        "open": base,
        "high": base + 2.0,
        "low": base - 2.0,
        "close": base + 1.0,
        "volume": np.full(n, 10000.0)
    }, index=dates)


def test_resolve_horizon_and_risk():
    assert recommender.resolve_horizon("Long-term Growth") == "long"
    assert recommender.resolve_horizon("short-term trading") == "short"
    assert recommender.resolve_horizon("Just Exploring") == "medium"
    assert recommender.resolve_horizon(None) == "medium"
    assert recommender.resolve_horizon("unknown") == "medium"

    assert recommender.resolve_risk("conservative") == "Conservative"
    assert recommender.resolve_risk("Balanced") == "Balanced"
    assert recommender.resolve_risk("AGGRESSIVE") == "Aggressive"
    assert recommender.resolve_risk(None) == "Balanced"


def test_preset_for():
    short_p = recommender.preset_for("short-term trading")
    long_p = recommender.preset_for("long-term growth")
    assert short_p["rsi"] == 9
    assert long_p["rsi"] == 21
    assert "macd" in short_p and "bb" in short_p


def test_describe_signals_and_recommend():
    df = _make_sample_df()
    preset = recommender.preset_for(None)
    ind = indicators.compute_all(df, preset)
    signals = recommender.describe_signals(df, ind)

    assert "rsi" in signals
    assert "tone" in signals["rsi"]
    assert signals["rsi"]["tone"] in {"bullish", "bearish", "neutral"}

    info = {
        "label": "Trending Bullish",
        "code": "Bullish",
        "confidence": 85,
        "agreement": 1.0,
        "n_models": 5,
        "since": "2024-01-01",
        "duration_days": 10,
        "probabilities": {"Bullish": 85.0, "Sideways": 10.0, "Bearish": 5.0}
    }
    rec = recommender.recommend("TEST", df, ind, signals, info, "Long-term Growth", "Balanced")
    assert "horizon" in rec
    assert "risk" in rec
    assert "summary" in rec
    assert "indicators" in rec
    assert len(rec["indicators"]) > 0
    assert "avoid" in rec
