"""Unit tests for Technical Analysis Engine."""
import numpy as np
import pandas as pd
import pytest

from backend.technical_engine import (
    calculate_technical_indicators,
    detect_candlestick_patterns,
    compute_technical_score,
)


@pytest.fixture
def synthetic_ohlcv():
    dates = pd.date_range("2024-01-01", periods=100, freq="B")
    np.random.seed(42)
    close = 100.0 + np.cumsum(np.random.randn(100) * 1.5)
    high = close + np.random.uniform(0.5, 2.0, 100)
    low = close - np.random.uniform(0.5, 2.0, 100)
    open_p = low + np.random.uniform(0.1, 1.8, 100)
    volume = np.random.randint(100_000, 2_000_000, 100)
    return pd.DataFrame({
        "open": open_p, "high": high, "low": low, "close": close, "volume": volume
    }, index=dates)


def test_calculate_technical_indicators(synthetic_ohlcv):
    df_ind = calculate_technical_indicators(synthetic_ohlcv)
    expected_cols = [
        "sma_20", "sma_50", "sma_200", "ema_12", "ema_20", "ema_26", "ema_50", "ema_200",
        "macd_line", "macd_signal", "macd_hist", "rsi_14", "bb_upper", "bb_lower",
        "bb_mid", "bb_pctb", "bb_bandwidth", "atr_14", "atr_pct", "adx_14", "plus_di",
        "minus_di", "stoch_k", "stoch_d", "obv", "obv_ema20", "volume_sma20", "volume_ratio"
    ]
    for col in expected_cols:
        assert col in df_ind.columns, f"Missing indicator column: {col}"

    assert (df_ind["rsi_14"] >= 0).all() and (df_ind["rsi_14"] <= 100).all()
    assert (df_ind["stoch_k"] >= 0).all() and (df_ind["stoch_k"] <= 100).all()


def test_detect_candlestick_patterns(synthetic_ohlcv):
    df_pat = detect_candlestick_patterns(synthetic_ohlcv)
    assert "active_pattern_name" in df_pat.columns
    assert "pattern_score_modifier" in df_pat.columns
    assert len(df_pat) == len(synthetic_ohlcv)
    assert df_pat["pat_hammer"].isin([0, 1]).all()
    assert df_pat["pat_doji"].isin([0, 1]).all()


def test_compute_technical_score(synthetic_ohlcv):
    score_res = compute_technical_score(synthetic_ohlcv)
    assert 0.0 <= score_res["total_score"] <= 100.0
    assert score_res["rating"] in ["Strong Bullish", "Bullish", "Neutral", "Bearish", "Strong Bearish"]
    sub = score_res["subscores"]
    assert 0.0 <= sub["trend"] <= 35.0
    assert 0.0 <= sub["momentum"] <= 25.0
    assert 0.0 <= sub["volatility"] <= 20.0
    assert 0.0 <= sub["volume"] <= 20.0
    assert isinstance(score_res["signals"], list)
    assert "Technical score" in score_res["summary"]
