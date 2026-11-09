"""Unit tests for Technical Analysis Engine.

Validates indicator calculations, warm-up handling, multi-pattern concurrent detection,
and 0-100 technical scoring integrity.
"""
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

    assert (df_ind["rsi_14"].dropna() >= 0).all() and (df_ind["rsi_14"].dropna() <= 100).all()
    assert (df_ind["stoch_k"].dropna() >= 0).all() and (df_ind["stoch_k"].dropna() <= 100).all()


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


def test_multiple_candlestick_patterns_concurrent():
    """Verify independent pattern evaluation: a single candle can register multiple patterns."""
    # Construct 3 candles where candle 3 is simultaneously Bullish Engulfing and Bullish Marubozu
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    df = pd.DataFrame({
        "open":   [100.0, 100.0, 88.0],
        "high":   [101.0, 101.0, 105.0],
        "low":    [99.0,   89.0,  88.0],
        "close":  [100.0,  90.0, 105.0],
        "volume": [1000,   1000, 2000]
    }, index=dates)

    res = detect_candlestick_patterns(df)
    last_row = res.iloc[-1]

    # Both patterns must be recognized independently
    assert last_row["pat_bullish_engulfing"] == 1
    assert last_row["pat_bullish_marubozu"] == 1

    # Active pattern name must list both
    assert "Bullish Engulfing" in last_row["active_pattern_name"]
    assert "Bullish Marubozu" in last_row["active_pattern_name"]

    # Modifier is capped to +7.0
    assert last_row["pattern_score_modifier"] == 7.0
    assert last_row["active_pattern_type"] == "bullish"


def test_indicator_warmup_insufficient_history():
    """Verify min_periods enforcement: 50-bar history produces NaN for 200-period indicators."""
    dates = pd.date_range("2024-01-01", periods=50, freq="B")
    np.random.seed(123)
    close = 50.0 + np.cumsum(np.random.randn(50) * 0.8)
    df = pd.DataFrame({
        "open": close - 0.2, "high": close + 0.5, "low": close - 0.5,
        "close": close, "volume": np.random.randint(50_000, 200_000, 50)
    }, index=dates)

    df_ind = calculate_technical_indicators(df)

    # 200-period indicators must be all-NaN
    assert df_ind["sma_200"].isna().all()
    assert df_ind["ema_200"].isna().all()

    # Short-period indicators must be calculated
    assert df_ind["sma_20"].dropna().shape[0] == 31  # 50 - 20 + 1
    assert df_ind["ema_20"].dropna().shape[0] >= 31

    # Score calculation must handle missing 200-period trend gracefully by scaling available trend
    score_res = compute_technical_score(df)
    assert 0.0 <= score_res["total_score"] <= 100.0
    assert 0.0 <= score_res["subscores"]["trend"] <= 35.0
    # Must flag the shorter history in signals
    assert any("EMA 200 pending" in s or "50 bars" in s for s in score_res["signals"])
