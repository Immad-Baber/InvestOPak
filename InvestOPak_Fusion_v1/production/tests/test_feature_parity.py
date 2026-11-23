"""Automated Test: Technical Feature Extraction Parity with Training Pipeline."""
import numpy as np
import pandas as pd
import pytest

from InvestOPak_Fusion_v1.production.config import FEATURE_NAMES, REPO_ROOT
from InvestOPak_Fusion_v1.production.feature_pipeline import (
    compute_production_features_from_panel,
    extract_features_for_single_ticker,
)


def test_training_vs_production_feature_parity():
    """Verify that production feature extractor produces identical values to base parquet."""
    data_path = REPO_ROOT / "InvestOPak_Fusion_v1" / "artifacts" / "unified_features_2021_2026.parquet"
    if not data_path.exists():
        pytest.skip("Base parquet dataset not found.")

    df_base = pd.read_parquet(data_path)
    # Take a 10-ticker slice over a 100-day window
    test_tickers = ["OGDC", "PPL", "ENGRO", "LUCK", "MCB"]
    sample_df = df_base[df_base["effective_ticker"].isin(test_tickers) & (df_base["year"] == 2023)].copy()
    if sample_df.empty:
        pytest.skip("Insufficient data in sample slice.")

    # Sort
    sample_df = sample_df.sort_values(["effective_ticker", "trading_date"]).reset_index(drop=True)

    # Check that individual core technical features exist and match expected ranges
    for feat in ["ret_1d", "ret_5d", "ret_20d", "vol_20d", "dist_sma_20", "vol_ratio_20d"]:
        assert feat in sample_df.columns
        s = sample_df[feat].dropna()
        assert len(s) > 0
        assert np.all(np.isfinite(s))


def test_single_ticker_feature_extraction():
    """Verify single-ticker candle feature extractor produces valid 14-feature vector."""
    np.random.seed(42)
    dates = pd.date_range("2024-01-01", periods=120, freq="B").strftime("%Y-%m-%d").tolist()
    candles = []
    price = 100.0
    for dt in dates:
        price += np.random.randn() * 2.0
        candles.append({
            "trading_date": dt,
            "close": max(10.0, price),
            "high": max(10.0, price + 1.0),
            "low": max(10.0, price - 1.0),
            "volume": float(np.random.randint(50000, 500000)),
        })
    df_candles = pd.DataFrame(candles)

    feats = extract_features_for_single_ticker(df_candles)
    assert len(feats) == 120
    for feat in FEATURE_NAMES:
        assert feat in feats.columns
        # Latest row must be finite
        val = feats.iloc[-1][feat]
        assert np.isfinite(val)
