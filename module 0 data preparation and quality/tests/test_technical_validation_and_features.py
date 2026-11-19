"""Tests for technical indicator warm-up periods and perturbation-based future-leakage checks."""

from __future__ import annotations

import pandas as pd

from features.technical_features import TECHNICAL_FEATURE_COLUMNS, compute_clean_technical_features
from validation.technical_validator import audit_existing_technical_dataset, verify_no_future_price_leakage


def test_technical_features_preserve_warmup_and_have_zero_future_leakage(synthetic_clean_ohlcv: pd.DataFrame):
    tech = compute_clean_technical_features(synthetic_clean_ohlcv)
    audit = audit_existing_technical_dataset(tech)
    assert audit["passed"] is True
    assert audit["infinite_values"] == 0
    assert all(v == 0 for v in audit["warmup_nan_violations"].values())

    # Verify first 19 rows of sma_20 and first 199 rows of sma_200 per ticker are strictly NaN
    ogdc = tech[tech["effective_ticker"] == "OGDC"].sort_values("trading_date").reset_index(drop=True)
    assert ogdc["sma_20"].iloc[:19].isna().all()
    assert pd.notna(ogdc["sma_20"].iloc[19])
    assert ogdc["sma_200"].iloc[:199].isna().all()
    assert pd.notna(ogdc["sma_200"].iloc[199])

    # Formal future-price perturbation leakage test
    ogdc_raw = synthetic_clean_ohlcv[synthetic_clean_ohlcv["effective_ticker"] == "OGDC"].copy()
    leak_res = verify_no_future_price_leakage(ogdc_raw, compute_clean_technical_features, TECHNICAL_FEATURE_COLUMNS)
    assert leak_res["passed"] is True
    assert leak_res["leaked_columns"] == []


def test_technical_validator_catches_warmup_bug_like_min_periods_1(synthetic_clean_ohlcv: pd.DataFrame):
    bad = synthetic_clean_ohlcv[synthetic_clean_ohlcv["effective_ticker"] == "OGDC"].copy()
    # Simulate the real bug discovered in psx_technical_indicators_dataset.csv (min_periods=1)
    bad["sma_20"] = bad["close"].rolling(20, min_periods=1).mean()
    bad["sma_200"] = bad["close"].rolling(200, min_periods=1).mean()
    audit = audit_existing_technical_dataset(bad)
    assert audit["passed"] is False
    assert audit["warmup_nan_violations"]["sma_20"] == 19
    assert audit["warmup_nan_violations"]["sma_200"] == 199
