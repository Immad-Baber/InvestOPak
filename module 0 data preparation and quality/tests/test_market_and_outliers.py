"""Tests for OHLCV cleaning, conflict preservation, trading calendar, corporate actions & outliers."""

from __future__ import annotations

import pandas as pd

from alignment.ticker_registry import PSXTickerRegistry
from cleaning.market_cleaner import clean_ohlcv_dataframe
from outliers.market_anomalies import detect_market_anomalies
from validation.market_validator import validate_market_ohlcv


def test_ohlcv_cleaning_quarantines_invalid_and_separates_conflicts():
    reg = PSXTickerRegistry()
    cal = pd.DatetimeIndex(["2026-01-05", "2026-01-06", "2026-01-07", "2026-01-08"])

    raw = pd.DataFrame([
        # Valid row + exact duplicate
        {"symbol": "OGDC", "date": "2026-01-05", "open": 100, "high": 105, "low": 99, "close": 104, "volume": 10000, "adj_factor": 1.0, "adj_close": 104},
        {"symbol": "OGDC", "date": "2026-01-05", "open": 100, "high": 105, "low": 99, "close": 104, "volume": 10000, "adj_factor": 1.0, "adj_close": 104},
        # Conflicting close on same date (must NOT silently pick one!)
        {"symbol": "OGDC", "date": "2026-01-06", "open": 104, "high": 108, "low": 103, "close": 107, "volume": 12000, "adj_factor": 1.0, "adj_close": 107},
        {"symbol": "OGDC", "date": "2026-01-06", "open": 104, "high": 108, "low": 103, "close": 105, "volume": 12000, "adj_factor": 1.0, "adj_close": 105},
        # Invalid high < low -> quarantine
        {"symbol": "OGDC", "date": "2026-01-07", "open": 100, "high": 95, "low": 102, "close": 100, "volume": 5000, "adj_factor": 1.0, "adj_close": 100},
        # Negative volume -> quarantine
        {"symbol": "OGDC", "date": "2026-01-08", "open": 100, "high": 105, "low": 99, "close": 103, "volume": -50, "adj_factor": 1.0, "adj_close": 103},
        # Corrupted adj_factor (1e28, adj_close=0) -> preserve raw prices, nullify corrupt adj_close
        {"symbol": "LUCK", "date": "2026-01-05", "open": 800, "high": 820, "low": 795, "close": 815, "volume": 20000, "adj_factor": 3.9e28, "adj_close": 0.0},
        # Mis-ingested filename as ticker -> quarantine
        {"symbol": "PSX_2025_FULL_DATA", "date": "2026-01-05", "open": 10, "high": 11, "low": 9, "close": 10.5, "volume": 100, "adj_factor": 1.0, "adj_close": 10.5},
        # Weekend / non-calendar day -> flagged, not silently fabricated
        {"symbol": "LUCK", "date": "2026-01-10", "open": 815, "high": 825, "low": 810, "close": 820, "volume": 5000, "adj_factor": 1.0, "adj_close": 820},
    ])

    cleaned, quarantined, conflicts, stats = clean_ohlcv_dataframe(raw, "syn_test", reg, verified_calendar=cal)
    assert stats["exact_duplicates_removed"] == 1
    assert len(conflicts) == 2
    assert len(quarantined) == 3  # high<low, neg vol, PSX_2025_FULL_DATA
    assert len(cleaned) == 3      # OGDC 01-05, LUCK 01-05, LUCK 01-10

    # Corrupt adj_factor on LUCK must NOT claim adjusted price=0.0; raw close preserved!
    luck_row = cleaned[(cleaned["effective_ticker"] == "LUCK") & (cleaned["trading_date"] == "2026-01-05")].iloc[0]
    assert luck_row["close"] == 815.0
    assert pd.isna(luck_row["adj_close"])
    assert luck_row["adjustment_status"] == "RAW_PRESERVED_UNVERIFIED_OR_CORRUPT_ADJ"

    # Weekend row flagged
    wknd_row = cleaned[(cleaned["effective_ticker"] == "LUCK") & (cleaned["trading_date"] == "2026-01-10")].iloc[0]
    assert bool(wknd_row["is_weekend"]) is True

    val = validate_market_ohlcv(cleaned)
    assert val["passed"] is True


def test_outlier_classifier_distinguishes_corporate_action_vs_suspected_error():
    df = pd.DataFrame([
        {"effective_ticker": "OGDC", "trading_date": "2026-02-01", "open": 100, "high": 102, "low": 99, "close": 100, "volume": 50000},
        # -50% drop coinciding with a 100% bonus announcement -> VERIFIED_VALID
        {"effective_ticker": "OGDC", "trading_date": "2026-02-02", "open": 50, "high": 52, "low": 49, "close": 50, "volume": 60000},
        # +400% single-day jump with NO corporate action -> SUSPECTED_ERROR
        {"effective_ticker": "OGDC", "trading_date": "2026-02-15", "open": 250, "high": 255, "low": 245, "close": 250, "volume": 55000},
    ])
    payouts = pd.DataFrame([{"symbol": "OGDC", "announcement_date": "2026-02-02", "payout_type": "bonus"}])
    anom_df, summary = detect_market_anomalies(df, corporate_payouts_df=payouts)
    by_date = dict(zip(anom_df["trading_date"], anom_df["classification"]))
    assert by_date["2026-02-02"] == "VERIFIED_VALID"
    assert by_date["2026-02-15"] == "SUSPECTED_ERROR"
