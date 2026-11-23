"""Unit Tests for Duplicate-OHLCV Replay Detector."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

V3_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(V3_DIR))

from v3_src.duplicate_replay_detector import (
    clean_duplicate_ohlcv_replays,
    detect_duplicate_ohlcv_replays,
)


def test_detect_duplicate_ohlcv_replays_synthetic():
    """Verify that a synthetic copy-paste date replay across 10 tickers is flagged accurately."""
    tickers = [f"TICKER_{i}" for i in range(20)]
    dates = ["2024-10-14", "2024-10-15", "2024-10-16"]

    records = []
    rng = np.random.default_rng(42)
    for dt in dates:
        for tk in tickers:
            records.append({
                "effective_ticker": tk,
                "trading_date": dt,
                "open": round(float(rng.uniform(50, 100)), 2),
                "high": round(float(rng.uniform(100, 120)), 2),
                "low": round(float(rng.uniform(40, 50)), 2),
                "close": round(float(rng.uniform(50, 100)), 2),
                "volume": float(rng.integers(10_000, 500_000)),
            })

    base_df = pd.DataFrame(records)

    # 1. Clean dataset test
    flags_clean, summary_clean = detect_duplicate_ohlcv_replays(base_df, min_matching_tickers=5)
    assert summary_clean["is_clean"] is True
    assert flags_clean.empty

    # 2. Inject corrupted replay: copy 2024-10-15 bars under 2026-10-15 for 12 tickers
    corrupted_subset = base_df[base_df["trading_date"] == "2024-10-15"].head(12).copy()
    corrupted_subset["trading_date"] = "2026-10-15"

    polluted_df = pd.concat([base_df, corrupted_subset], ignore_index=True)

    flags, summary = detect_duplicate_ohlcv_replays(polluted_df, min_matching_tickers=5)
    assert summary["is_clean"] is False
    assert len(flags) == 1
    assert flags.iloc[0]["earlier_date"] == "2024-10-15"
    assert flags.iloc[0]["replayed_date"] == "2026-10-15"
    assert flags.iloc[0]["matching_ticker_count"] == 12

    # 3. Test automatic cleaning
    cleaned_df, clean_summary = clean_duplicate_ohlcv_replays(polluted_df, min_matching_tickers=5)
    assert clean_summary["rows_excised"] == 12
    assert "2026-10-15" not in cleaned_df["trading_date"].values
    assert len(cleaned_df) == len(base_df)
