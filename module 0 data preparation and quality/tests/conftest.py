"""Pytest configuration and synthetic-only fixtures for Module 0."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

MODULE_ROOT = Path(__file__).resolve().parent.parent
if str(MODULE_ROOT) not in sys.path:
    sys.path.insert(0, str(MODULE_ROOT))


@pytest.fixture
def synthetic_clean_ohlcv() -> pd.DataFrame:
    """Generate 250 trading days of clean synthetic OHLCV bars for 2 tickers."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2025-01-01", periods=250)
    rows = []
    for sym, base_p in (("OGDC", 150.0), ("LUCK", 900.0)):
        prices = base_p * np.cumprod(1.0 + rng.normal(0.0005, 0.015, size=len(dates)))
        for dt, c in zip(dates, prices):
            o = c * (1.0 + rng.uniform(-0.005, 0.005))
            h = max(o, c) * (1.0 + rng.uniform(0.001, 0.01))
            l = min(o, c) * (1.0 - rng.uniform(0.001, 0.01))
            v = int(rng.integers(50_000, 500_000))
            d_str = dt.strftime("%Y-%m-%d")
            rows.append(
                {
                    "canonical_company_id": f"PSX:{sym}",
                    "original_ticker": sym,
                    "canonical_ticker": sym,
                    "effective_ticker": sym,
                    "trading_date": d_str,
                    "available_from_timestamp": f"{d_str}T15:30:00+05:00",
                    "availability_session": "POST_CLOSE",
                    "open": round(float(o), 2),
                    "high": round(float(h), 2),
                    "low": round(float(l), 2),
                    "close": round(float(c), 2),
                    "volume": float(v),
                    "is_flat_ohlc": False,
                    "non_calendar_day_flag": False,
                }
            )
    return pd.DataFrame(rows)
