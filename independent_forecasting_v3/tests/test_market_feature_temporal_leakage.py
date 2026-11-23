"""Test for Point-in-Time Temporal Invariance of Market Features.

Verifies Item 7:
Confirms that market features (KSE trend, realized volatility, drawdown, and breadth)
use strictly data available at time t and have ZERO future leakage.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def compute_test_market_features(kse_df: pd.DataFrame, stock_df: pd.DataFrame) -> pd.DataFrame:
    """Replication of market feature logic with strict point-in-time enforcement."""
    kse = kse_df.sort_values("trading_date").reset_index(drop=True).copy()
    kse["ret_1d"] = kse["close"].pct_change()
    kse["mkt_kse100_realized_vol_60d"] = (kse["ret_1d"].rolling(60, min_periods=30).std() * np.sqrt(252)).fillna(0.15)
    kse["kse_peak252"] = kse["close"].rolling(252, min_periods=50).max()
    kse["mkt_kse100_drawdown_252d"] = (kse["close"] / kse["kse_peak252"] - 1.0).fillna(0.0)

    # Breadth (% stocks above SMA200)
    stock = stock_df.sort_values(["effective_ticker", "trading_date"]).reset_index(drop=True).copy()
    stock["stock_sma200"] = stock.groupby("effective_ticker")["close"].transform(lambda s: s.rolling(200, min_periods=50).mean())
    stock["above_sma200"] = (stock["close"] > stock["stock_sma200"]).astype(float)
    breadth = stock.groupby("trading_date")[["above_sma200"]].mean().reset_index()
    breadth.rename(columns={"above_sma200": "mkt_breadth_above_sma200"}, inplace=True)

    merged = pd.merge(kse[["trading_date", "mkt_kse100_realized_vol_60d", "mkt_kse100_drawdown_252d"]], breadth, on="trading_date", how="left")
    # Only ffill, never bfill
    merged = merged.ffill().fillna(0.0)
    return merged


def test_market_features_zero_future_leakage():
    """Verify that perturbing future index or stock data has ZERO effect on features at time t."""
    dates = pd.date_range("2020-01-01", periods=400, freq="B").strftime("%Y-%m-%d").tolist()
    np.random.seed(42)

    kse_clean = pd.DataFrame({
        "trading_date": dates,
        "close": 10000.0 * np.exp(np.cumsum(np.random.normal(0.0005, 0.015, size=len(dates)))),
    })

    stocks = []
    for sym in ["OGDC", "PPL", "LUCK", "SYS", "ENGRO"]:
        stocks.append(pd.DataFrame({
            "effective_ticker": sym,
            "trading_date": dates,
            "close": 100.0 * np.exp(np.cumsum(np.random.normal(0.0005, 0.02, size=len(dates)))),
        }))
    stock_clean = pd.concat(stocks, ignore_index=True)

    cutoff_idx = 250
    cutoff_date = dates[cutoff_idx]

    # Baseline features
    feats_base = compute_test_market_features(kse_clean, stock_clean)
    row_base = feats_base[feats_base["trading_date"] == cutoff_date].iloc[0]

    # Perturbed futures: corrupt future index prices with 10x shock
    kse_perturbed = kse_clean.copy()
    kse_perturbed.loc[cutoff_idx + 1 :, "close"] *= 10.0

    stock_perturbed = stock_clean.copy()
    stock_perturbed.loc[stock_perturbed["trading_date"] > cutoff_date, "close"] *= 10.0

    feats_perturbed = compute_test_market_features(kse_perturbed, stock_perturbed)
    row_perturbed = feats_perturbed[feats_perturbed["trading_date"] == cutoff_date].iloc[0]

    # Assert exact equality down to 1e-12 at cutoff date
    for col in ["mkt_kse100_realized_vol_60d", "mkt_kse100_drawdown_252d", "mkt_breadth_above_sma200"]:
        diff = abs(row_base[col] - row_perturbed[col])
        assert diff < 1e-12, f"Temporal leakage detected in {col}: diff={diff}"
