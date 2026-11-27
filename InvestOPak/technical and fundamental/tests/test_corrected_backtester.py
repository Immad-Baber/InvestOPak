"""Unit tests for the Corrected Capital-Constrained Portfolio Backtester."""
import pytest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from evaluation.corrected_backtester import CorrectedPortfolioBacktester


@pytest.fixture
def sample_market_data():
    """Create 40 trading days of simulated price data for 3 stocks."""
    dates = pd.date_range("2026-01-01", periods=40, freq="B")
    records = []
    for d in dates:
        # Stock A: steady 1% daily gain
        # Stock B: flat price 100.0
        # Stock C: steady 1% daily loss
        day_idx = (d - dates[0]).days
        records.append({"date": d, "ticker": "STOCK_A", "raw_close": 100.0 * (1.01 ** day_idx)})
        records.append({"date": d, "ticker": "STOCK_B", "raw_close": 100.0})
        records.append({"date": d, "ticker": "STOCK_C", "raw_close": 100.0 * (0.99 ** day_idx)})
    return pd.DataFrame(records)


def test_20_day_holding_period(sample_market_data):
    """Test 1: Verify positions are held for exactly 20 trading days."""
    backtester = CorrectedPortfolioBacktester(initial_capital=1_000_000, max_positions=5, holding_period_days=20)
    
    # Signal: buy STOCK_A on day 0 only
    signals = np.zeros(len(sample_market_data), dtype=int)
    signals[0] = 2 # First row is STOCK_A on day 0
    
    trades, equity, metrics = backtester.run_simulation(sample_market_data, signals)
    
    assert len(trades) >= 1
    first_trade = trades.iloc[0]
    assert first_trade["held_trading_days"] == 20
    assert first_trade["exit_reason"] == "20_day_horizon_reached"


def test_capital_constraints_and_no_leverage(sample_market_data):
    """Test 2: Verify total invested capital never exceeds portfolio equity and cash never goes negative."""
    backtester = CorrectedPortfolioBacktester(initial_capital=1_000_000, max_positions=2)
    # Buy signals everywhere
    signals = np.full(len(sample_market_data), 2, dtype=int)
    
    trades, equity, metrics = backtester.run_simulation(sample_market_data, signals)
    
    # Cash must never be negative
    assert (equity["cash_pkr"] >= 0).all()
    # Number of open positions must never exceed max_positions (2)
    assert (equity["open_positions"] <= 2).all()
    # Total invested must never exceed total equity
    assert (equity["invested_pkr"] <= equity["total_equity_pkr"]).all()


def test_no_overlapping_double_counting(sample_market_data):
    """Test 3: Verify single trade does NOT compound daily.
    
    For STOCK_B (flat price 100.0), gross return must be exactly 0.0%.
    Net return must be exactly -0.70% (paying 35 bps entry + 35 bps exit).
    """
    backtester = CorrectedPortfolioBacktester(initial_capital=1_000_000, max_positions=5, round_trip_fee_bps=70.0)
    
    # Buy STOCK_B on day 0
    signals = np.zeros(len(sample_market_data), dtype=int)
    # STOCK_B is at index 1
    signals[1] = 2
    
    trades, equity, metrics = backtester.run_simulation(sample_market_data, signals)
    
    b_trades = trades[trades["ticker"] == "STOCK_B"]
    assert not b_trades.empty
    t = b_trades.iloc[0]
    assert t["gross_return_pct"] == 0.0
    # Net return after 70 bps round trip should be approximately -0.70%
    assert abs(t["net_return_pct"] - (-0.70)) < 0.05


def test_entry_and_exit_transaction_costs(sample_market_data):
    """Test 4: Verify exact transaction fees on entry and exit."""
    fee_bps = 70.0
    backtester = CorrectedPortfolioBacktester(initial_capital=1_000_000, max_positions=1, round_trip_fee_bps=fee_bps)
    
    signals = np.zeros(len(sample_market_data), dtype=int)
    signals[1] = 2 # STOCK_B flat 100.0
    
    trades, equity, metrics = backtester.run_simulation(sample_market_data, signals)
    t = trades.iloc[0]
    
    # Effective entry price = 100 * (1 + 0.0035) = 100.35
    # Effective exit price = 100 * (1 - 0.0035) = 99.65
    expected_net_ret = (99.65 / 100.35 - 1.0) * 100.0
    assert abs(t["net_return_pct"] - expected_net_ret) < 0.01


def test_daily_mark_to_market_equity(sample_market_data):
    """Test 5: Verify total equity equals cash + sum(shares * close) on every day."""
    backtester = CorrectedPortfolioBacktester(initial_capital=1_000_000, max_positions=5)
    signals = np.random.choice([0, 2], size=len(sample_market_data))
    
    trades, equity, metrics = backtester.run_simulation(sample_market_data, signals)
    
    diff = (equity["total_equity_pkr"] - (equity["cash_pkr"] + equity["invested_pkr"])).abs()
    assert (diff <= 0.02).all()
