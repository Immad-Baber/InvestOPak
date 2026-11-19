"""Unit tests for Forward Paper Trading Engine safeguards.

Verifies:
1. Append-only ledger behavior and duplicate prediction rejection.
2. Immutability of recorded predictions (historical rewriting prevention).
3. Strict 20-trading-day horizon lock (no premature maturity or evaluation).
4. Correct reconciliation and metric gating once 20 trading sessions elapse.
"""
import shutil
import tempfile
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import pytest

import sys
module_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(module_root))

from evaluation.forward_paper_trading import ForwardPaperTradingEngine

@pytest.fixture
def temp_engine_env(tmp_path):
    """Fixture providing an isolated environment with temporary forward ledgers."""
    ledger_path = tmp_path / "prediction_ledger.csv"
    trades_path = tmp_path / "paper_trade_ledger.csv"
    equity_path = tmp_path / "paper_equity_curve.csv"
    prices_dir = tmp_path / "prices"
    prices_dir.mkdir(parents=True, exist_ok=True)

    # Monkeypatch paths in forward_paper_trading module
    import evaluation.forward_paper_trading as fpt
    orig_pred = fpt.PREDICTIONS_CSV
    orig_trade = fpt.TRADES_CSV
    orig_eq = fpt.EQUITY_CSV
    orig_metrics = fpt.METRICS_JSON

    fpt.PREDICTIONS_CSV = ledger_path
    fpt.TRADES_CSV = trades_path
    fpt.EQUITY_CSV = equity_path
    fpt.METRICS_JSON = tmp_path / "forward_testing_status.json"

    engine = ForwardPaperTradingEngine(
        initial_capital=10_000_000.0,
        max_positions=10,
        holding_period_days=20,
        round_trip_fee_bps=70.0
    )

    yield engine, tmp_path, prices_dir

    # Teardown
    fpt.PREDICTIONS_CSV = orig_pred
    fpt.TRADES_CSV = orig_trade
    fpt.EQUITY_CSV = orig_eq
    fpt.METRICS_JSON = orig_metrics


def test_duplicate_prediction_prevention(temp_engine_env):
    """Confirm duplicate predictions on the same date/ticker/model are rejected."""
    engine, tmp_path, _ = temp_engine_env

    # 1. First log
    p1 = engine.log_prediction(
        prediction_date="2026-03-01",
        ticker="OGDC",
        model_version="v3_technical_expanded",
        entry_price=150.0,
        predicted_direction=2,
        expected_return_pct=5.5,
        confidence=0.65
    )
    assert p1["prediction_id"] == 1

    # 2. Duplicate log attempt with different return expectation
    p2 = engine.log_prediction(
        prediction_date="2026-03-01",
        ticker="OGDC",
        model_version="v3_technical_expanded",
        entry_price=155.0,  # Attempt to modify entry price
        predicted_direction=0,  # Attempt to flip direction
        expected_return_pct=-3.0,
        confidence=0.80
    )
    # Must return original prediction without updating
    assert p2["prediction_id"] == 1
    assert p2["entry_price"] == 150.0
    assert p2["predicted_direction"] == 2

    # Verify ledger only has 1 row
    import evaluation.forward_paper_trading as fpt
    df = pd.read_csv(fpt.PREDICTIONS_CSV)
    assert len(df) == 1
    assert df.loc[0, "entry_price"] == 150.0
    assert df.loc[0, "predicted_direction"] == 2


def test_premature_evaluation_prevention(temp_engine_env):
    """Confirm predictions with fewer than 20 trading sessions CANNOT mature."""
    engine, tmp_path, prices_dir = temp_engine_env

    # Log prediction on 2026-03-01
    engine.log_prediction(
        prediction_date="2026-03-01",
        ticker="SYS",
        model_version="v3_technical_expanded",
        entry_price=400.0,
        predicted_direction=2,
        expected_return_pct=8.0,
        confidence=0.72
    )

    # Create price file with only 15 sessions (less than 20-day horizon)
    dates = pd.date_range("2026-03-01", periods=15, freq="B")
    df_prices = pd.DataFrame({
        "date": dates,
        "raw_close": [400.0 + i * 2.0 for i in range(15)]
    })
    df_prices.to_csv(prices_dir / "SYS.csv", index=False)

    # Attempt reconciliation
    status = engine.reconcile_matured_predictions(prices_dir=prices_dir)

    assert status["matured_predictions_count"] == 0
    assert status["pending_immature_predictions_count"] == 1
    assert status["status"] == "AWAITING_MATURITY"
    assert status["performance_reportable"] is False

    import evaluation.forward_paper_trading as fpt
    df_preds = pd.read_csv(fpt.PREDICTIONS_CSV)
    assert df_preds.loc[0, "matured"] == False
    assert pd.isna(df_preds.loc[0, "maturity_date"])
    assert pd.isna(df_preds.loc[0, "actual_return_pct"])


def test_maturity_evaluation_at_20_trading_days(temp_engine_env):
    """Confirm prediction matures exactly on day 20 and calculates metrics accurately."""
    engine, tmp_path, prices_dir = temp_engine_env

    engine.log_prediction(
        prediction_date="2026-03-01",
        ticker="LUCK",
        model_version="v3_technical_expanded",
        entry_price=800.0,
        predicted_direction=2,
        expected_return_pct=6.0,
        confidence=0.68
    )

    # Create price file with exactly 21 sessions (Day 0 + 20 holding days)
    dates = pd.date_range("2026-03-01", periods=21, freq="B")
    prices = [800.0] * 20 + [880.0]  # Exit at 880 (+10.0%)
    df_prices = pd.DataFrame({
        "date": dates,
        "raw_close": prices
    })
    df_prices.to_csv(prices_dir / "LUCK.csv", index=False)

    status = engine.reconcile_matured_predictions(prices_dir=prices_dir)

    assert status["matured_this_cycle"] == 1
    assert status["matured_predictions_count"] == 1
    assert status["pending_immature_predictions_count"] == 0

    import evaluation.forward_paper_trading as fpt
    df_preds = pd.read_csv(fpt.PREDICTIONS_CSV)
    assert df_preds.loc[0, "matured"] == True
    assert df_preds.loc[0, "actual_exit_price"] == 880.0
    assert df_preds.loc[0, "actual_return_pct"] == 10.0
    assert df_preds.loc[0, "directional_hit"] == True
    assert df_preds.loc[0, "maturity_date"] == str(dates[-1].date())
