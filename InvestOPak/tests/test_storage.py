"""Tests for PostgreSQL storage layer (app.user_decisions and quant.predictions_log)."""
import pytest
import pandas as pd
import numpy as np
from backend import storage
from backend.db.database import is_postgres_available


@pytest.mark.skipif(not is_postgres_available(), reason="PostgreSQL database offline")
def test_postgres_predictions_and_source_isolation():
    # 1. Log predictions with different sources
    storage.log_prediction("TEST_AAA", "2024-01-01", "Bullish", 0.7, source="live")
    storage.log_prediction("TEST_AAA", "2024-01-01", "Bullish", 0.7, 0.04, hit=1, resolved=1, source="walkforward")

    # 2. Retrieve predictions
    rows = storage.list_predictions("TEST_AAA")
    sources = {r["source"] for r in rows}
    assert "live" in sources
    assert "walkforward" in sources

    # 3. List resolved
    resolved = storage.list_resolved_predictions(ticker="TEST_AAA", source="walkforward")
    assert len(resolved) >= 1
    assert resolved[0]["hit"] == 1


@pytest.mark.skipif(not is_postgres_available(), reason="PostgreSQL database offline")
def test_postgres_resolve_predictions_with_synthetic_stock():
    # 1. Log unresolved predictions: one with sufficient future data, one without
    storage.log_prediction("TEST_SYN", "2024-01-01", "Bullish", 0.8, source="test_run")
    storage.log_prediction("TEST_LATE", "2024-02-15", "Bearish", 0.75, source="test_run")

    # 2. Build daily price series
    dates = pd.date_range("2024-01-01", periods=35, freq="D")
    prices = np.linspace(100, 115, 35)
    df_syn = pd.DataFrame(
        {"close": prices, "open": prices, "high": prices, "low": prices, "volume": 1000},
        index=dates
    )

    late_dates = pd.date_range("2024-02-15", periods=5, freq="D")
    df_late = pd.DataFrame(
        {"close": [50.0] * 5, "open": [50.0] * 5, "high": [50.0] * 5, "low": [50.0] * 5, "volume": 500},
        index=late_dates
    )

    mock_loader = {"TEST_SYN": df_syn, "TEST_LATE": df_late}
    res = storage.resolve_predictions(load_stock_fn=lambda t: mock_loader.get(t), horizon=20)

    assert res["pending_checked"] >= 2

    # TEST_SYN should be resolved
    syn_resolved = storage.list_resolved_predictions(ticker="TEST_SYN")
    assert len(syn_resolved) >= 1
    assert syn_resolved[0]["resolved"] == 1
    assert syn_resolved[0]["hit"] == 1


@pytest.mark.skipif(not is_postgres_available(), reason="PostgreSQL database offline")
def test_postgres_user_decisions():
    session_id = "pytest_session_999"
    res = storage.log_decision(session_id, "OGDC", "buy", ["RSI", "MACD"], "Testing decision log")
    assert res["id"] is not None

    decisions = storage.list_decisions(session_id)
    assert len(decisions) >= 1
    assert decisions[-1]["session_id"] == session_id
    assert decisions[-1]["action"] == "buy"
    assert "RSI" in decisions[-1]["indicators"]
