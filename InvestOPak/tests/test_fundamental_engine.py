"""Unit tests for Fundamental Analysis Engine and Point-in-Time Data Management."""
import pytest

from backend.fundamental_data import get_point_in_time_statements
from backend.fundamental_engine import (
    calculate_fundamental_ratios,
    compute_fundamental_score,
)


def test_point_in_time_exclusion():
    """Verify that statements published after as_of_date are never visible (zero look-ahead bias)."""
    # OGDC Q1 2024 was published 2024-04-25.
    # An as_of_date before that (e.g. 2024-03-01) must NOT contain the 2024-03-31 statement.
    stmts_before = get_point_in_time_statements("OGDC", "2024-03-01")
    for s in stmts_before:
        assert s["published_at"] <= "2024-03-01 23:59:59+05:00"

    stmts_after = get_point_in_time_statements("OGDC", "2024-05-01")
    assert len(stmts_after) > len(stmts_before)


def test_calculate_fundamental_ratios():
    res = calculate_fundamental_ratios("OGDC", "2026-11-01", current_price=310.0)
    assert res["symbol"] == "OGDC"
    assert res["available_statements_count"] > 0
    r = res["ratios"]
    assert r["ttm_revenue_m"] > 0
    assert r["ttm_net_income_m"] > 0
    assert r["roe_pct"] > 0
    assert r["roa_pct"] > 0
    assert r["net_margin_pct"] > 0
    assert r["pe_ratio"] is not None and r["pe_ratio"] > 0
    assert r["pb_ratio"] is not None and r["pb_ratio"] > 0
    assert r["debt_to_equity"] > 0


def test_compute_fundamental_score():
    score_res = compute_fundamental_score("SYS", "2026-11-01", current_price=450.0)
    assert 0.0 <= score_res["total_score"] <= 100.0
    assert score_res["rating"] in [
        "Strong Fundamental Health", "Good Fundamental Health",
        "Moderate / Fair Health", "Weak / Elevated Risk", "Distressed / High Risk"
    ]
    sub = score_res["subscores"]
    assert 0.0 <= sub["profitability"] <= 30.0
    assert 0.0 <= sub["valuation"] <= 25.0
    assert 0.0 <= sub["solvency"] <= 25.0
    assert 0.0 <= sub["growth"] <= 20.0
    assert isinstance(score_res["signals"], list)
    assert len(score_res["signals"]) > 0
