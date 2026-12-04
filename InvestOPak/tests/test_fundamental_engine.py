"""Unit tests for Fundamental Analysis Engine and Point-in-Time Data Management.

Validates zero look-ahead bias (intraday publication timestamps), loss-making P/E handling,
commercial bank capital adequacy solvency modeling, synthetic data isolation, and edge cases.
"""
from unittest.mock import patch
import pytest

from backend.fundamental_data import get_point_in_time_statements
from backend.fundamental_engine import (
    calculate_fundamental_ratios,
    compute_fundamental_score,
)


def test_point_in_time_exclusion():
    """Verify that statements published after as_of_date are never visible (zero look-ahead bias)."""
    stmts_before = get_point_in_time_statements("OGDC", "2024-03-01")
    for s in stmts_before:
        assert s["published_at"] <= "2024-03-01 23:59:59+05:00"

    stmts_after = get_point_in_time_statements("OGDC", "2024-05-01")
    assert len(stmts_after) > len(stmts_before)


def test_intraday_point_in_time_gating():
    """Verify that an intraday announcement at 12:15 PM is not leaked before market open."""
    # OGDC Q1 2024 was published at 2024-04-25 12:15:00+05:00.
    # A query at market open (09:15 AM) or a date-only string ("2024-04-25") must NOT see it.
    stmts_morning = get_point_in_time_statements("OGDC", "2024-04-25 09:15:00+05:00")
    stmts_date_only = get_point_in_time_statements("OGDC", "2024-04-25")
    stmts_afternoon = get_point_in_time_statements("OGDC", "2024-04-25 15:00:00+05:00")

    assert len(stmts_morning) == len(stmts_date_only)
    assert len(stmts_afternoon) == len(stmts_morning) + 1

    # Verify latest statement in afternoon is the newly published report
    assert stmts_afternoon[-1]["published_at"] == "2024-04-25 12:15:00+05:00"
    assert stmts_afternoon[-1]["period_end"] == "2024-03-31"


def test_negative_or_zero_eps_valuation_scoring():
    """Verify loss-making companies receive 0 valuation points for P/E when market price is known."""
    mock_stmt = [{
        "period_end": "2024-03-31",
        "published_at": "2024-04-20 10:00:00+05:00",
        "revenue": 5000.0,
        "net_income": -450.0,
        "operating_cash_flow": -120.0,
        "total_assets": 12000.0,
        "total_equity": 6000.0,
        "total_liabilities": 6000.0,
        "shares_outstanding": 100.0,
        "eps": -4.5,
        "is_synthetic": False,
        "data_origin": "mock"
    }]

    with patch("backend.fundamental_engine.get_point_in_time_statements", return_value=mock_stmt):
        ratios_res = calculate_fundamental_ratios("LOSER", "2024-05-01", current_price=50.0)
        assert ratios_res["earnings_status"] == "loss_making"
        assert ratios_res["ratios"]["pe_ratio"] is None
        assert ratios_res["ratios"]["ttm_eps"] == -18.0  # -4.5 * 4 scale

        score_res = compute_fundamental_score("LOSER", "2024-05-01", current_price=50.0)
        # Loss-making firms must receive 0 for profitability and 0 for P/E
        assert score_res["subscores"]["profitability"] == 0.0
        # Valuation score has 0 for P/E + points for valid P/B
        assert score_res["subscores"]["valuation"] <= 12.0
        assert any("Unprofitable company (Negative TTM EPS" in s for s in score_res["signals"])


def test_missing_price_neutral_points():
    """Verify that missing market price gives neutral valuation points, distinct from loss-making."""
    mock_stmt = [{
        "period_end": "2024-03-31",
        "published_at": "2024-04-20 10:00:00+05:00",
        "revenue": 5000.0,
        "net_income": 450.0,
        "operating_cash_flow": 500.0,
        "total_assets": 12000.0,
        "total_equity": 6000.0,
        "total_liabilities": 6000.0,
        "shares_outstanding": 100.0,
        "eps": 4.5,
        "is_synthetic": False,
        "data_origin": "mock"
    }]

    with patch("backend.fundamental_engine.get_point_in_time_statements", return_value=mock_stmt):
        score_no_price = compute_fundamental_score("PROFIT", "2024-05-01", current_price=None)
        assert score_no_price["subscores"]["valuation"] == 12.5  # 6.5 neutral P/E + 6.0 neutral P/B
        assert any("Market price quote unavailable" in s for s in score_no_price["signals"])


def test_commercial_bank_solvency_scoring():
    """Verify banking sector uses Capital Adequacy (Equity/Assets) instead of corporate D/E."""
    r = calculate_fundamental_ratios("MCB", "2026-11-01", current_price=220.0)
    assert r["sector"] == "Commercial Banks"
    assert r["ratios"]["equity_ratio_pct"] >= 8.0  # MCB is ~11.38%

    score_res = compute_fundamental_score("MCB", "2026-11-01", current_price=220.0)
    # Bank solvency should score full or near-full marks, NOT penalised for high deposits
    assert score_res["subscores"]["solvency"] >= 20.0
    assert any("bank capital adequacy" in s.lower() for s in score_res["signals"])


def test_synthetic_data_isolation():
    """Verify authentic vs synthetic isolation: allow_synthetic=False prevents mock leakage."""
    # Unknown ticker with allow_synthetic=False
    stmts_no_syn = get_point_in_time_statements("UNKNOWN_TICKER", "2026-11-01", allow_synthetic=False)
    assert len(stmts_no_syn) == 0

    # With allow_synthetic=True, synthetic flag and data_origin must be explicit
    stmts_syn = get_point_in_time_statements("UNKNOWN_TICKER", "2026-11-01", allow_synthetic=True)
    assert len(stmts_syn) > 0
    assert stmts_syn[0]["is_synthetic"] is True
    assert stmts_syn[0]["data_origin"] == "synthetic_fallback"

    # Authentic benchmark scrip (OGDC)
    stmts_ogdc = get_point_in_time_statements("OGDC", "2026-11-01")
    assert len(stmts_ogdc) > 0
    assert stmts_ogdc[0]["is_synthetic"] is False
    assert stmts_ogdc[0]["data_origin"] in ["postgres", "local_parquet", "benchmark_curated"]


def test_negative_equity_insolvency():
    """Verify balance sheet insolvency (equity <= 0) gives 0 solvency and 0 P/B points."""
    mock_insolvent = [{
        "period_end": "2024-03-31",
        "published_at": "2024-04-20 10:00:00+05:00",
        "revenue": 1000.0,
        "net_income": -100.0,
        "operating_cash_flow": -50.0,
        "total_assets": 1000.0,
        "total_liabilities": 3000.0,  # Negative equity = -2000
        "shares_outstanding": 100.0,
        "eps": -1.0,
        "is_synthetic": False,
        "data_origin": "mock"
    }]

    with patch("backend.fundamental_engine.get_point_in_time_statements", return_value=mock_insolvent):
        r = calculate_fundamental_ratios("BUST", "2024-05-01", current_price=10.0)
        assert r["is_equity_negative"] is True
        assert r["ratios"]["bvps"] == 0.0
        assert r["ratios"]["pb_ratio"] is None

        score_res = compute_fundamental_score("BUST", "2024-05-01", current_price=10.0)
        assert score_res["subscores"]["solvency"] == 0.0
        assert score_res["subscores"]["valuation"] == 0.0
        assert any("insolvency" in s.lower() for s in score_res["signals"])


def test_stale_filings_penalty():
    """Verify that reports older than 365 days incur a 10-point staleness penalty."""
    mock_stale = [{
        "period_end": "2023-03-31",
        "published_at": "2023-04-20 10:00:00+05:00",
        "revenue": 10000.0,
        "net_income": 2000.0,
        "operating_cash_flow": 2500.0,
        "total_assets": 50000.0,
        "total_liabilities": 10000.0,
        "shares_outstanding": 100.0,
        "eps": 20.0,
        "is_synthetic": False,
        "data_origin": "mock"
    }]

    with patch("backend.fundamental_engine.get_point_in_time_statements", return_value=mock_stale):
        r = calculate_fundamental_ratios("STALE", "2026-11-01", current_price=100.0)
        assert r["is_stale"] is True
        assert r["days_since_filing"] > 365

        score_res = compute_fundamental_score("STALE", "2026-11-01", current_price=100.0)
        assert any("PENALTY: Delinquent financial filings" in s for s in score_res["signals"])


def test_unrated_missing_financial_data():
    """Verify that symbols without financial data return Unrated and total_score None."""
    with patch("backend.fundamental_engine.get_point_in_time_statements", return_value=[]):
        res = compute_fundamental_score("EMPTY", "2026-11-01", current_price=50.0)
        assert res["total_score"] is None
        assert "Unrated" in res["rating"]
        assert res["data_origin"] == "missing"


def test_canonical_model_feature_mapping():
    """Verify F4 serving-to-training schema alignment produces all 17 canonical fundamental features."""
    from backend.fundamental_engine import (
        CANONICAL_FUNDAMENTAL_MODEL_FEATURES,
        build_fundamental_model_features,
    )

    df_feat = build_fundamental_model_features("OGDC", "2026-10-01", current_price=190.0)
    assert list(df_feat.columns) == CANONICAL_FUNDAMENTAL_MODEL_FEATURES
    assert len(df_feat) == 1
    assert df_feat["fund_pe_ratio"].iloc[0] > 0
    assert df_feat["is_financial_sector"].iloc[0] == 0.0
    assert -1.0 <= df_feat["fund_equity_ratio_v2"].iloc[0] <= 1.0
