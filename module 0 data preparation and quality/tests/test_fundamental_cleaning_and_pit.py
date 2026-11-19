"""Tests for fundamental cleaning, SBP misattribution guard, units, accounting identity & PIT gating."""

from __future__ import annotations

import pandas as pd

from alignment.ticker_registry import PSXTickerRegistry
from cleaning.fundamental_cleaner import _normalize_single_fundamental_source
from config.settings import get_settings
from features.fundamental_features import extract_pit_fundamental_features
from validation.fundamental_validator import validate_fundamentals


def test_fundamental_sbp_mismatch_unit_standardization_and_pit_gating():
    settings = get_settings()
    reg = PSXTickerRegistry(settings)

    raw = pd.DataFrame([
        # Real-world defect: Commercial Bank ABL mis-mapped to non-financial S.G. Allied Businesses
        {
            "symbol": "ABL", "sbp_organization": "340208 - S.G. Allied Businesses Ltd. (Formerly: S.G. Fibers Ltd.)",
            "periodicity": "ANN", "fiscal_year": 2010, "period_end_date": "2010-06-30",
            "revenue_sales": 1000000.0, "total_assets": 1500000.0, "total_liabilities": 1000000.0, "shareholders_equity": 500000.0,
        },
        # Empty shell row -> quarantine
        {
            "symbol": "YOUW", "sbp_organization": "PSX-YOUW",
            "periodicity": "ANN", "fiscal_year": 2026, "period_end_date": "2026-06-30",
        },
        # Verified publication timestamp -> PIT eligible! (PKR Thousands -> converted to PKR Millions)
        {
            "symbol": "OGDC", "sbp_organization": "Oil & Gas Development Company Limited",
            "periodicity": "ANN", "fiscal_year": 2025, "period_end_date": "2025-06-30",
            "publication_date": "2025-09-25", "is_verified": True, "timestamp_certainty": "verified_database_timestamp",
            "revenue_sales": 450000000.0, "net_profit_after_tax": 200000000.0, "eps": 46.5,
            "total_assets": 1200000000.0, "total_liabilities": 300000000.0, "shareholders_equity": 900000000.0,
            "operating_cash_flow": 180000000.0,
        },
        # Unverified statutory estimate -> preserved in cleaned, EXCLUDED from strict PIT features!
        {
            "symbol": "OGDC", "sbp_organization": "Oil & Gas Development Company Limited",
            "periodicity": "ANN", "fiscal_year": 2024, "period_end_date": "2024-06-30",
            "publication_date": "2024-10-31", "is_verified": False, "timestamp_certainty": "unverified_statutory_estimate",
            "revenue_sales": 400000000.0, "net_profit_after_tax": 170000000.0, "eps": 39.5,
            "total_assets": 1100000000.0, "total_liabilities": 280000000.0, "shareholders_equity": 820000000.0,
        },
        # Negative equity distressed firm (legitimate, NOT quarantined)
        {
            "symbol": "PIAA", "sbp_organization": "Pakistan International Airlines Corporation",
            "periodicity": "ANN", "fiscal_year": 2024, "period_end_date": "2024-12-31",
            "revenue_sales": 200000000.0, "net_profit_after_tax": -50000000.0,
            "total_assets": 150000000.0, "total_liabilities": 700000000.0, "shareholders_equity": -550000000.0,
        },
    ])

    valid, quar = _normalize_single_fundamental_source(raw, "syn_fund", "PKR_THOUSANDS", reg, settings)
    assert len(quar) == 2  # ABL SBP mismatch + YOUW empty shell
    assert len(valid) == 3

    # Unit standardization: 450,000,000 PKR_THOUSANDS == 450,000.0 PKR_MILLIONS
    ogdc_25 = valid[(valid["original_ticker"] == "OGDC") & (valid["fiscal_year"] == 2025)].iloc[0]
    assert ogdc_25["revenue_pkr_millions"] == 450000.0
    assert bool(ogdc_25["is_pit_eligible"]) is True

    # Unverified 2024 estimate is NOT PIT eligible
    ogdc_24 = valid[(valid["original_ticker"] == "OGDC") & (valid["fiscal_year"] == 2024)].iloc[0]
    assert bool(ogdc_24["is_pit_eligible"]) is False

    # Validator confirms accounting identity holds & flags legitimate negative equity
    val = validate_fundamentals(valid)
    assert val["passed"] is True
    assert val["balance_sheet_identity_mismatches_gt_2pct"] == 0
    assert val["negative_equity_rows_legitimate_distress"] == 1

    # PIT feature extraction MUST include ONLY the 1 verified row!
    pit_feats = extract_pit_fundamental_features(valid)
    assert len(pit_feats) == 1
    assert pit_feats.iloc[0]["fiscal_year"] == 2025
