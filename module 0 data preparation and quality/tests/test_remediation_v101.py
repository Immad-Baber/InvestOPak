"""Automated tests for v1.0.1 data quality remediation modules (synthetic fixtures only)."""

from __future__ import annotations

import pandas as pd

from remediation.fundamental_integrity_fixer import _infer_true_quarter_end
from remediation.publication_date_recovery import (
    EXCLUDE_NON_RELEASE_RE,
    FINANCIAL_RESULT_RE,
    parse_period_end_from_title,
)
from remediation.sbp_bank_reconstructor import extract_sbp_financial_sector_banks


def test_announcement_title_period_end_parsing_and_board_notice_exclusion():
    pe1, per1 = parse_period_end_from_title("Financial Results for the Year Ended June 30, 2026")
    assert pe1 == "2026-06-30" and per1 == "ANN"

    pe2, per2 = parse_period_end_from_title("Transmission of Quarterly Report for the Period Ended September 30, 2025")
    assert pe2 == "2025-09-30" and per2 == "QTR"

    pe3, per3 = parse_period_end_from_title("Financial Results for the Year Ended 31st December, 2024")
    assert pe3 == "2024-12-31" and per3 == "ANN"

    pe4, per4 = parse_period_end_from_title("Financial Results for the Year Ended 2026-06-30")
    assert pe4 == "2026-06-30" and per4 == "ANN"

    # Pre-release Board Meeting scheduling notice MUST be excluded (not actual results release!)
    pre_notice = "Board Meeting to consider Financial Results for the Year Ended June 30, 2026"
    assert bool(EXCLUDE_NON_RELEASE_RE.search(pre_notice)) is True

    # Genuine results release matches
    real_release = "Financial Results for the Quarter Ended March 31, 2026"
    assert bool(FINANCIAL_RESULT_RE.search(real_release)) is True
    assert bool(EXCLUDE_NON_RELEASE_RE.search(real_release)) is False


def test_comparative_quarter_end_inference_only_on_observed_q3_pattern():
    assert _infer_true_quarter_end("Q1 2026", "2026-09-30") == "2026-03-31"
    assert _infer_true_quarter_end("Q2 2026", "2026-09-30") == "2026-06-30"
    assert _infer_true_quarter_end("Q3 2026", "2026-09-30") == "2026-09-30"
    # Never guesses on non-matching period_end
    assert _infer_true_quarter_end("Q1 2026", "2026-06-30") is None


def test_sbp_financial_sector_extractor_recovers_abl_bop_ubl_with_valid_accounting_identity():
    df, stats = extract_sbp_financial_sector_banks()
    assert not df.empty
    for sym in ("ABL", "BOP", "UBL"):
        sub = df[df["original_ticker"] == sym]
        assert len(sub) >= 4, f"Expected >= 4 official SBP years for {sym}"
        # Verify accounting identity A == L + E within 2%
        a = sub["total_assets_pkr_millions"]
        l = sub["total_liabilities_pkr_millions"]
        e = sub["shareholders_equity_pkr_millions"]
        rel_err = (a - (l + e)).abs() / a.abs()
        assert (rel_err <= 0.02).all(), f"Accounting identity failed for {sym}"
        # Publication dates must start UNKNOWN (never fabricated inside extractor!)
        assert (sub["is_pit_eligible"] == False).all()
