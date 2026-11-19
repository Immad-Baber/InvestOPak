"""Category C — Fundamental Financial Statement & Sector-Aware Validator (Section 6)."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd


def validate_fundamentals(
    cleaned_df: pd.DataFrame,
    balance_sheet_tol: float = 0.02,
) -> Dict[str, Any]:
    """Validate accounting identities, sector-aware rules, negative equity, and PIT readiness."""
    if cleaned_df.empty:
        return {"passed": False, "row_count": 0, "critical_failures": ["Empty fundamentals dataset"]}

    a = cleaned_df["total_assets_pkr_millions"]
    l = cleaned_df["total_liabilities_pkr_millions"]
    e = cleaned_df["shareholders_equity_pkr_millions"]

    # 1. Accounting identity check: Assets ≈ Liabilities + Equity (where all 3 reported)
    bs_complete = a.notna() & l.notna() & e.notna() & (a.abs() > 1e-6)
    bs_rel_err = ((a - (l + e)).abs() / a.abs()).where(bs_complete)
    bs_mismatch_cnt = int((bs_rel_err > balance_sheet_tol).fillna(False).sum())

    # 2. Negative equity (valid distress signal, NOT automatic error -> tracked transparently)
    neg_equity_cnt = int((e < 0).fillna(False).sum())

    # 3. Revenue vs Net Income sanity (flag net_income > revenue for non-financial firms; banks/holding cos can have other income)
    rev = cleaned_df["revenue_pkr_millions"]
    ni = cleaned_df["net_income_pkr_millions"]
    is_fin = cleaned_df["is_financial_sector"].fillna(False)
    ni_gt_rev_nonfin = int(((~is_fin) & rev.notna() & ni.notna() & (rev > 0) & (ni > rev * 1.05)).sum())

    # 4. PIT publication chronology check
    pit_rows = cleaned_df[cleaned_df["is_pit_eligible"] == True]
    pit_chronology_violations = 0
    if not pit_rows.empty:
        pe = pd.to_datetime(pit_rows["period_end_date"], errors="coerce")
        pub = pd.to_datetime(pit_rows["publication_date"], errors="coerce")
        pit_chronology_violations = int((pub < pe).fillna(True).sum())

    # 5. Negative assets remaining (must be 0 after quarantine)
    neg_assets = int((a < 0).fillna(False).sum())

    critical = []
    if neg_assets > 0:
        critical.append(f"{neg_assets} rows with negative total_assets")
    if pit_chronology_violations > 0:
        critical.append(f"{pit_chronology_violations} PIT-eligible rows with publication_date < period_end_date")

    return {
        "passed": len(critical) == 0,
        "row_count": int(len(cleaned_df)),
        "unique_tickers": int(cleaned_df["original_ticker"].nunique()),
        "balance_sheet_complete_rows": int(bs_complete.sum()),
        "balance_sheet_identity_mismatches_gt_2pct": bs_mismatch_cnt,
        "negative_equity_rows_legitimate_distress": neg_equity_cnt,
        "non_financial_net_income_gt_revenue_rows": ni_gt_rev_nonfin,
        "pit_eligible_rows": int(len(pit_rows)),
        "pit_chronology_violations": pit_chronology_violations,
        "negative_assets_remaining": neg_assets,
        "critical_failures": critical,
    }
