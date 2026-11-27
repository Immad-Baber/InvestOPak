"""Category C — Point-in-Time Safe Fundamental Feature Preparation (Section 11).

CRITICAL LEAKAGE RULE:
- Strictly filters to `is_pit_eligible == True` (reports with verified publication timestamps).
- Reports whose publication timing is UNKNOWN or unverified statutory estimates are EXCLUDED
  from strict PIT historical features (while preserved in the cleaned archive).
- Never replaces missing revenue, cash flow, or ratios with zero; adds explicit missingness flags.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

FUNDAMENTAL_FEATURE_COLUMNS: List[str] = [
    "eps",
    "revenue_pkr_millions",
    "net_income_pkr_millions",
    "total_assets_pkr_millions",
    "total_liabilities_pkr_millions",
    "shareholders_equity_pkr_millions",
    "operating_cash_flow_pkr_millions",
    "net_profit_margin_calc",
    "roa_calc",
    "roe_calc",
    "debt_to_assets_calc",
    "ocf_to_net_income_calc",
    "revenue_growth_yoy",
    "earnings_growth_yoy",
]


def extract_pit_fundamental_features(cleaned_statements: pd.DataFrame) -> pd.DataFrame:
    """Build strictly point-in-time-eligible fundamental features with explicit missingness flags."""
    if cleaned_statements.empty:
        return pd.DataFrame()

    pit = cleaned_statements[cleaned_statements["is_pit_eligible"] == True].copy()
    if pit.empty:
        return pd.DataFrame()

    pit = pit.sort_values(["original_ticker", "available_from_timestamp", "period_end_date"]).reset_index(drop=True)

    rev = pit["revenue_pkr_millions"]
    ni = pit["net_income_pkr_millions"]
    ta = pit["total_assets_pkr_millions"]
    tl = pit["total_liabilities_pkr_millions"]
    eq = pit["shareholders_equity_pkr_millions"]
    # Derive implied equity = assets - liabilities ONLY when equity missing and both assets & liabilities exist
    eq_eff = eq.where(eq.notna(), (ta - tl).where(ta.notna() & tl.notna(), np.nan))
    ocf = pit["operating_cash_flow_pkr_millions"]

    # Guard against zero denominators and negative equity distortion on ROE
    pit["net_profit_margin_calc"] = (ni / rev.where(rev > 0, np.nan)).replace([np.inf, -np.inf], np.nan)
    pit["roa_calc"] = (ni / ta.where(ta > 0, np.nan)).replace([np.inf, -np.inf], np.nan)
    pit["roe_calc"] = (ni / eq_eff.where(eq_eff > 0, np.nan)).replace([np.inf, -np.inf], np.nan)
    pit["debt_to_assets_calc"] = (tl / ta.where(ta > 0, np.nan)).replace([np.inf, -np.inf], np.nan)
    pit["ocf_to_net_income_calc"] = (ocf / ni.where(ni.abs() > 1e-6, np.nan)).replace([np.inf, -np.inf], np.nan)

    # Causal sequential growth per ticker (ordered strictly by available_from_timestamp)
    grp = pit.groupby("original_ticker", sort=False)
    prev_rev = grp["revenue_pkr_millions"].shift(1)
    prev_ni = grp["net_income_pkr_millions"].shift(1)
    pit["revenue_growth_yoy"] = ((rev - prev_rev) / prev_rev.where(prev_rev > 0, np.nan)).replace([np.inf, -np.inf], np.nan)
    pit["earnings_growth_yoy"] = ((ni - prev_ni) / prev_ni.abs().where(prev_ni.abs() > 1e-6, np.nan)).replace([np.inf, -np.inf], np.nan)

    # Explicit missingness indicators (never silently zero-filled!)
    pit["is_negative_equity"] = eq_eff < 0
    for col in ("revenue_pkr_millions", "net_income_pkr_millions", "eps", "total_assets_pkr_millions", "operating_cash_flow_pkr_millions"):
        pit[f"missing_{col}"] = pit[col].isna()

    keep_cols = [
        "canonical_company_id",
        "original_ticker",
        "canonical_ticker",
        "sector_canonical",
        "is_financial_sector",
        "periodicity",
        "fiscal_year",
        "fiscal_period",
        "period_end_date",
        "publication_date",
        "available_from_timestamp",
        "publication_availability_status",
        "source_dataset",
        "is_negative_equity",
        *FUNDAMENTAL_FEATURE_COLUMNS,
        "missing_revenue_pkr_millions",
        "missing_net_income_pkr_millions",
        "missing_eps",
        "missing_total_assets_pkr_millions",
        "missing_operating_cash_flow_pkr_millions",
    ]
    return pit[[c for c in keep_cols if c in pit.columns]].copy()
