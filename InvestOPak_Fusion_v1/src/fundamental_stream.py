"""Component 4: Point-in-Time Fundamental Analysis Stream.

Consumes verified financial statement filings gated by strict publication timestamps:
- Valuation ratios: P/E, P/B, ROE, ROA, Net Margin, Debt-to-Equity.
- Growth factors: YoY Revenue Growth, YoY Earnings Growth.
- Filing recency: Statement age in days, staleness penalties.
- Explicit indicator flags: has_verified_pit_fundamental, is_loss_making.
"""
from __future__ import annotations

import logging
from pathlib import Path
import numpy as np
import pandas as pd

logger = logging.getLogger("fusion.fundamental")


def load_point_in_time_fundamentals(parquet_path: Path) -> pd.DataFrame:
    """Load and format point-in-time fundamental features from Track B panel."""
    if not parquet_path.exists():
        raise FileNotFoundError(f"Track B fundamental panel missing at {parquet_path}")

    cols_to_load = [
        "effective_ticker",
        "trading_date",
        "fund_pe_ratio",
        "fund_roa_v2",
        "fund_roe_v2",
        "fund_net_profit_margin_v2",
        "fund_debt_to_equity_v2",
        "fund_equity_ratio_v2",
        "fund_revenue_growth_yoy",
        "fund_earnings_growth_yoy",
        "fund_statement_age_days",
        "has_verified_pit_fundamental",
        "fund_is_loss_making",
    ]

    df = pd.read_parquet(parquet_path, columns=cols_to_load)

    # Standardize types and clean extreme valuation outliers
    df["fund_pe_ratio"] = pd.to_numeric(df["fund_pe_ratio"], errors="coerce").clip(-100.0, 200.0)
    df["fund_roa_v2"] = pd.to_numeric(df["fund_roa_v2"], errors="coerce").clip(-50.0, 50.0)
    df["fund_roe_v2"] = pd.to_numeric(df["fund_roe_v2"], errors="coerce").clip(-100.0, 100.0)
    df["fund_net_profit_margin_v2"] = pd.to_numeric(df["fund_net_profit_margin_v2"], errors="coerce").clip(-100.0, 100.0)
    df["fund_debt_to_equity_v2"] = pd.to_numeric(df["fund_debt_to_equity_v2"], errors="coerce").clip(-10.0, 50.0)
    df["fund_equity_ratio_v2"] = pd.to_numeric(df["fund_equity_ratio_v2"], errors="coerce").clip(-100.0, 100.0)
    df["fund_revenue_growth_yoy"] = pd.to_numeric(df["fund_revenue_growth_yoy"], errors="coerce").clip(-100.0, 300.0)
    df["fund_earnings_growth_yoy"] = pd.to_numeric(df["fund_earnings_growth_yoy"], errors="coerce").clip(-200.0, 300.0)
    df["fund_statement_age_days"] = pd.to_numeric(df["fund_statement_age_days"], errors="coerce").fillna(365.0)

    # Binary flags
    df["has_verified_pit_fundamental"] = pd.to_numeric(df["has_verified_pit_fundamental"], errors="coerce").fillna(0).astype(int)
    df["fund_is_loss_making"] = pd.to_numeric(df["fund_is_loss_making"], errors="coerce").fillna(0).astype(int)

    logger.info("Loaded %d point-in-time fundamental records.", len(df))
    return df
