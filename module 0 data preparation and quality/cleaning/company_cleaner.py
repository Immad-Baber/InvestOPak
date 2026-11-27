"""Category E — Company Reference & Ticker Mapping Cleaner."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import pandas as pd

from alignment.ticker_registry import PSXTickerRegistry
from config.settings import Module0Settings, get_settings


def clean_company_reference(
    settings: Optional[Module0Settings] = None,
    registry: Optional[PSXTickerRegistry] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Build canonical company reference table + ticker mapping table and report stats."""
    settings = settings or get_settings()
    reg = registry or PSXTickerRegistry(settings)

    companies_df = reg.to_companies_dataframe()
    mapping_df = reg.to_mapping_dataframe()

    missing_name_cnt = int((companies_df["company_name"].fillna("").str.strip() == "").sum())
    missing_sector_cnt = int((companies_df["sector_canonical"] == "UNKNOWN").sum())
    financial_cnt = int(companies_df["is_financial_sector"].sum())
    kse100_cnt = int(companies_df["is_kse100"].sum())
    hist_mappings_cnt = int((mapping_df["change_type"] != "ACTIVE_IDENTITY").sum())

    stats: Dict[str, Any] = {
        "total_canonical_companies": int(len(companies_df)),
        "kse100_constituents": kse100_cnt,
        "financial_sector_companies": financial_cnt,
        "non_financial_sector_companies": int(len(companies_df) - financial_cnt),
        "companies_missing_full_name": missing_name_cnt,
        "companies_missing_sector": missing_sector_cnt,
        "historical_ticker_mappings": hist_mappings_cnt,
        "total_mapping_rows": int(len(mapping_df)),
        "duplicate_canonical_tickers": int(companies_df["canonical_ticker"].duplicated().sum()),
    }
    return companies_df, mapping_df, stats
