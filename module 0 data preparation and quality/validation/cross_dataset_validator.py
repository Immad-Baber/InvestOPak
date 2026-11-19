"""Cross-Dataset Referential Integrity & Category F Derived-Dataset Lineage Audit."""

from __future__ import annotations

from typing import Any, Dict, Optional

import pandas as pd

from alignment.ticker_registry import PSXTickerRegistry
from config.settings import Module0Settings, get_settings


def validate_cross_dataset_integrity(
    registry: PSXTickerRegistry,
    cleaned_market: pd.DataFrame,
    cleaned_fundamentals: pd.DataFrame,
    cleaned_news: pd.DataFrame,
    aligned_features: pd.DataFrame,
    settings: Optional[Module0Settings] = None,
) -> Dict[str, Any]:
    """Check referential ticker consistency across categories and audit Category F derived datasets."""
    settings = settings or get_settings()
    known_tickers = set(registry.companies.keys())

    mkt_tickers = set(cleaned_market["effective_ticker"].dropna().unique()) if not cleaned_market.empty else set()
    fund_tickers = set(cleaned_fundamentals["canonical_ticker"].dropna().unique()) if not cleaned_fundamentals.empty else set()
    pit_fund_tickers = set(
        cleaned_fundamentals.loc[cleaned_fundamentals["is_pit_eligible"] == True, "canonical_ticker"].dropna().unique()
    ) if not cleaned_fundamentals.empty else set()

    unmapped_mkt = sorted(mkt_tickers - known_tickers)
    unmapped_fund = sorted(fund_tickers - known_tickers)

    # Audit existing Category F derived datasets (read-only lineage & leakage check)
    derived_audits: Dict[str, Any] = {}
    paths = settings.key_source_paths()
    for key in ("v3_verified_universe", "combined_universe"):
        p = paths.get(key)
        if p and p.exists():
            df = pd.read_parquet(p)
            cols_low = {c.lower(): c for c in df.columns}
            has_future_target = [c for c in df.columns if any(k in c.lower() for k in ("fwd_", "future", "target", "label"))]
            has_adj = "adj_factor" in cols_low
            corrupt_adj = 0
            if has_adj:
                af = pd.to_numeric(df[cols_low["adj_factor"]], errors="coerce")
                corrupt_adj = int(((af <= 0) | (af > 100)).fillna(False).sum())
            derived_audits[key] = {
                "path": str(p),
                "rows": int(len(df)),
                "columns": int(len(df.columns)),
                "target_or_forward_columns_present": has_future_target,
                "corrupt_adj_factor_rows": corrupt_adj,
                "lineage_risk_note": (
                    "Derived training dataset containing forward-return target columns; keep strictly separated from live inference inputs "
                    "and inspect corrupt adj_factor rows before retraining."
                    if (has_future_target or corrupt_adj > 0)
                    else "Derived dataset inspected; no obvious forward target columns detected."
                ),
            }

    return {
        "referential_integrity": {
            "registry_total_tickers": len(known_tickers),
            "market_tickers_covered": len(mkt_tickers),
            "market_unmapped_tickers": unmapped_mkt,
            "fundamentals_tickers_covered": len(fund_tickers),
            "fundamentals_pit_verified_tickers": len(pit_fund_tickers),
            "fundamentals_unmapped_tickers": unmapped_fund,
            "market_and_fundamentals_overlap": len(mkt_tickers & fund_tickers),
            "market_and_pit_fundamentals_overlap": len(mkt_tickers & pit_fund_tickers),
            "referential_integrity_passed": len(unmapped_mkt) == 0 and len(unmapped_fund) == 0,
        },
        "aligned_feature_view_summary": {
            "total_rows": int(len(aligned_features)),
            "unique_tickers": int(aligned_features["canonical_ticker"].nunique()) if not aligned_features.empty else 0,
        },
        "category_f_derived_dataset_audits": derived_audits,
    }
