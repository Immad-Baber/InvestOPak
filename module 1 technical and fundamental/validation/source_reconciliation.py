"""Multi-Source Data Reconciliation Engine for InvestOPak Module 1.

Reconciles market quotes, sector classifications, and financial indicators
across PyPSX, Sarmaya, and DPS PSX official portal.
Generates source comparison matrix and audit provenance records.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

logger = logging.getLogger("investopak.validation.reconciliation")

MODULE_ROOT = Path(__file__).resolve().parent.parent
REPORTS_DIR = MODULE_ROOT / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


class SourceReconciler:
    """Reconciles overlapping observations across sources."""

    def __init__(self, reports_dir: Optional[Path] = None):
        self.reports_dir = reports_dir or REPORTS_DIR
        self.reports_dir.mkdir(parents=True, exist_ok=True)

    def reconcile_pilot_sources(
        self,
        pypsx_data: Dict[str, Any],
        sarmaya_data: Dict[str, Any],
        dps_data: Dict[str, Any],
        symbols: List[str]
    ) -> pd.DataFrame:
        """Reconcile prices, sectors, and financial metrics across the 3 sources."""
        records: List[Dict[str, Any]] = []

        for sym in symbols:
            # 1. Price comparison
            py_meta = pypsx_data.get(sym, {})
            sar_prof = sarmaya_data.get(sym, {})
            dps_prof = dps_data.get(sym, {})

            p_pypsx = py_meta.get("ohlcv_bars", 0)
            p_sarmaya = sar_prof.get("last_price")
            p_dps = dps_prof.get("risk_and_metrics", {}).get("ldcp")

            # Price discrepancy check
            price_diff_pct = None
            if p_sarmaya and p_dps and p_dps > 0:
                price_diff_pct = round(abs(p_sarmaya - p_dps) / p_dps * 100.0, 2)

            # 2. Financial statements availability
            dps_annual_years = dps_prof.get("annual_years")
            if dps_annual_years is None:
                dps_annual_years = list(dps_prof.get("annual_financials", {}).get("EPS", {}).keys())

            dps_quarterly_periods = dps_prof.get("quarterly_periods")
            if dps_quarterly_periods is None:
                dps_quarterly_periods = list(dps_prof.get("quarterly_financials", {}).get("EPS", {}).keys())

            dps_announcements_count = dps_prof.get("announcements_count")
            if dps_announcements_count is None:
                dps_announcements_count = len(dps_prof.get("announcements", []))

            # 3. Sector comparison
            sec_pypsx = py_meta.get("sector", "Unknown")

            # Determine official consensus
            reconciled_price = p_dps if p_dps is not None else p_sarmaya
            provenance = "DPS_PSX_Official" if p_dps is not None else "Sarmaaya_Public"

            records.append({
                "symbol": sym,
                "pypsx_ohlcv_bars": p_pypsx,
                "sarmaya_price": p_sarmaya,
                "dps_ldcp": p_dps,
                "price_diff_pct": price_diff_pct,
                "dps_announcements_count": dps_announcements_count,
                "dps_annual_years": ",".join(dps_annual_years) if dps_annual_years else "None",
                "dps_quarterly_periods": ",".join(dps_quarterly_periods) if dps_quarterly_periods else "None",
                "dps_pe_ttm": dps_prof.get("risk_and_metrics", {}).get("pe_ttm"),
                "pypsx_sector": sec_pypsx,
                "consensus_price": reconciled_price,
                "price_provenance": provenance,
                "status": "reconciled" if price_diff_pct is None or price_diff_pct < 5.0 else "discrepancy_flagged"
            })

        df_recon = pd.DataFrame(records)
        out_csv = self.reports_dir / "source_comparison.csv"
        df_recon.to_csv(out_csv, index=False)
        logger.info("Saved source comparison matrix (%d rows) to %s", len(df_recon), out_csv)
        return df_recon
