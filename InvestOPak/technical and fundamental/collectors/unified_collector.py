"""Unified Multi-Source Data Collector for InvestOPak Module 1.

Orchestrates data collection across:
1. PyPSX Reference & Local Price Datasets
2. Sarmaaya Public Market & Company Datasets
3. Official PSX Data Portal (DPS) Statements & Announcements

Adheres to:
- Strict source provenance for every record.
- Zero future-data leakage (point-in-time timestamping).
- Fault-tolerant resuming, rate limiting, and progress tracking.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

from .pypsx_collector import PyPSXCollector
from .sarmaya_collector import SarmayaCollector
from .psx_portal_collector import PSXPortalCollector

logger = logging.getLogger("investopak.collectors.unified")

MODULE_ROOT = Path(__file__).resolve().parent.parent
PROCESSED_DIR = MODULE_ROOT / "data" / "processed"
VALIDATED_DIR = MODULE_ROOT / "data" / "validated"
REPORTS_DIR = MODULE_ROOT / "reports"

for d in [PROCESSED_DIR, VALIDATED_DIR, REPORTS_DIR]:
    d.mkdir(parents=True, exist_ok=True)


class UnifiedCollector:
    """Multi-source orchestrator combining PyPSX, Sarmaya, and DPS PSX."""

    def __init__(self):
        self.pypsx = PyPSXCollector()
        self.sarmaya = SarmayaCollector()
        self.dps = PSXPortalCollector()

    def run_pilot_collection(self, pilot_symbols: Optional[List[str]] = None) -> Dict[str, Any]:
        """Execute pilot collection across 20 representative PSX tickers."""
        if pilot_symbols is None:
            pilot_symbols = [
                "OGDC", "PPL", "POL", "ENGRO", "FFC", "HUBC", "LUCK", "DGKC",
                "MCB", "UBL", "HBL", "SYS", "TRG", "PSO", "ATRL", "SEARL",
                "AGP", "EFERT", "CHCC", "DOL"
            ]

        logger.info("Starting pilot collection across %d symbols...", len(pilot_symbols))
        report: Dict[str, Any] = {
            "started_at": datetime.now().isoformat(),
            "symbols": pilot_symbols,
            "pypsx": {},
            "sarmaya": {},
            "dps": {},
            "reconciliation": {}
        }

        # 1. PyPSX: collect universe reference and metadata
        logger.info("Executing Source 1 (PyPSX) reference collection...")
        pypsx_ref = self.pypsx.collect_reference_universe()
        report["pypsx"]["reference_universe_count"] = pypsx_ref.get("symbols_count", 0)
        report["pypsx"]["indices_count"] = pypsx_ref.get("indices_count", 0)

        for sym in pilot_symbols:
            meta = self.pypsx.collect_symbol_metadata(sym)
            df_ohlcv = self.pypsx.collect_historical_ohlcv(sym)
            report["pypsx"][sym] = {
                "sector": meta.get("sector"),
                "shariah": meta.get("shariah"),
                "ohlcv_bars": len(df_ohlcv) if df_ohlcv is not None else 0
            }

        # 2. Sarmaaya: collect daily market universe and pilot profiles
        logger.info("Executing Source 2 (Sarmaaya) market collection...")
        df_sarmaya = self.sarmaya.collect_market_snapshot()
        report["sarmaya"]["market_snapshot_rows"] = len(df_sarmaya) if df_sarmaya is not None else 0

        for sym in pilot_symbols:
            prof = self.sarmaya.collect_company_profile(sym)
            report["sarmaya"][sym] = {
                "status": prof.get("status"),
                "last_price": prof.get("last_price")
            }

        # 3. DPS PSX: collect official statements, announcements, and ratios
        logger.info("Executing Source 3 (DPS PSX) official statement collection...")
        dps_batch = self.dps.collect_symbols_batch(pilot_symbols)
        for sym, data in dps_batch.items():
            report["dps"][sym] = {
                "status": data.get("status"),
                "announcements_count": len(data.get("announcements", [])),
                "annual_years": list(data.get("annual_financials", {}).get("EPS", {}).keys()),
                "quarterly_periods": list(data.get("quarterly_financials", {}).get("EPS", {}).keys()),
                "pe_ttm": data.get("risk_and_metrics", {}).get("pe_ttm")
            }

        report["completed_at"] = datetime.now().isoformat()

        # Save pilot summary report
        out_report = REPORTS_DIR / "collection_coverage.json"
        with open(out_report, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)

        logger.info("Pilot collection completed. Coverage report saved to %s", out_report)
        return report
