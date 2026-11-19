"""PyPSX Data Collector for InvestOPak Module 1.

Inspects, queries, and extracts PSX market structure, sector classifications,
index constituents, and historical price bars from PyPSX reference data,
psxdata, and psx packages.

Adheres strictly to project safety rules:
- Read-only operations.
- Full provenance tracking.
- Structured fallback handling for environment boundaries.
"""
from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

logger = logging.getLogger("investopak.collectors.pypsx")

MODULE_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = MODULE_ROOT / "data" / "raw" / "pypsx"
RAW_DIR.mkdir(parents=True, exist_ok=True)


class PyPSXCollector:
    """Collector for PyPSX, psxdata, and PSX reference libraries."""

    def __init__(self, raw_dir: Optional[Path] = None):
        self.raw_dir = raw_dir or RAW_DIR
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.capabilities: Dict[str, Any] = {}
        self.reference_data: Dict[str, Any] = {}
        self._inspect_environment()

    def _inspect_environment(self) -> None:
        """Inspect installed pypsx, psxdata, and psx capabilities."""
        # 1. Check pypsx package reference assets
        pypsx_ref_path = None
        for p in sys.path:
            candidate = Path(p) / "pypsx" / "reference" / "indices_sectors_constituents.json"
            if candidate.exists():
                pypsx_ref_path = candidate
                break

        if pypsx_ref_path and pypsx_ref_path.exists():
            try:
                with open(pypsx_ref_path, "r", encoding="utf-8") as f:
                    self.reference_data = json.load(f)
                self.capabilities["pypsx_reference_json"] = {
                    "available": True,
                    "path": str(pypsx_ref_path),
                    "symbols_count": len(self.reference_data.get("symbols", {})),
                    "indices_count": len(self.reference_data.get("indices", {})),
                    "sectors_count": len(self.reference_data.get("sectors", {}))
                }
            except Exception as e:
                self.capabilities["pypsx_reference_json"] = {"available": False, "error": str(e)}
        else:
            self.capabilities["pypsx_reference_json"] = {"available": False, "reason": "File not found"}

        # 2. Check pypsx binary library / SDK
        try:
            import pypsx
            self.capabilities["pypsx_sdk"] = {
                "available": True,
                "version": getattr(pypsx, "__version__", "unknown")
            }
        except Exception as e:
            self.capabilities["pypsx_sdk"] = {
                "available": False,
                "error": type(e).__name__,
                "detail": str(e)
            }

        # 3. Check psxdata library
        try:
            import psxdata
            self.capabilities["psxdata"] = {
                "available": True,
                "version": getattr(psxdata, "__version__", "unknown")
            }
        except Exception as e:
            self.capabilities["psxdata"] = {"available": False, "error": str(e)}

        # 4. Check psx-data-reader library
        try:
            import psx
            self.capabilities["psx_data_reader"] = {
                "available": True,
                "version": getattr(psx, "__version__", "unknown")
            }
        except Exception as e:
            self.capabilities["psx_data_reader"] = {"available": False, "error": str(e)}

    def collect_reference_universe(self) -> Dict[str, Any]:
        """Extract universe symbols, sectors, and index constituents from reference data."""
        symbols = self.reference_data.get("symbols", {})
        sectors = self.reference_data.get("sectors", {})
        indices = self.reference_data.get("indices", {})

        payload = {
            "source": "pypsx_reference",
            "collected_at": datetime.now().isoformat(),
            "symbols_count": len(symbols),
            "sectors_count": len(sectors),
            "indices_count": len(indices),
            "symbols": symbols,
            "sectors": sectors,
            "indices": indices
        }

        out_path = self.raw_dir / "pypsx_universe_reference.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        logger.info("Saved PyPSX universe reference (%d symbols) to %s", len(symbols), out_path)
        return payload

    def collect_symbol_metadata(self, symbol: str) -> Dict[str, Any]:
        """Get sector and shariah metadata for a symbol."""
        sym = symbol.strip().upper()
        sym_dict = self.reference_data.get("symbols", {}).get(sym, {})
        return {
            "symbol": sym,
            "source": "pypsx",
            "sector": sym_dict.get("sector", "Unknown"),
            "shariah": sym_dict.get("shariah", False),
            "collected_at": datetime.now().isoformat()
        }

    def collect_historical_ohlcv(self, symbol: str, start: Optional[str] = None, end: Optional[str] = None) -> Optional[pd.DataFrame]:
        """Collect historical OHLCV data using available Python PSX backends or local CSV cache."""
        sym = symbol.strip().upper()
        # 1. Try local verified stock repository CSV first
        local_csv = MODULE_ROOT.parent / "backend" / "data" / "stocks" / f"{sym}.csv"
        if local_csv.exists():
            try:
                df = pd.read_csv(local_csv)
                date_col = next((c for c in df.columns if c.lower() in ("date", "time", "timestamp")), None)
                if date_col:
                    df[date_col] = pd.to_datetime(df[date_col])
                    df.set_index(date_col, inplace=True)
                    df.sort_index(inplace=True)
                    if start:
                        df = df[df.index >= pd.to_datetime(start)]
                    if end:
                        df = df[df.index <= pd.to_datetime(end)]
                    out_file = self.raw_dir / f"{sym}_ohlcv_pypsx.parquet"
                    df.to_parquet(out_file)
                    return df
            except Exception as e:
                logger.warning("Failed to load local CSV for %s: %s", sym, e)

        # 2. Try psx package
        if self.capabilities.get("psx_data_reader", {}).get("available"):
            try:
                import psx
                s_date = datetime.strptime(start, "%Y-%m-%d").date() if start else datetime(2018, 1, 1).date()
                e_date = datetime.strptime(end, "%Y-%m-%d").date() if end else datetime.now().date()
                df = psx.stocks([sym], start=s_date, end=e_date)
                if isinstance(df, pd.DataFrame) and not df.empty:
                    out_file = self.raw_dir / f"{sym}_ohlcv_pypsx.parquet"
                    df.to_parquet(out_file)
                    return df
            except Exception as e:
                logger.debug("psx.stocks failed for %s: %s", sym, e)

        return None

    def get_status_report(self) -> Dict[str, Any]:
        """Return operational status and capabilities of PyPSX collector."""
        return {
            "collector": "PyPSXCollector",
            "timestamp": datetime.now().isoformat(),
            "capabilities": self.capabilities,
            "raw_dir": str(self.raw_dir),
            "cached_files": [f.name for f in self.raw_dir.glob("*")]
        }
