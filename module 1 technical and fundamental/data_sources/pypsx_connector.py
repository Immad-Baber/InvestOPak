"""py-psx Python Library Adapter for InvestOPak Module 1.

Connects to available py-psx / psxdata packages in the environment to query
live quotes, recent candles, and gap check observations against the central database.
Adheres strictly to the documented capability boundaries:
- py-psx provides market price, volume, and quotes.
- It does NOT provide quarterly financial statements or publication timestamps.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
import pandas as pd

try:
    from ..config import settings
except (ImportError, ValueError):
    from config import settings

logger = logging.getLogger("investopak.module1.pypsx")


class PyPSXConnector:
    """Adapter for interacting with PSX libraries and API endpoints."""

    def __init__(self):
        self._provider_name = "unavailable"
        self._is_available = False
        self._client = None
        self._detect_provider()

    def _detect_provider(self) -> None:
        """Inspect installed packages and initialize the best available provider."""
        # 1. Try psxdata (pure Python, active and unblocked)
        try:
            import psxdata
            self._client = psxdata.PSXClient()
            self._provider_name = "psxdata"
            self._is_available = True
            logger.info("PyPSXConnector: initialized with 'psxdata' backend.")
            return
        except Exception as exc:
            logger.debug("psxdata not available: %s", exc)

        # 2. Try psx package (psx-data-reader)
        try:
            import psx
            self._provider_name = "psx-data-reader"
            self._is_available = True
            logger.info("PyPSXConnector: initialized with 'psx-data-reader' backend.")
            return
        except Exception as exc:
            logger.debug("psx-data-reader not available: %s", exc)

        # 3. Try commercial pypsx package if credentials exist
        try:
            import pypsx
            self._provider_name = "pypsx"
            self._is_available = True
            logger.info("PyPSXConnector: initialized with 'pypsx' official SDK.")
            return
        except Exception as exc:
            logger.debug("pypsx official SDK not available: %s", exc)

        self._provider_name = "none"
        self._is_available = False

    @property
    def is_available(self) -> bool:
        return self._is_available

    @property
    def provider_name(self) -> str:
        return self._provider_name

    def fetch_recent_quote(self, symbol: str) -> Dict[str, Any]:
        """Fetch current or most recent trading quote for a symbol."""
        sym = symbol.strip().upper()
        if not self._is_available:
            return {
                "symbol": sym,
                "status": "provider_unavailable",
                "price": None,
                "source": "pypsx_adapter"
            }

        try:
            if self._provider_name == "psxdata" and self._client:
                # Use psxdata quote fetch
                import psxdata
                quote = psxdata.get_quote(sym)
                if quote:
                    return {
                        "symbol": sym,
                        "status": "success",
                        "price": float(getattr(quote, "last", getattr(quote, "price", 0.0))),
                        "volume": int(getattr(quote, "volume", 0)),
                        "high": float(getattr(quote, "high", 0.0)),
                        "low": float(getattr(quote, "low", 0.0)),
                        "change_pct": float(getattr(quote, "change_pct", 0.0)),
                        "source": "psxdata_library",
                        "provenance": "pypsx_connector"
                    }
        except Exception as exc:
            logger.warning("Failed fetching live quote for %s from %s: %s", sym, self._provider_name, exc)

        return {
            "symbol": sym,
            "status": "fetch_error",
            "price": None,
            "source": self._provider_name
        }

    def fetch_historical_gap_check(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """Fetch historical bars via psx library for data validation and cross-check."""
        sym = symbol.strip().upper()
        if not self._is_available:
            return pd.DataFrame()

        try:
            if self._provider_name == "psxdata":
                import psxdata
                kwargs = {}
                if start_date: kwargs["start"] = start_date
                if end_date: kwargs["end"] = end_date
                df = psxdata.get_historical(sym, **kwargs)
                if isinstance(df, pd.DataFrame) and not df.empty:
                    df = df.copy()
                    df.columns = [c.lower() for c in df.columns]
                    df["provenance"] = "psxdata_library"
                    return df
        except Exception as exc:
            logger.debug("Gap check historical query for %s failed: %s", sym, exc)

        return pd.DataFrame()

    def get_capabilities(self) -> Dict[str, Any]:
        """Documented capability contract for examiner / audit transparency."""
        return {
            "provider": self._provider_name,
            "is_active": self._is_available,
            "supports_live_quotes": self._is_available,
            "supports_historical_ohlcv": self._is_available,
            "supports_financial_statements": False,
            "has_financial_statements": False,
            "supports_corporate_actions": False,
            "supports_publication_timestamps": False,
            "limitation_note": (
                "PSX library connectors provide price/volume feeds only. "
                "Quarterly financial statements and publication timestamps are strictly sourced "
                "from the verified central database."
            )
        }

    get_latest_quote = fetch_recent_quote
    get_historical_ohlcv = fetch_historical_gap_check

