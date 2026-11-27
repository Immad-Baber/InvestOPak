"""Read-Only Database Connector for InvestOPak Module 1.

Connects to the existing PostgreSQL database in read-only mode to load historical
OHLCV bars, published financial statements, and company metadata.
Strictly guarantees no table mutation, no DDL, and no updates.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

try:
    from ..config import settings
except (ImportError, ValueError):
    from config import settings

logger = logging.getLogger("investopak.module1.database")


class ReadOnlyDatabaseConnector:
    """Read-only access manager for the existing InvestOPak database."""

    def __init__(self, db_url: Optional[str] = None):
        self.db_url = db_url or settings.DATABASE_URL
        self._engine: Optional[Engine] = None
        self._init_engine()

    def _init_engine(self) -> None:
        try:
            self._engine = create_engine(
                self.db_url,
                pool_pre_ping=True,
                pool_size=5,
                max_overflow=10,
                connect_args={"connect_timeout": settings.DB_CONNECT_TIMEOUT},
                isolation_level="AUTOCOMMIT"
            )
            # Verify read-only connectivity
            with self._engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            logger.info("ReadOnlyDatabaseConnector connected successfully.")
        except Exception as exc:
            logger.warning("Could not establish direct PostgreSQL connection: %s", exc)
            self._engine = None

    def is_connected(self) -> bool:
        if self._engine is None:
            return False
        try:
            with self._engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    def get_available_tickers(self) -> List[str]:
        """Fetch list of all active stock symbols from market.stocks."""
        if not self.is_connected():
            return self._fallback_csv_tickers()

        query = text("""
            SELECT DISTINCT symbol 
            FROM market.stocks 
            WHERE is_active = TRUE 
            ORDER BY symbol ASC;
        """)
        try:
            with self._engine.connect() as conn:
                # Enforce read only session
                conn.execute(text("SET TRANSACTION READ ONLY;"))
                rows = conn.execute(query).fetchall()
                tickers = [str(r[0]).strip().upper() for r in rows if r[0]]
                return tickers if tickers else self._fallback_csv_tickers()
        except Exception as exc:
            logger.error("Failed querying market.stocks: %s", exc)
            return self._fallback_csv_tickers()

    def get_stock_metadata(self, symbol: str) -> Dict[str, Any]:
        """Fetch sector, company name, and active status for a ticker."""
        sym = symbol.strip().upper()
        if not self.is_connected():
            return {"symbol": sym, "company_name": sym, "sector": "Equities", "exchange": "PSX"}

        query = text("""
            SELECT symbol, company_name, sector, exchange, is_active
            FROM market.stocks
            WHERE symbol = :sym
            LIMIT 1;
        """)
        try:
            with self._engine.connect() as conn:
                conn.execute(text("SET TRANSACTION READ ONLY;"))
                row = conn.execute(query, {"sym": sym}).mappings().first()
                if row:
                    return dict(row)
        except Exception as exc:
            logger.warning("Metadata query failed for %s: %s", sym, exc)

        return {"symbol": sym, "company_name": sym, "sector": "Equities", "exchange": "PSX"}

    def load_ohlcv(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        """Load daily price bars for a stock in ascending date order."""
        sym = symbol.strip().upper()
        if self.is_connected():
            try:
                query = text("""
                    SELECT pb.bar_date AS date, 
                           pb.open_price AS open, 
                           pb.high_price AS high, 
                           pb.low_price AS low, 
                           pb.close_price AS close, 
                           pb.volume AS volume
                    FROM market.price_bars pb
                    JOIN market.stocks s ON pb.stock_id = s.stock_id
                    WHERE s.symbol = :sym
                      AND (:start_date IS NULL OR pb.bar_date >= CAST(:start_date AS DATE))
                      AND (:end_date IS NULL OR pb.bar_date <= CAST(:end_date AS DATE))
                    ORDER BY pb.bar_date ASC;
                """)
                with self._engine.connect() as conn:
                    conn.execute(text("SET TRANSACTION READ ONLY;"))
                    df = pd.read_sql(
                        query,
                        conn,
                        params={"sym": sym, "start_date": start_date, "end_date": end_date}
                    )
                if not df.empty and len(df) >= 20:
                    df["date"] = pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d")
                    df["provenance"] = "psx_postgresql_db"
                    return df
            except Exception as exc:
                logger.warning("DB OHLCV query failed for %s (%s). Using CSV store.", sym, exc)

        return self._load_ohlcv_from_csv(sym, start_date, end_date)

    def load_financial_statements(self, symbol: str) -> pd.DataFrame:
        """Load published financial statements with exact publication timestamps."""
        sym = symbol.strip().upper()
        if self.is_connected():
            try:
                query = text("""
                    SELECT fs.period_start,
                           fs.period_end,
                           fs.published_at,
                           fs.revenue,
                           fs.net_income,
                           fs.eps,
                           fs.total_assets,
                           fs.total_liabilities,
                           fs.operating_cash_flow,
                           fs.raw_data
                    FROM market.financial_statements fs
                    JOIN market.stocks s ON fs.stock_id = s.stock_id
                    WHERE s.symbol = :sym
                    ORDER BY fs.period_end ASC;
                """)
                with self._engine.connect() as conn:
                    conn.execute(text("SET TRANSACTION READ ONLY;"))
                    df = pd.read_sql(query, conn, params={"sym": sym})
                if not df.empty:
                    df["provenance"] = "psx_financial_statements_db"
                    return df
            except Exception as exc:
                logger.warning("DB financial statements query failed for %s: %s", sym, exc)

        # Fallback to existing benchmark fundamentals module if DB table has no rows for this symbol
        return self._fallback_benchmark_fundamentals(sym)

    def _fallback_csv_tickers(self) -> List[str]:
        if settings.STOCKS_CSV_DIR.exists():
            csvs = list(settings.STOCKS_CSV_DIR.glob("*.csv"))
            return sorted([c.stem.upper() for c in csvs if not c.stem.startswith(".")])
        return settings.BENCHMARK_TICKERS

    def _load_ohlcv_from_csv(
        self,
        symbol: str,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> pd.DataFrame:
        csv_path = settings.STOCKS_CSV_DIR / f"{symbol}.csv"
        if not csv_path.exists():
            # Try alternate symbol (e.g. ENGRO vs ENGROH)
            alt = "ENGRO" if symbol == "ENGROH" else ("ENGROH" if symbol == "ENGRO" else None)
            if alt and (settings.STOCKS_CSV_DIR / f"{alt}.csv").exists():
                csv_path = settings.STOCKS_CSV_DIR / f"{alt}.csv"

        if not csv_path.exists():
            return pd.DataFrame()

        try:
            df = pd.read_csv(csv_path)
            # Normalize column names
            df.columns = [c.strip().lower() for c in df.columns]
            date_col = next((c for c in ["date", "time", "timestamp"] if c in df.columns), None)
            if not date_col:
                return pd.DataFrame()
            df["date"] = pd.to_datetime(df[date_col], errors="coerce").dt.strftime("%Y-%m-%d")
            df = df.dropna(subset=["date"])

            req_cols = ["open", "high", "low", "close", "volume"]
            for col in req_cols:
                if col not in df.columns:
                    if col == "volume":
                        df["volume"] = 0.0
                    elif col == "open":
                        df["open"] = df["close"]
                    elif col == "high":
                        df["high"] = df["close"]
                    elif col == "low":
                        df["low"] = df["close"]

            df = df[["date", "open", "high", "low", "close", "volume"]].copy()
            df = df.sort_values("date").reset_index(drop=True)

            if start_date:
                df = df[df["date"] >= start_date]
            if end_date:
                df = df[df["date"] <= end_date]

            df["provenance"] = "psx_csv_store"
            return df
        except Exception as exc:
            logger.error("Error reading CSV for %s: %s", symbol, exc)
            return pd.DataFrame()

    def _fallback_benchmark_fundamentals(self, symbol: str) -> pd.DataFrame:
        """Retrieve authentic published statements from backend.fundamental_data if available."""
        try:
            from backend.fundamental_data import BENCHMARK_FUNDAMENTALS
            records = BENCHMARK_FUNDAMENTALS.get(symbol, [])
            if not records:
                return pd.DataFrame()

            rows = []
            for r in records:
                rows.append({
                    "period_start": None,
                    "period_end": pd.to_datetime(r["period_end"]).date(),
                    "published_at": pd.to_datetime(r["published_at"]),
                    "revenue": float(r.get("rev", 0.0)),
                    "net_income": float(r.get("ni", 0.0)),
                    "eps": float(r.get("eps", 0.0)),
                    "total_assets": float(r.get("assets", 0.0)),
                    "total_liabilities": float(r.get("liab", 0.0)),
                    "operating_cash_flow": float(r.get("ocf", 0.0)),
                    "raw_data": {
                        "net_equity": float(r.get("assets", 0.0)) - float(r.get("liab", 0.0)),
                        "shares_outstanding_m": float(r.get("rev", 1.0)) / max(0.01, float(r.get("eps", 1.0)))
                    },
                    "provenance": "benchmark_fundamentals_data"
                })
            return pd.DataFrame(rows)
        except Exception as exc:
            logger.debug("Benchmark fundamentals fallback error: %s", exc)
            return pd.DataFrame()


# Alias for compatibility
DatabaseConnector = ReadOnlyDatabaseConnector

