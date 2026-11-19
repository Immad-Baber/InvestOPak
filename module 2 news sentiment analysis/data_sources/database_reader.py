"""Strictly read-only database connectors for PostgreSQL and SQLite.

Guarantees zero write operations on existing InvestOPak databases:
- SQLite opened via URI `?mode=ro` with `PRAGMA query_only = ON`.
- PostgreSQL session opened with `readonly=True` and only SELECT / information_schema queries permitted.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


@dataclass
class TableSummary:
    name: str
    row_count: int
    columns: List[str]


@dataclass
class DatabaseAuditResult:
    engine: str
    connected: bool
    read_only_enforced: bool
    tables: List[TableSummary] = field(default_factory=list)
    news_candidate_tables: List[str] = field(default_factory=list)
    company_candidate_tables: List[str] = field(default_factory=list)
    error: Optional[str] = None


class ReadOnlyDatabaseReader:
    """Read-only connector for existing project databases."""

    def __init__(
        self,
        sqlite_path: Optional[Path] = None,
        postgres_url: Optional[str] = None,
        connect_timeout: int = 5,
    ) -> None:
        self.sqlite_path = Path(sqlite_path) if sqlite_path else None
        self.postgres_url = postgres_url
        self.connect_timeout = connect_timeout

    @staticmethod
    def _validate_select_only(query: str) -> None:
        normalized = query.strip().lstrip("(").upper()
        if not (normalized.startswith("SELECT") or normalized.startswith("WITH") or normalized.startswith("PRAGMA")):
            raise PermissionError("ReadOnlyDatabaseReader only permits read-only SELECT/PRAGMA queries.")
        forbidden = ("INSERT ", "UPDATE ", "DELETE ", "DROP ", "ALTER ", "CREATE ", "TRUNCATE ", "REPLACE ")
        for kw in forbidden:
            if kw in normalized:
                raise PermissionError(f"Write keyword '{kw.strip()}' is strictly prohibited in read-only mode.")

    def audit_sqlite(self) -> DatabaseAuditResult:
        if not self.sqlite_path or not self.sqlite_path.exists():
            return DatabaseAuditResult(
                engine="sqlite",
                connected=False,
                read_only_enforced=True,
                error=f"SQLite file not found: {self.sqlite_path}",
            )
        try:
            uri = f"file:{self.sqlite_path.as_posix()}?mode=ro"
            conn = sqlite3.connect(uri, uri=True)
            conn.execute("PRAGMA query_only = ON;")
            cur = conn.cursor()
            rows = cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()
            tables: List[TableSummary] = []
            news_candidates: List[str] = []
            company_candidates: List[str] = []
            for (tname,) in rows:
                cnt = cur.execute(f'SELECT COUNT(*) FROM "{tname}"').fetchone()[0]
                cols = [c[1] for c in cur.execute(f'PRAGMA table_info("{tname}")').fetchall()]
                tables.append(TableSummary(name=tname, row_count=int(cnt), columns=cols))
                low = tname.lower()
                if any(k in low for k in ("news", "article", "headline", "sentiment")):
                    news_candidates.append(tname)
                if any(k in low for k in ("company", "companies", "ticker", "stock", "symbol")):
                    company_candidates.append(tname)
            conn.close()
            return DatabaseAuditResult(
                engine="sqlite",
                connected=True,
                read_only_enforced=True,
                tables=tables,
                news_candidate_tables=news_candidates,
                company_candidate_tables=company_candidates,
            )
        except Exception as exc:
            return DatabaseAuditResult(
                engine="sqlite",
                connected=False,
                read_only_enforced=True,
                error=f"{type(exc).__name__}: {exc}",
            )

    def query_sqlite(self, sql: str, params: Optional[tuple] = None) -> pd.DataFrame:
        self._validate_select_only(sql)
        if not self.sqlite_path or not self.sqlite_path.exists():
            raise FileNotFoundError(f"SQLite database not found: {self.sqlite_path}")
        uri = f"file:{self.sqlite_path.as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        try:
            conn.execute("PRAGMA query_only = ON;")
            return pd.read_sql_query(sql, conn, params=params)
        finally:
            conn.close()

    def audit_postgres(self) -> DatabaseAuditResult:
        if not self.postgres_url:
            return DatabaseAuditResult(
                engine="postgresql",
                connected=False,
                read_only_enforced=True,
                error="DATABASE_URL not configured",
            )
        try:
            import psycopg2
        except ImportError:
            return DatabaseAuditResult(
                engine="postgresql",
                connected=False,
                read_only_enforced=True,
                error="psycopg2 not installed",
            )
        try:
            conn = psycopg2.connect(self.postgres_url, connect_timeout=self.connect_timeout)
            conn.set_session(readonly=True, autocommit=True)
            cur = conn.cursor()
            cur.execute(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = 'public' ORDER BY table_name"
            )
            tnames = [r[0] for r in cur.fetchall()]
            tables: List[TableSummary] = []
            news_candidates: List[str] = []
            company_candidates: List[str] = []
            for tname in tnames:
                cur.execute(f'SELECT COUNT(*) FROM "{tname}"')
                cnt = cur.fetchone()[0]
                cur.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_schema = 'public' AND table_name = %s "
                    "ORDER BY ordinal_position",
                    (tname,),
                )
                cols = [r[0] for r in cur.fetchall()]
                tables.append(TableSummary(name=tname, row_count=int(cnt), columns=cols))
                low = tname.lower()
                if any(k in low for k in ("news", "article", "headline", "sentiment")):
                    news_candidates.append(tname)
                if any(k in low for k in ("company", "companies", "ticker", "stock", "symbol")):
                    company_candidates.append(tname)
            conn.close()
            return DatabaseAuditResult(
                engine="postgresql",
                connected=True,
                read_only_enforced=True,
                tables=tables,
                news_candidate_tables=news_candidates,
                company_candidate_tables=company_candidates,
            )
        except Exception as exc:
            return DatabaseAuditResult(
                engine="postgresql",
                connected=False,
                read_only_enforced=True,
                error=f"{type(exc).__name__}: {exc}",
            )

    def query_postgres(self, sql: str, params: Optional[tuple] = None) -> pd.DataFrame:
        self._validate_select_only(sql)
        if not self.postgres_url:
            raise ValueError("DATABASE_URL not configured")
        import psycopg2

        conn = psycopg2.connect(self.postgres_url, connect_timeout=self.connect_timeout)
        try:
            conn.set_session(readonly=True, autocommit=True)
            return pd.read_sql_query(sql, conn, params=params)
        finally:
            conn.close()

    def audit_all(self) -> Dict[str, Any]:
        pg = self.audit_postgres()
        sq = self.audit_sqlite()
        return {
            "postgresql": {
                "connected": pg.connected,
                "read_only_enforced": pg.read_only_enforced,
                "tables": [vars(t) for t in pg.tables],
                "news_candidate_tables": pg.news_candidate_tables,
                "company_candidate_tables": pg.company_candidate_tables,
                "error": pg.error,
            },
            "sqlite": {
                "connected": sq.connected,
                "read_only_enforced": sq.read_only_enforced,
                "tables": [vars(t) for t in sq.tables],
                "news_candidate_tables": sq.news_candidate_tables,
                "company_candidate_tables": sq.company_candidate_tables,
                "error": sq.error,
            },
        }
