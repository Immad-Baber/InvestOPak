"""Strictly read-only SQLite and PostgreSQL connectors for Module 0."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


class ReadOnlyDatabaseConnector:
    """Guarantees zero write operations on any existing InvestOPak database."""

    FORBIDDEN_KEYWORDS = (
        "INSERT ", "UPDATE ", "DELETE ", "DROP ", "ALTER ",
        "CREATE ", "TRUNCATE ", "REPLACE ", "ATTACH ", "VACUUM",
    )

    def __init__(
        self,
        sqlite_path: Optional[Path] = None,
        postgres_url: Optional[str] = None,
        connect_timeout: int = 5,
    ) -> None:
        self.sqlite_path = Path(sqlite_path) if sqlite_path else None
        self.postgres_url = postgres_url
        self.connect_timeout = connect_timeout

    @classmethod
    def _assert_read_only_sql(cls, sql: str) -> None:
        norm = sql.strip().lstrip("(").upper()
        if not (norm.startswith("SELECT") or norm.startswith("WITH") or norm.startswith("PRAGMA")):
            raise PermissionError("Only SELECT / WITH / PRAGMA queries are permitted in read-only mode.")
        for kw in cls.FORBIDDEN_KEYWORDS:
            if kw in norm:
                raise PermissionError(f"Prohibited write keyword '{kw.strip()}' rejected in read-only mode.")

    def inspect_sqlite(self) -> Dict[str, Any]:
        if not self.sqlite_path or not self.sqlite_path.exists():
            return {"engine": "sqlite", "connected": False, "read_only": True, "tables": [], "error": "file_not_found"}
        try:
            conn = sqlite3.connect(f"file:{self.sqlite_path.as_posix()}?mode=ro", uri=True)
            conn.execute("PRAGMA query_only = ON;")
            cur = conn.cursor()
            tnames = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").fetchall()]
            tables: List[Dict[str, Any]] = []
            for t in tnames:
                cnt = int(cur.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0])
                info = cur.execute(f'PRAGMA table_info("{t}")').fetchall()
                tables.append({
                    "table": t,
                    "row_count": cnt,
                    "columns": [{"name": c[1], "type": c[2]} for c in info],
                })
            conn.close()
            return {"engine": "sqlite", "path": str(self.sqlite_path), "connected": True, "read_only": True, "tables": tables, "error": None}
        except Exception as exc:
            return {"engine": "sqlite", "connected": False, "read_only": True, "tables": [], "error": f"{type(exc).__name__}: {exc}"}

    def query_sqlite(self, sql: str, params: Optional[tuple] = None) -> pd.DataFrame:
        self._assert_read_only_sql(sql)
        if not self.sqlite_path or not self.sqlite_path.exists():
            raise FileNotFoundError(f"SQLite file not found: {self.sqlite_path}")
        conn = sqlite3.connect(f"file:{self.sqlite_path.as_posix()}?mode=ro", uri=True)
        try:
            conn.execute("PRAGMA query_only = ON;")
            return pd.read_sql_query(sql, conn, params=params)
        finally:
            conn.close()

    def inspect_postgres(self) -> Dict[str, Any]:
        if not self.postgres_url:
            return {"engine": "postgresql", "connected": False, "read_only": True, "tables": [], "error": "DATABASE_URL_not_set"}
        try:
            import psycopg2
            conn = psycopg2.connect(self.postgres_url, connect_timeout=self.connect_timeout)
            conn.set_session(readonly=True, autocommit=True)
            cur = conn.cursor()
            cur.execute("SELECT table_schema, table_name FROM information_schema.tables WHERE table_schema NOT IN ('pg_catalog', 'information_schema') ORDER BY table_schema, table_name")
            rows = cur.fetchall()
            tables: List[Dict[str, Any]] = []
            for schema, tname in rows:
                cur.execute(f'SELECT COUNT(*) FROM "{schema}"."{tname}"')
                cnt = int(cur.fetchone()[0])
                cur.execute(
                    "SELECT column_name, data_type FROM information_schema.columns WHERE table_schema=%s AND table_name=%s ORDER BY ordinal_position",
                    (schema, tname),
                )
                cols = [{"name": r[0], "type": r[1]} for r in cur.fetchall()]
                tables.append({"schema": schema, "table": tname, "row_count": cnt, "columns": cols})
            conn.close()
            return {"engine": "postgresql", "connected": True, "read_only": True, "tables": tables, "error": None}
        except Exception as exc:
            return {"engine": "postgresql", "connected": False, "read_only": True, "tables": [], "error": f"{type(exc).__name__}: {exc}"}

    def inspect_all(self) -> Dict[str, Any]:
        return {"sqlite": self.inspect_sqlite(), "postgresql": self.inspect_postgres()}
