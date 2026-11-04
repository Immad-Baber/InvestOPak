"""PostgreSQL Connection & Lifecycle Manager for InvestOPak."""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Optional

try:
    from sqlalchemy import create_engine, text
    from sqlalchemy.orm import declarative_base, sessionmaker
    _SQLALCHEMY_AVAILABLE = True
except ImportError:
    create_engine = None
    text = None
    sessionmaker = None
    _SQLALCHEMY_AVAILABLE = False
    def declarative_base():
        class _Base:
            pass
        return _Base

try:
    from dotenv import load_dotenv
    # Load .env from backend or project root
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")
except ImportError:
    pass

logger = logging.getLogger("investopak.db")

SCHEMA_FILE = Path(__file__).resolve().parent / "schema.sql"

# Get connection string from environment or default to local PostgreSQL
DEFAULT_DB_URL = "postgresql+psycopg2://postgres:admin@localhost:5432/investopak"
DATABASE_URL = os.getenv("DATABASE_URL", DEFAULT_DB_URL).strip()

engine = None
SessionLocal = None
Base = declarative_base()

if _SQLALCHEMY_AVAILABLE and DATABASE_URL:
    try:
        # Normalize postgres:// and postgresql:// to postgresql+psycopg2:// for SQLAlchemy compatibility
        if DATABASE_URL.startswith("postgres://"):
            DATABASE_URL = DATABASE_URL.replace("postgres://", "postgresql+psycopg2://", 1)
        elif DATABASE_URL.startswith("postgresql://") and not DATABASE_URL.startswith("postgresql+"):
            DATABASE_URL = DATABASE_URL.replace("postgresql://", "postgresql+psycopg2://", 1)

        engine = create_engine(
            DATABASE_URL,
            pool_size=10,
            max_overflow=20,
            pool_pre_ping=True,
            connect_args={"connect_timeout": 5}
        )
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        logger.info("PostgreSQL engine configured successfully.")
    except Exception as exc:
        logger.warning("Could not initialize PostgreSQL engine: %s", exc)
        engine = None
        SessionLocal = None


_pg_available_cache = None
_pg_available_time = 0.0

def is_postgres_available() -> bool:
    """Return True if PostgreSQL is configured and responsive to ping."""
    global _pg_available_cache, _pg_available_time
    import time
    now = time.monotonic()
    if _pg_available_cache is not None and (now - _pg_available_time < 30.0):
        return _pg_available_cache
    if not _SQLALCHEMY_AVAILABLE or engine is None:
        _pg_available_cache = False
        _pg_available_time = now
        return False
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        _pg_available_cache = True
        _pg_available_time = now
        return True
    except Exception as exc:
        logger.debug("PostgreSQL ping failed: %s", exc)
        _pg_available_cache = False
        _pg_available_time = now
        return False


def get_db():
    """Dependency helper for FastAPI endpoints."""
    if SessionLocal is None:
        raise RuntimeError("PostgreSQL database is not configured. Set DATABASE_URL in environment.")
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db(target_engine=None) -> bool:
    """Execute schema.sql against PostgreSQL database."""
    eng = target_engine or engine
    if eng is None:
        print("[ERROR] No PostgreSQL engine available. Please set DATABASE_URL.")
        return False

    if not SCHEMA_FILE.exists():
        print(f"[ERROR] Schema file not found: {SCHEMA_FILE}")
        return False

    sql_content = SCHEMA_FILE.read_text(encoding="utf-8")
    print(f"Applying schema ({len(sql_content.splitlines())} lines) to PostgreSQL...")

    try:
        # Use raw connection to execute multi-statement SQL script with extensions & triggers
        raw_conn = eng.raw_connection()
        try:
            cursor = raw_conn.cursor()
            cursor.execute(sql_content)
            raw_conn.commit()
            print("[SUCCESS] InvestOPak PostgreSQL schema successfully applied!")
            return True
        finally:
            raw_conn.close()
    except Exception as e:
        print(f"[ERROR] Failed to execute schema.sql: {e}")
        return False


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="InvestOPak Database Utility")
    parser.add_argument("--check", action="store_true", help="Check PostgreSQL connection status")
    parser.add_argument("--init", action="store_true", help="Initialize database tables with schema.sql")
    parser.add_argument("--url", type=str, default=None, help="Optional database URL override")

    args = parser.parse_args()

    if args.url:
        os.environ["DATABASE_URL"] = args.url
        DATABASE_URL = args.url
        engine = create_engine(DATABASE_URL)

    if args.init:
        init_db()
    elif args.check or True:
        status = is_postgres_available()
        print(f"PostgreSQL Configured URL: {DATABASE_URL or '(not set)'}")
        print(f"PostgreSQL Active Connection: {'ONLINE' if status else 'OFFLINE (SQLite fallback active)'}")
