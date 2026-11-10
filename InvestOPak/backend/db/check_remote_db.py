"""Detailed check for the remote PostgreSQL database on Tailscale."""
from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR.parent) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR.parent))

import psycopg2
from backend.db.database import DATABASE_URL

def run():
    print("=" * 70)
    print("InvestOPak Remote PostgreSQL Database Inspection")
    print("=" * 70)
    print(f"DATABASE_URL: {DATABASE_URL}")

    # Connect with 10s timeout
    raw_url = DATABASE_URL.replace("postgresql+psycopg2://", "postgresql://")
    try:
        conn = psycopg2.connect(raw_url, connect_timeout=10)
    except Exception as e:
        print(f"\n[FAILED] Could not connect: {e}")
        return

    print("\n[SUCCESS] Connected to database over Tailscale!\n")
    cur = conn.cursor()

    cur.execute("SELECT current_user, current_database(), version();")
    user, db_name, ver = cur.fetchone()
    print(f"Connected User:    {user}")
    print(f"Database Name:     {db_name}")
    print(f"PostgreSQL Server: {ver.split(',')[0]}\n")

    # List schemas
    cur.execute("""
        SELECT schema_name 
        FROM information_schema.schemata 
        WHERE schema_name NOT IN ('information_schema', 'pg_catalog', 'pg_toast')
        ORDER BY schema_name;
    """)
    schemas = [r[0] for r in cur.fetchall()]
    print(f"Found Custom Schemas ({len(schemas)}): {schemas}\n")

    expected_schemas = ["app", "market", "quant", "research"]
    missing_schemas = [s for s in expected_schemas if s not in schemas]
    if missing_schemas:
        print(f"[NOTE] Missing expected schema(s): {missing_schemas}")

    total_tables = 0
    total_rows = 0

    for s in schemas:
        cur.execute(f"""
            SELECT table_name 
            FROM information_schema.tables 
            WHERE table_schema = '{s}' AND table_type = 'BASE TABLE'
            ORDER BY table_name;
        """)
        tables = [r[0] for r in cur.fetchall()]
        total_tables += len(tables)
        print(f"Schema [{s}] - {len(tables)} tables:")
        if not tables:
            print("  (No tables found)")
        for t in tables:
            try:
                cur.execute(f'SELECT COUNT(*) FROM "{s}"."{t}";')
                cnt = cur.fetchone()[0]
                total_rows += cnt
                sample = ""
                if cnt > 0 and t in ("stocks", "data_sources", "users", "price_bars"):
                    sample = f" (has {cnt} records)"
                print(f"  - {t:<32} {cnt:>6} rows {sample}")
            except Exception as ex:
                conn.rollback()
                print(f"  - {t:<32} (error: {ex})")
        print()

    print("=" * 70)
    print(f"Summary: {len(schemas)} schemas, {total_tables} tables, {total_rows} total rows.")
    print("=" * 70)

    # Check if market.stocks has symbols
    try:
        cur.execute("SELECT symbol, company_name FROM market.stocks LIMIT 5;")
        sample_stocks = cur.fetchall()
        if sample_stocks:
            print("\nSample stocks in market.stocks:")
            for sym, name in sample_stocks:
                print(f"  - {sym}: {name}")
    except Exception:
        conn.rollback()

    conn.close()

if __name__ == "__main__":
    run()
