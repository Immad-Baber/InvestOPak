"""PSX Stock Universe & Metadata Database Seeder."""
from __future__ import annotations

import sys
from pathlib import Path
from sqlalchemy import text

# Ensure parent directory is in path
CURRENT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = CURRENT_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from .database import engine, is_postgres_available, init_db


def seed_database(limit: int = 0) -> int:
    """Seed PostgreSQL with the PSX stocks discovered by data_loader."""
    if not is_postgres_available():
        print("[ERROR] PostgreSQL database is not connected. Please check DATABASE_URL.")
        return 0

    from backend import data_loader

    print("Discovering PSX stock tickers from data repository...")
    tickers = data_loader.list_tickers()
    if not tickers:
        print("[WARN] No tickers discovered from CSV files.")
        return 0

    if limit > 0:
        tickers = tickers[:limit]

    print(f"Discovered {len(tickers)} tickers. Seeding into PostgreSQL stocks table...")

    insert_sql = text("""
        INSERT INTO stocks (symbol, company_name, sector, exchange, asset_type, is_tradable)
        VALUES (:symbol, :company_name, :sector, 'PSX', :asset_type, :is_tradable)
        ON CONFLICT (symbol) DO UPDATE SET
            company_name = EXCLUDED.company_name,
            asset_type = EXCLUDED.asset_type,
            is_tradable = EXCLUDED.is_tradable,
            updated_at = CURRENT_TIMESTAMP;
    """)

    seeded = 0
    with engine.begin() as conn:
        for ticker in tickers:
            symbol = ticker.strip().upper()
            is_index = symbol in ("KSE100", "ALLSHR", "KMI30", "KSE30")
            asset_type = "index" if is_index else "equity"
            is_tradable = not is_index

            conn.execute(
                insert_sql,
                {
                    "symbol": symbol,
                    "company_name": f"{symbol} - Pakistan Stock Exchange",
                    "sector": "Benchmark Index" if is_index else "Equities",
                    "asset_type": asset_type,
                    "is_tradable": is_tradable,
                }
            )
            seeded += 1

    print(f"[SUCCESS] Successfully seeded {seeded} PSX stocks into PostgreSQL!")
    return seeded


if __name__ == "__main__":
    init_db()
    seed_database()
