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


def seed_data_sources() -> int:
    """Ensure standard market data sources are registered."""
    if not is_postgres_available():
        return 0

    sql = text("""
        INSERT INTO market.data_sources (source_name, source_type, source_url, is_active)
        VALUES (:name, :type, :url, TRUE)
        ON CONFLICT (source_name) DO UPDATE SET
            source_type = EXCLUDED.source_type,
            source_url = EXCLUDED.source_url,
            is_active = TRUE;
    """)

    sources = [
        {"name": "PSX_Historical_CSV", "type": "price_provider", "url": "local://backend/data/stocks"},
        {"name": "PSX_Official_Portal", "type": "price_provider", "url": "https://dps.psx.com.pk"},
        {"name": "PSX_Financial_Portal", "type": "financial_provider", "url": "https://dps.psx.com.pk/financials"},
    ]

    count = 0
    with engine.begin() as conn:
        for s in sources:
            conn.execute(sql, s)
            count += 1
    return count


def seed_database(limit: int = 0) -> int:
    """Seed PostgreSQL with the PSX stocks discovered by data_loader into market.stocks."""
    if not is_postgres_available():
        print("[ERROR] PostgreSQL database is not connected. Please check DATABASE_URL.")
        return 0

    from backend import data_loader

    # Seed data sources first
    seed_data_sources()

    print("Discovering PSX stock tickers from data repository...")
    tickers = data_loader.list_tickers()
    if not tickers:
        print("[WARN] No tickers discovered from CSV files.")
        return 0

    if limit > 0:
        tickers = tickers[:limit]

    print(f"Discovered {len(tickers)} tickers. Seeding into market.stocks table...")

    insert_sql = text("""
        INSERT INTO market.stocks (symbol, company_name, sector, exchange, currency, is_active)
        VALUES (:symbol, :company_name, :sector, 'PSX', 'PKR', TRUE)
        ON CONFLICT (symbol) DO UPDATE SET
            company_name = EXCLUDED.company_name,
            sector = EXCLUDED.sector,
            is_active = TRUE,
            updated_at = CURRENT_TIMESTAMP;
    """)

    seeded = 0
    with engine.begin() as conn:
        for ticker in tickers:
            symbol = ticker.strip().upper()
            is_index = symbol in ("KSE100", "ALLSHR", "KMI30", "KSE30", "BKTI", "OGTI")
            sector = "Benchmark Index" if is_index else "Equities"
            company_name = f"{symbol} Index" if is_index else f"{symbol} - Pakistan Stock Exchange"

            conn.execute(
                insert_sql,
                {
                    "symbol": symbol,
                    "company_name": company_name,
                    "sector": sector,
                }
            )
            seeded += 1

    print(f"[SUCCESS] Successfully seeded {seeded} PSX stocks into market.stocks!")
    return seeded


if __name__ == "__main__":
    init_db()
    seed_database()

