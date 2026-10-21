"""Historical CSV to PostgreSQL Data Loader & Query Interface.

Reads PSX historical CSV data and inserts into PostgreSQL `price_bars` table,
and provides helper functions to query price data directly from PostgreSQL.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Optional, Dict, Any
import pandas as pd
from sqlalchemy import text

CURRENT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = CURRENT_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from .database import engine, is_postgres_available
from .seed import seed_database


def load_csv_data_to_postgres(tickers: Optional[List[str]] = None, max_stocks: int = 10) -> int:
    """Load historical price data from CSV files into PostgreSQL price_bars table."""
    if not is_postgres_available():
        print("[ERROR] PostgreSQL is not connected. Please set DATABASE_URL.")
        return 0

    from backend import data_loader

    if tickers is None:
        all_tickers = data_loader.list_tickers()
        # Seed top market movers and benchmark by default
        priority = ["KSE100", "OGDC", "HBL", "LUCK", "ENGRO", "SYS", "MCB", "UBL", "FFC", "PPL"]
        tickers = [t for t in priority if t in all_tickers]
        remaining = [t for t in all_tickers if t not in tickers]
        tickers.extend(remaining[:max(0, max_stocks - len(tickers))])

    print(f"Loading historical prices for {len(tickers)} stocks into PostgreSQL...")
    seed_database()

    # Get stock_id mapping from database
    stock_ids: Dict[str, int] = {}
    with engine.connect() as conn:
        res = conn.execute(text("SELECT symbol, stock_id FROM stocks"))
        for row in res:
            stock_ids[row[0]] = row[1]

    total_bars_inserted = 0
    insert_sql = text("""
        INSERT INTO price_bars (
            stock_id, bar_time, interval, adjustment_type,
            open_price, high_price, low_price, close_price, volume, turnover_value
        )
        VALUES (
            :stock_id, :bar_time, '1d', 'raw',
            :open, :high, :low, :close, :volume, :turnover
        )
        ON CONFLICT (stock_id, interval, bar_time, adjustment_type) DO UPDATE SET
            open_price = EXCLUDED.open_price,
            high_price = EXCLUDED.high_price,
            low_price = EXCLUDED.low_price,
            close_price = EXCLUDED.close_price,
            volume = EXCLUDED.volume,
            turnover_value = EXCLUDED.turnover_value;
    """)

    for ticker in tickers:
        stock_id = stock_ids.get(ticker.upper())
        if not stock_id:
            continue

        try:
            df = data_loader.load_stock(ticker)
            if df is None or df.empty:
                continue

            records = []
            for dt, row in df.iterrows():
                try:
                    open_val = float(row.get("open", row.get("close", 0)))
                    high_val = float(row.get("high", row.get("close", 0)))
                    low_val = float(row.get("low", row.get("close", 0)))
                    close_val = float(row.get("close", 0))
                    vol_val = int(row.get("volume", 0))

                    if open_val <= 0 or close_val <= 0 or high_val <= 0 or low_val <= 0:
                        continue

                    # Envelope constraint safety: high >= all, low <= all
                    high_val = max(high_val, open_val, close_val)
                    low_val = min(low_val, open_val, close_val)

                    records.append({
                        "stock_id": stock_id,
                        "bar_time": pd.to_datetime(dt).to_pydatetime(),
                        "open": round(open_val, 4),
                        "high": round(high_val, 4),
                        "low": round(low_val, 4),
                        "close": round(close_val, 4),
                        "volume": max(0, vol_val),
                        "turnover": round(close_val * vol_val, 2),
                    })
                except Exception:
                    continue

            if records:
                with engine.begin() as conn:
                    conn.execute(insert_sql, records)
                total_bars_inserted += len(records)
                print(f"  -> {ticker}: Inserted {len(records)} daily price bars")
        except Exception as e:
            print(f"  -> {ticker}: Skipped due to error: {e}")

    print(f"[SUCCESS] Total {total_bars_inserted} price bars loaded into PostgreSQL!")
    return total_bars_inserted


def fetch_stock_prices_from_postgres(symbol: str, limit: int = 500) -> Optional[pd.DataFrame]:
    """Fetch historical price bars directly from PostgreSQL."""
    if not is_postgres_available():
        return None

    query = text("""
        SELECT pb.bar_time, pb.open_price AS open, pb.high_price AS high,
               pb.low_price AS low, pb.close_price AS close, pb.volume, pb.turnover_value
        FROM price_bars pb
        JOIN stocks s ON pb.stock_id = s.stock_id
        WHERE s.symbol = :symbol AND pb.interval = '1d' AND pb.adjustment_type = 'raw'
        ORDER BY pb.bar_time ASC
        LIMIT :limit
    """)

    with engine.connect() as conn:
        df = pd.read_sql_query(query, conn, params={"symbol": symbol.upper().strip(), "limit": limit})

    if df.empty:
        return None

    df["bar_time"] = pd.to_datetime(df["bar_time"])
    df.set_index("bar_time", inplace=True)
    df.index.name = "date"
    return df


if __name__ == "__main__":
    load_csv_data_to_postgres(max_stocks=10)
