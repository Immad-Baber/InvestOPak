"""PSX Historical CSV Data Ingestion & Query Interface.

Provides robust validation, envelope bounds checking, duplicate handling,
source tracking via market.ingestion_runs, and high-performance upserts into
market.price_bars.
"""
from __future__ import annotations

import logging
import sys
import time
from datetime import datetime, date
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import pandas as pd
try:
    from sqlalchemy import text
except ImportError:
    text = None

CURRENT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = CURRENT_DIR.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from .database import engine, is_postgres_available
from .seed import seed_database, seed_data_sources
from backend import config

logger = logging.getLogger("investopak.ingestion")


def get_or_create_source_id(source_name: str = "PSX_Historical_CSV") -> int:
    """Return the source_id for the given data provider."""
    seed_data_sources()
    with engine.connect() as conn:
        res = conn.execute(
            text("SELECT source_id FROM market.data_sources WHERE source_name = :name"),
            {"name": source_name}
        ).fetchone()
        if res:
            return res[0]
        # Fallback insert
        ins = conn.execute(
            text("INSERT INTO market.data_sources (source_name, source_type, source_url) "
                 "VALUES (:name, 'price_provider', 'local://backend/data/stocks') RETURNING source_id"),
            {"name": source_name}
        ).fetchone()
        conn.commit()
        return ins[0]


def start_ingestion_run(source_id: int, dataset_type: str = "daily_prices") -> int:
    """Register a new ingestion run in market.ingestion_runs."""
    with engine.begin() as conn:
        res = conn.execute(
            text("""
                INSERT INTO market.ingestion_runs (source_id, dataset_type, status, started_at)
                VALUES (:source_id, :dataset_type, 'running', CURRENT_TIMESTAMP)
                RETURNING ingestion_run_id;
            """),
            {"source_id": source_id, "dataset_type": dataset_type}
        ).fetchone()
        return res[0]


def finish_ingestion_run(
    run_id: int,
    status: str,
    read: int,
    inserted: int,
    updated: int,
    skipped: int,
    error: Optional[str] = None
) -> None:
    """Finalize the ingestion run metrics."""
    with engine.begin() as conn:
        conn.execute(
            text("""
                UPDATE market.ingestion_runs
                SET status = :status,
                    records_read = :read,
                    records_inserted = :inserted,
                    records_updated = :updated,
                    records_skipped = :skipped,
                    error_message = :error,
                    finished_at = CURRENT_TIMESTAMP
                WHERE ingestion_run_id = :run_id;
            """),
            {
                "run_id": run_id,
                "status": status,
                "read": read,
                "inserted": inserted,
                "updated": updated,
                "skipped": skipped,
                "error": error,
            }
        )


def validate_and_sanitize_bars(df: pd.DataFrame, stock_id: int, source_id: int) -> Tuple[List[Dict[str, Any]], int, int]:
    """Validate OHLCV records, enforce envelope constraints, and return sanitized tuples."""
    sanitized: List[Dict[str, Any]] = []
    read_count = len(df)
    skipped_count = 0

    # Ensure sorted by date and remove duplicates
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]

    for dt_val, row in df.iterrows():
        try:
            # Bar Date validation
            if isinstance(dt_val, (pd.Timestamp, datetime)):
                bar_dt = dt_val.date()
            elif isinstance(dt_val, date):
                bar_dt = dt_val
            else:
                bar_dt = pd.to_datetime(dt_val).date()

            close_v = float(row.get("close", 0))
            if close_v <= 0 or pd.isna(close_v):
                skipped_count += 1
                continue

            open_v = float(row.get("open", close_v))
            high_v = float(row.get("high", close_v))
            low_v = float(row.get("low", close_v))
            vol_v = int(row.get("volume", 0)) if not pd.isna(row.get("volume", 0)) else 0

            # Fall back missing/non-positive opens or highs/lows to close
            if open_v <= 0 or pd.isna(open_v):
                open_v = close_v
            if high_v <= 0 or pd.isna(high_v):
                high_v = max(open_v, close_v)
            if low_v <= 0 or pd.isna(low_v):
                low_v = min(open_v, close_v)

            # Strict envelope check required by market.price_bars:
            # ck_price_bar_range: high >= low AND high >= open AND high >= close AND low <= open AND low <= close
            high_v = max(high_v, open_v, close_v)
            low_v = min(low_v, open_v, close_v)
            vol_v = max(0, vol_v)

            sanitized.append({
                "stock_id": stock_id,
                "bar_date": bar_dt,
                "series_type": "raw",
                "source_id": source_id,
                "open_price": round(open_v, 4),
                "high_price": round(high_v, 4),
                "low_price": round(low_v, 4),
                "close_price": round(close_v, 4),
                "volume": vol_v,
            })
        except Exception:
            skipped_count += 1

    return sanitized, read_count, skipped_count


def load_csv_data_to_postgres(
    tickers: Optional[List[str]] = None,
    max_stocks: int = 15,
    source_name: str = "PSX_Historical_CSV"
) -> Dict[str, Any]:
    """Ingest daily price bars from local CSV historical files into PostgreSQL.

    Args:
        tickers: Optional list of tickers to ingest. If None, prioritizes liquid/index tickers.
        max_stocks: Max stocks to ingest if tickers is not explicitly specified (0 for all).
        source_name: Name of provider in market.data_sources.

    Returns:
        Summary dict of counts.
    """
    if not is_postgres_available():
        print("[ERROR] PostgreSQL is not connected. Please check DATABASE_URL.")
        return {"status": "offline", "inserted": 0}

    from backend import data_loader

    # Seed universe first
    seed_database()
    source_id = get_or_create_source_id(source_name)

    all_discovered = data_loader.list_tickers()
    if tickers is None:
        priority = ["KSE100", "OGDC", "HBL", "LUCK", "ENGRO", "SYS", "MCB", "UBL", "FFC", "PPL", "PSO", "EFERT", "HUBC", "TRG", "SEARL"]
        chosen = [t for t in priority if t in all_discovered]
        if max_stocks > 0 and len(chosen) < max_stocks:
            remaining = [t for t in all_discovered if t not in chosen]
            chosen.extend(remaining[:max_stocks - len(chosen)])
        elif max_stocks == 0:
            chosen = all_discovered
        tickers = chosen

    from psycopg2.extras import execute_values

    # Fetch stock_id mapping
    stock_ids: Dict[str, int] = {}
    with engine.connect() as conn:
        for row in conn.execute(text("SELECT symbol, stock_id FROM market.stocks")):
            stock_ids[row[0]] = row[1]

    run_id = start_ingestion_run(source_id, "daily_prices")
    total_read = 0
    total_inserted = 0
    total_skipped = 0

    execute_values_sql = """
        INSERT INTO market.price_bars (
            stock_id, bar_date, series_type, source_id,
            open_price, high_price, low_price, close_price, volume
        ) VALUES %s
        ON CONFLICT (stock_id, bar_date, series_type, source_id)
        DO UPDATE SET
            open_price = EXCLUDED.open_price,
            high_price = EXCLUDED.high_price,
            low_price = EXCLUDED.low_price,
            close_price = EXCLUDED.close_price,
            volume = EXCLUDED.volume,
            ingested_at = CURRENT_TIMESTAMP;
    """

    print(f"[INGEST] Processing {len(tickers)} stocks into market.price_bars (Run #{run_id})...")
    start_t = time.time()

    raw_conn = engine.raw_connection()
    try:
        cur = raw_conn.cursor()
        for idx, ticker in enumerate(tickers, 1):
            stock_id = stock_ids.get(ticker.upper())
            if not stock_id:
                continue

            try:
                # Direct CSV load is fastest
                csv_path = config.DATA_DIR / f"{ticker.upper()}.csv"
                if csv_path.is_file():
                    df = pd.read_csv(csv_path)
                else:
                    df = data_loader.load_stock(ticker)

                if df is None or df.empty:
                    continue

                # Standardize columns
                col_map = {str(c).lower().strip(): c for c in df.columns}
                date_col = col_map.get("date", col_map.get("day", col_map.get("time")))
                close_col = col_map.get("close", col_map.get("price"))
                open_col = col_map.get("open")
                high_col = col_map.get("high")
                low_col = col_map.get("low")
                vol_col = col_map.get("volume", col_map.get("vol"))

                if date_col is None or close_col is None:
                    continue

                tuples = []
                read_count = len(df)
                total_read += read_count

                # Clean and sanitize rows
                df = df.dropna(subset=[date_col, close_col])
                for _, row in df.iterrows():
                    try:
                        c_val = float(str(row[close_col]).replace(",", ""))
                        if c_val <= 0:
                            total_skipped += 1
                            continue

                        d_str = str(row[date_col]).strip()[:10]
                        o_val = float(str(row[open_col]).replace(",", "")) if open_col and pd.notna(row[open_col]) and float(str(row[open_col]).replace(",", "") or 0) > 0 else c_val
                        h_val = float(str(row[high_col]).replace(",", "")) if high_col and pd.notna(row[high_col]) and float(str(row[high_col]).replace(",", "") or 0) > 0 else max(o_val, c_val)
                        l_val = float(str(row[low_col]).replace(",", "")) if low_col and pd.notna(row[low_col]) and float(str(row[low_col]).replace(",", "") or 0) > 0 else min(o_val, c_val)
                        v_val = int(float(str(row[vol_col]).replace(",", "") or 0)) if vol_col and pd.notna(row[vol_col]) else 0

                        h_val = max(h_val, o_val, c_val)
                        l_val = min(l_val, o_val, c_val)
                        v_val = max(0, v_val)

                        tuples.append((
                            stock_id, d_str, "raw", source_id,
                            round(o_val, 4), round(h_val, 4), round(l_val, 4), round(c_val, 4), v_val
                        ))
                    except Exception:
                        total_skipped += 1

                if tuples:
                    execute_values(cur, execute_values_sql, tuples, page_size=5000)
                    total_inserted += len(tuples)

                if idx % 25 == 0 or idx == len(tickers):
                    raw_conn.commit()
                    print(f"  [{idx:3d}/{len(tickers)}] Processed: total {total_inserted:,} bars stored...")
            except Exception as e:
                logger.debug("Error ingesting %s: %s", ticker, e)
                total_skipped += 1

        raw_conn.commit()
        cur.close()
    finally:
        raw_conn.close()

    elapsed = time.time() - start_t
    finish_ingestion_run(run_id, "completed", total_read, total_inserted, 0, total_skipped)
    print(f"[SUCCESS] Ingestion completed in {elapsed:.2f}s: {total_inserted} price bars stored in PostgreSQL.")

    return {
        "status": "completed",
        "ingestion_run_id": run_id,
        "stocks_processed": len(tickers),
        "records_read": total_read,
        "records_inserted": total_inserted,
        "records_skipped": total_skipped,
        "elapsed_seconds": round(elapsed, 2)
    }


def fetch_stock_prices_from_postgres(
    symbol: str,
    limit: Optional[int] = None,
    series_type: str = "raw"
) -> Optional[pd.DataFrame]:
    """Fetch historical daily price bars directly from market.price_bars.

    Returns:
        pd.DataFrame indexed by DatetimeIndex 'date' with columns:
        ['open', 'high', 'low', 'close', 'volume'] (matching data_loader format).
    """
    if not is_postgres_available():
        return None

    inner_query = """
        SELECT DISTINCT ON (pb.bar_date)
               pb.bar_date AS date,
               pb.open_price::float AS open,
               pb.high_price::float AS high,
               pb.low_price::float AS low,
               pb.close_price::float AS close,
               pb.volume::float AS volume
        FROM market.price_bars pb
        JOIN market.stocks s ON pb.stock_id = s.stock_id
        WHERE s.symbol = :symbol
          AND pb.series_type = :series_type
        ORDER BY pb.bar_date ASC, pb.ingested_at DESC, pb.price_bar_id DESC
    """
    query = f"SELECT * FROM ({inner_query}) sub"
    if limit and limit > 0:
        query += f" LIMIT {int(limit)}"

    try:
        with engine.connect() as conn:
            df = pd.read_sql_query(
                text(query),
                conn,
                params={"symbol": symbol.upper().strip(), "series_type": series_type}
            )

        if df.empty:
            return None

        df["date"] = pd.to_datetime(df["date"])
        df = df.set_index("date").sort_index()
        df = df[~df.index.duplicated(keep="last")]
        df.index.name = "date"
        return df
    except Exception as exc:
        logger.warning("Error fetching prices for %s from PostgreSQL: %s", symbol, exc)
        return None


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="PSX Historical Data Ingester")
    parser.add_argument("--all", action="store_true", help="Ingest all discovered PSX CSV tickers")
    parser.add_argument("--tickers", type=str, default="", help="Comma-separated ticker list")
    parser.add_argument("--limit", type=int, default=15, help="Number of priority stocks to ingest")

    args = parser.parse_args()

    if args.all:
        load_csv_data_to_postgres(tickers=None, max_stocks=0)
    elif args.tickers:
        t_list = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
        load_csv_data_to_postgres(tickers=t_list)
    else:
        load_csv_data_to_postgres(max_stocks=args.limit)
