"""High-speed direct CSV importer for InvestOPak.

Directly imports all individual stock CSVs into PostgreSQL market.price_bars
using batch inserts and per-stock commits.
"""
import os
import sys
import time
from pathlib import Path
import pandas as pd
from psycopg2.extras import execute_values
from sqlalchemy import text

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from backend.db.database import engine
from backend.db.load_historical_data import get_or_create_source_id
from backend import config

def run_import():
    source_id = get_or_create_source_id("PSX_Historical_CSV")

    with engine.connect() as conn:
        stocks_map = {r[0]: r[1] for r in conn.execute(text("SELECT symbol, stock_id FROM market.stocks")).fetchall()}
        existing_symbols = set(r[0] for r in conn.execute(text("SELECT s.symbol FROM market.price_bars pb JOIN market.stocks s ON pb.stock_id = s.stock_id GROUP BY s.symbol")).fetchall())

    direct_files = sorted([
        f for f in os.listdir(config.DATA_DIR)
        if f.endswith(".csv") and not f.startswith("PSX_") and not f.startswith("SARMAAYA") and not f.startswith("KSE100_INDEX")
    ])

    to_import = [f for f in direct_files if f[:-4].upper() not in existing_symbols and f[:-4].upper() in stocks_map]
    print(f"Total direct CSVs found: {len(direct_files)}", flush=True)
    print(f"Already in database: {len(existing_symbols)}", flush=True)
    print(f"Remaining to import: {len(to_import)}", flush=True)

    if not to_import:
        print("All direct CSVs are already imported!", flush=True)
        return

    sql = """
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

    t0 = time.time()
    raw_conn = engine.raw_connection()
    cur = raw_conn.cursor()
    total_bars = 0
    success_count = 0

    for idx, fname in enumerate(to_import, 1):
        sym = fname[:-4].upper()
        stock_id = stocks_map[sym]
        file_path = config.DATA_DIR / fname
        try:
            df = pd.read_csv(file_path)
            if df.empty:
                continue

            col_map = {str(c).lower().strip(): c for c in df.columns}
            d_col = col_map.get("date", col_map.get("day", col_map.get("time")))
            c_col = col_map.get("close", col_map.get("price"))
            o_col = col_map.get("open")
            h_col = col_map.get("high")
            l_col = col_map.get("low")
            v_col = col_map.get("volume", col_map.get("vol"))

            if not d_col or not c_col:
                continue

            df = df.dropna(subset=[d_col, c_col])
            tuples = []
            for _, row in df.iterrows():
                try:
                    c = float(str(row[c_col]).replace(",", ""))
                    if c <= 0:
                        continue
                    d = str(row[d_col]).strip()[:10]
                    o = float(str(row[o_col]).replace(",", "")) if o_col and pd.notna(row[o_col]) and float(str(row[o_col]).replace(",", "") or 0) > 0 else c
                    h = float(str(row[h_col]).replace(",", "")) if h_col and pd.notna(row[h_col]) and float(str(row[h_col]).replace(",", "") or 0) > 0 else max(o, c)
                    l = float(str(row[l_col]).replace(",", "")) if l_col and pd.notna(row[l_col]) and float(str(row[l_col]).replace(",", "") or 0) > 0 else min(o, c)
                    v = int(float(str(row[v_col]).replace(",", "") or 0)) if v_col and pd.notna(row[v_col]) else 0

                    h = max(h, o, c)
                    l = min(l, o, c)
                    tuples.append((
                        stock_id, d, "raw", source_id,
                        round(o, 4), round(h, 4), round(l, 4), round(c, 4), max(0, v)
                    ))
                except Exception:
                    pass

            if tuples:
                execute_values(cur, sql, tuples, page_size=5000)
                raw_conn.commit()
                total_bars += len(tuples)
                success_count += 1

            if idx % 10 == 0 or idx == len(to_import):
                print(f"  [{idx}/{len(to_import)}] Ingested {sym}: {len(tuples)} bars (Total bars: {total_bars})", flush=True)

        except Exception as e:
            raw_conn.rollback()
            print(f"  [ERROR] {sym} ({fname}): {e}", flush=True)

    cur.close()
    raw_conn.close()
    elapsed = time.time() - t0
    print(f"\n[DONE] Ingested {total_bars} bars across {success_count} stocks in {elapsed:.2f}s", flush=True)

if __name__ == "__main__":
    run_import()
