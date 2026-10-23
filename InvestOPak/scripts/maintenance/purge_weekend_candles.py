"""Purge weekend dates (Saturdays and Sundays) from CSVs, PostgreSQL, and market_data.json."""
import json
import logging
import sys
from pathlib import Path
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
INVESTOPAK_DIR = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(INVESTOPAK_DIR))

from backend.db import database
from sqlalchemy import text

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("purge_weekends")

def clean_csv_weekends():
    stocks_dir = INVESTOPAK_DIR / "backend" / "data" / "stocks"
    total_purged = 0
    files_modified = 0

    if stocks_dir.exists():
        for csv_path in stocks_dir.glob("*.csv"):
            try:
                df = pd.read_csv(csv_path)
                if "date" in df.columns:
                    df["dt"] = pd.to_datetime(df["date"], errors="coerce")
                    weekend_mask = df["dt"].dt.weekday >= 5
                    num_weekends = weekend_mask.sum()
                    if num_weekends > 0:
                        df_clean = df[~weekend_mask].drop(columns=["dt"], errors="ignore")
                        df_clean.to_csv(csv_path, index=False)
                        total_purged += num_weekends
                        files_modified += 1
            except Exception as e:
                logger.error("Error cleaning %s: %s", csv_path.name, e)

    # Clean KSE history if in data/
    root_data = INVESTOPAK_DIR / "backend" / "data"
    for f in ["kse100_index_history_2002_2026.csv", "KSE100.csv"]:
        p = root_data / f
        if p.exists():
            try:
                df = pd.read_csv(p)
                if "date" in df.columns:
                    df["dt"] = pd.to_datetime(df["date"], errors="coerce")
                    weekend_mask = df["dt"].dt.weekday >= 5
                    num_weekends = weekend_mask.sum()
                    if num_weekends > 0:
                        df_clean = df[~weekend_mask].drop(columns=["dt"], errors="ignore")
                        df_clean.to_csv(p, index=False)
                        total_purged += num_weekends
                        files_modified += 1
            except Exception as e:
                logger.error("Error cleaning %s: %s", p.name, e)

    logger.info("Purged %d weekend rows across %d CSV files.", total_purged, files_modified)

def clean_db_weekends():
    if database.is_postgres_available() and database.engine is not None:
        try:
            with database.engine.begin() as conn:
                res = conn.execute(text("DELETE FROM market.price_bars WHERE EXTRACT(ISODOW FROM bar_date) IN (6, 7);"))
                logger.info("Deleted %d weekend price bars from PostgreSQL market.price_bars table.", res.rowcount)
        except Exception as e:
            logger.error("Error purging weekend rows from PostgreSQL: %s", e)
    else:
        logger.warning("PostgreSQL not available for weekend cleanup.")

def clean_market_data_json():
    mj = INVESTOPAK_DIR / "frontend" / "data" / "market_data.json"
    if not mj.exists():
        return
    try:
        with open(mj, "r", encoding="utf-8") as f:
            data = json.load(f)

        # 1. Clean index_chart
        idx_chart = data.get("market_overview", {}).get("index_chart", [])
        clean_idx = []
        for c in idx_chart:
            t = str(c.get("time", ""))[:10]
            try:
                dt = pd.to_datetime(t)
                if dt.weekday() < 5:
                    clean_idx.append(c)
            except Exception:
                clean_idx.append(c)
        if len(clean_idx) != len(idx_chart):
            data["market_overview"]["index_chart"] = clean_idx
            logger.info("Cleaned %d weekend candles from market_overview.index_chart", len(idx_chart) - len(clean_idx))

        # 2. Clean monitored stocks chart_data
        stocks = data.get("stocks", {})
        for sym, s in stocks.items():
            chart = s.get("chart_data", [])
            clean_c = []
            for c in chart:
                t = str(c.get("time", ""))[:10]
                try:
                    dt = pd.to_datetime(t)
                    if dt.weekday() < 5:
                        clean_c.append(c)
                except Exception:
                    clean_c.append(c)
            s["chart_data"] = clean_c

        with open(mj, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        logger.info("Saved cleaned market_data.json.")
    except Exception as e:
        logger.error("Error cleaning market_data.json: %s", e)

if __name__ == "__main__":
    clean_csv_weekends()
    clean_db_weekends()
    clean_market_data_json()
