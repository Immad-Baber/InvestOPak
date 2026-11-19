"""Exhaustive Audit of all existing PSX data across all storage layers."""
import sys
from pathlib import Path
import json
import pandas as pd
import numpy as np

module_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(module_root))

from config import settings
from data_sources.database_connector import ReadOnlyDatabaseConnector
from sqlalchemy import text

backend_dir = module_root.parent / "backend"
stocks_csv_dir = backend_dir / "data" / "stocks"
raw_dps_dir = module_root / "data" / "raw" / "psx_portal"
raw_sarmaya_dir = module_root / "data" / "raw" / "sarmaya"
raw_pypsx_dir = module_root / "data" / "raw" / "pypsx"

print("=" * 80)
print("STAGE 1: AUDITING ALL EXISTING INVESTOPAK DATA")
print("=" * 80)

# 1. Audit PostgreSQL
db = ReadOnlyDatabaseConnector()
pg_connected = db.is_connected()
print(f"PostgreSQL Connected: {pg_connected}")

pg_stocks = pd.DataFrame()
pg_price_stats = pd.DataFrame()
pg_stmts = pd.DataFrame()

if pg_connected:
    with db._engine.connect() as conn:
        pg_stocks = pd.read_sql("""
            SELECT stock_id, symbol, company_name, sector, exchange, currency, is_active, created_at, updated_at
            FROM market.stocks
        """, conn)
        
        pg_price_stats = pd.read_sql("""
            SELECT stock_id, count(*) as bar_count, min(bar_date) as min_date, max(bar_date) as max_date,
                   count(volume) as vol_count, count(CASE WHEN volume = 0 THEN 1 END) as zero_vol_count,
                   count(DISTINCT source_id) as sources_count
            FROM market.price_bars
            GROUP BY stock_id
        """, conn)
        
        pg_stmts = pd.read_sql("""
            SELECT stock_id, statement_id, statement_type, period_start, period_end, published_at,
                   revenue, net_income, eps, total_assets, total_liabilities, operating_cash_flow
            FROM market.financial_statements
        """, conn)

print(f"PostgreSQL Stocks: {len(pg_stocks)}")
print(f"PostgreSQL Stocks with price bars: {len(pg_price_stats)}")
print(f"PostgreSQL Total price bars: {pg_price_stats['bar_count'].sum() if not pg_price_stats.empty else 0}")
print(f"PostgreSQL Total financial statements: {len(pg_stmts)} across {pg_stmts['stock_id'].nunique() if not pg_stmts.empty else 0} stocks")

# 2. Audit Backend Stock CSVs
csv_files = list(stocks_csv_dir.glob("*.csv"))
print(f"\nBackend CSV Files count: {len(csv_files)}")

csv_audit = []
for p in csv_files:
    sym = p.stem.upper()
    try:
        # Quick parse
        df = pd.read_csv(p)
        if df.empty or "date" not in df.columns:
            csv_audit.append({"symbol": sym, "csv_bars": 0, "csv_min_date": None, "csv_max_date": None})
        else:
            csv_audit.append({
                "symbol": sym,
                "csv_bars": len(df),
                "csv_min_date": str(df["date"].min()),
                "csv_max_date": str(df["date"].max())
            })
    except Exception:
        csv_audit.append({"symbol": sym, "csv_bars": 0, "csv_min_date": None, "csv_max_date": None})

csv_df = pd.DataFrame(csv_audit)
print(f"Backend CSVs with >0 rows: {(csv_df['csv_bars'] > 0).sum()}")
print(f"Backend CSVs Total price bars: {csv_df['csv_bars'].sum()}")

# 3. Audit Module 1 DPS Portal JSONs
dps_files = list(raw_dps_dir.glob("*_dps.json"))
print(f"\nModule 1 DPS Portal JSONs: {len(dps_files)}")

dps_audit = []
for p in dps_files:
    sym = p.stem.replace("_dps", "").upper()
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        ann_cnt = len(data.get("announcements", []))
        ann_dates = [a.get("date") for a in data.get("announcements", []) if a.get("date")]
        ann_earliest = min(ann_dates) if ann_dates else None
        ann_latest = max(ann_dates) if ann_dates else None
        
        ann_fin = data.get("annual_financials", {})
        qtr_fin = data.get("quarterly_financials", {})
        ratios = data.get("ratios", {})
        
        has_ann_fin = bool(ann_fin and any(len(v) > 0 for k, v in ann_fin.items() if k != ""))
        has_qtr_fin = bool(qtr_fin and any(len(v) > 0 for k, v in qtr_fin.items() if k != ""))
        has_ratios = bool(ratios and len(ratios) > 0)
        
        dps_audit.append({
            "symbol": sym,
            "dps_announcements": ann_cnt,
            "dps_ann_earliest": ann_earliest,
            "dps_ann_latest": ann_latest,
            "dps_has_annual": has_ann_fin,
            "dps_has_quarterly": has_qtr_fin,
            "dps_has_ratios": has_ratios,
            "dps_collected_at": data.get("collected_at")
        })
    except Exception as e:
        dps_audit.append({
            "symbol": sym,
            "dps_announcements": 0,
            "dps_ann_earliest": None,
            "dps_ann_latest": None,
            "dps_has_annual": False,
            "dps_has_quarterly": False,
            "dps_has_ratios": False,
            "dps_collected_at": None
        })

dps_df = pd.DataFrame(dps_audit)
print(f"DPS Companies with announcements: {(dps_df['dps_announcements'] > 0).sum()}")
print(f"DPS Companies with annual financials: {dps_df['dps_has_annual'].sum()}")
print(f"DPS Companies with quarterly financials: {dps_df['dps_has_quarterly'].sum()}")

# 4. Audit PyPSX Reference Assets
pypsx_ref_path = None
for p in sys.path:
    candidate = Path(p) / "pypsx" / "reference" / "indices_sectors_constituents.json"
    if candidate.exists():
        pypsx_ref_path = candidate
        break

pypsx_symbols = []
pypsx_sectors = {}
if pypsx_ref_path:
    with open(pypsx_ref_path, "r", encoding="utf-8") as f:
        py_data = json.load(f)
    pypsx_symbols = list(py_data.get("symbols", {}).keys())
    pypsx_sectors = py_data.get("sectors", {})
print(f"\nPyPSX Reference Symbols: {len(pypsx_symbols)}, Sectors: {len(pypsx_sectors)}")

# 5. Build Combined Initial Coverage Matrix
all_symbols = sorted(list(set(
    pg_stocks["symbol"].tolist() + 
    csv_df["symbol"].tolist() + 
    dps_df["symbol"].tolist() + 
    pypsx_symbols
)))
print(f"\nTOTAL UNIQUE DISCOVERED PSX SYMBOLS ACROSS ALL SOURCES: {len(all_symbols)}")

matrix = pd.DataFrame({"symbol": all_symbols})
if not pg_stocks.empty:
    pg_merged = pg_stocks.merge(pg_price_stats, on="stock_id", how="left")
    pg_merged = pg_merged.rename(columns={
        "bar_count": "pg_bar_count",
        "min_date": "pg_min_date",
        "max_date": "pg_max_date",
        "company_name": "pg_company_name",
        "sector": "pg_sector",
        "is_active": "pg_is_active"
    })
    matrix = matrix.merge(pg_merged[["symbol", "pg_company_name", "pg_sector", "pg_is_active", "pg_bar_count", "pg_min_date", "pg_max_date"]], on="symbol", how="left")
else:
    matrix["pg_bar_count"] = 0

matrix = matrix.merge(csv_df, on="symbol", how="left")
matrix = matrix.merge(dps_df, on="symbol", how="left")
matrix["in_pypsx"] = matrix["symbol"].isin(pypsx_symbols)

out_matrix_path = module_root / "reports" / "psx_initial_audit_matrix.csv"
matrix.to_csv(out_matrix_path, index=False)
print(f"Saved initial audit matrix ({len(matrix)} symbols) to {out_matrix_path}")

# Display high-level summary metrics
summary = {
    "total_unique_symbols": len(all_symbols),
    "in_postgresql_stocks": len(pg_stocks),
    "in_postgresql_price_bars": int((matrix["pg_bar_count"] > 0).sum()),
    "total_postgresql_bars": int(matrix["pg_bar_count"].sum()) if "pg_bar_count" in matrix else 0,
    "in_backend_csvs": int((matrix["csv_bars"] > 0).sum()),
    "total_backend_csv_bars": int(matrix["csv_bars"].sum()),
    "in_dps_collected": len(dps_df),
    "in_pypsx_reference": len(pypsx_symbols)
}
print("\n=== AUDIT SUMMARY ===")
print(json.dumps(summary, indent=2))
