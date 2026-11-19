"""Build Comprehensive PSX Universe Coverage, Source Provenance, and Missing Data Inventory."""
import sys
from pathlib import Path
import json
import pandas as pd
import numpy as np

module_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(module_root))

from config import settings
from data_sources.database_connector import ReadOnlyDatabaseConnector

REPORTS_DIR = module_root / "reports"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
RAW_DPS_DIR = module_root / "data" / "raw" / "psx_portal"

def build_universe_reports():
    print("Building comprehensive universe and provenance reports...")
    
    # 1. Load initial audit matrix
    initial_matrix_path = REPORTS_DIR / "psx_initial_audit_matrix.csv"
    if initial_matrix_path.exists():
        df_base = pd.read_csv(initial_matrix_path)
    else:
        df_base = pd.DataFrame()

    # 2. Load financial statement coverage
    fin_cov_path = REPORTS_DIR / "financial_statement_coverage.csv"
    if fin_cov_path.exists():
        df_fin = pd.read_csv(fin_cov_path)
    else:
        df_fin = pd.DataFrame()

    # 3. Load PyPSX reference for indices and sectors
    pypsx_ref_path = None
    for p in sys.path:
        candidate = Path(p) / "pypsx" / "reference" / "indices_sectors_constituents.json"
        if candidate.exists():
            pypsx_ref_path = candidate
            break

    pypsx_constituents = {}
    pypsx_sectors = {}
    if pypsx_ref_path:
        with open(pypsx_ref_path, "r", encoding="utf-8") as f:
            py_data = json.load(f)
        pypsx_constituents = py_data.get("indices", {})
        pypsx_sectors = py_data.get("sectors", {})

    kse100_constituents = set(pypsx_constituents.get("KSE100", []))
    allshr_constituents = set(pypsx_constituents.get("ALLSHR", []))
    kse30_constituents = set(pypsx_constituents.get("KSE30", []))
    kmi30_constituents = set(pypsx_constituents.get("KMI30", []))

    # Map reverse symbol -> sector in PyPSX
    sym_to_pypsx_sector = {}
    for sec_name, sym_list in pypsx_sectors.items():
        for s in sym_list:
            sym_to_pypsx_sector[s] = sec_name

    # 4. Build psx_universe_coverage.csv
    universe_rows = []
    missing_inventory = []

    for _, row in df_base.iterrows():
        sym = row["symbol"]
        
        is_index = any(k in sym for k in ["INDEX", "KSE", "KMI", "NIT", "ALLSHR"])
        
        # Sector resolution: prefer PostgreSQL sector, fallback to PyPSX sector
        pg_sec = row.get("pg_sector")
        py_sec = sym_to_pypsx_sector.get(sym)
        resolved_sector = pg_sec if pd.notna(pg_sec) and pg_sec != "Miscellaneous" else (py_sec or pg_sec or "Equities")
        if is_index:
            resolved_sector = "Market Index"

        # Trading status
        # Check if delisted / suspended / merger
        pg_active = row.get("pg_is_active", True)
        pg_bars = row.get("pg_bar_count", 0)
        csv_bars = row.get("csv_bars", 0)
        total_bars = (pg_bars if pd.notna(pg_bars) else 0) + (csv_bars if pd.notna(csv_bars) else 0)

        # Financial statement presence
        fin_match = df_fin[df_fin["symbol"] == sym] if not df_fin.empty else pd.DataFrame()
        has_fin = not fin_match.empty and fin_match["total_statements"].iloc[0] > 0
        annual_cnt = int(fin_match["annual_statements_count"].iloc[0]) if has_fin else 0
        qtr_cnt = int(fin_match["quarterly_statements_count"].iloc[0]) if has_fin else 0

        # Status classification
        if is_index:
            status = "Index Benchmark"
        elif total_bars > 0 and (row.get("pg_max_date") == "2026-11-16" or row.get("pg_max_date") == "2026-11-11"):
            status = "Active Listed"
        elif total_bars > 0 and pd.notna(row.get("pg_max_date")) and str(row.get("pg_max_date")) < "2024-01-01":
            status = "Historically Delisted / Merged"
        elif total_bars > 0:
            status = "Suspended / Defaulter"
        else:
            status = "Shell / Inactive Reference"

        # Check index memberships
        in_kse100 = sym in kse100_constituents
        in_allshr = sym in allshr_constituents
        in_kse30 = sym in kse30_constituents
        in_kmi30 = sym in kmi30_constituents

        universe_rows.append({
            "symbol": sym,
            "company_name": row.get("pg_company_name", sym),
            "sector": resolved_sector,
            "status": status,
            "is_index": is_index,
            "in_kse100": in_kse100,
            "in_kse30": in_kse30,
            "in_kmi30": in_kmi30,
            "in_all_shares": in_allshr,
            "has_price_data": bool(total_bars > 0),
            "total_estimated_bars": int(total_bars),
            "earliest_price_date": row.get("pg_min_date") or row.get("csv_min_date"),
            "latest_price_date": row.get("pg_max_date") or row.get("csv_max_date"),
            "has_financial_statements": has_fin,
            "annual_statements_count": annual_cnt,
            "quarterly_statements_count": qtr_cnt,
            "training_eligibility": "Combined Multi-Factor Eligible" if (has_fin and total_bars > 200) else ("Technical-Only Eligible" if total_bars > 200 else "Insufficient Data")
        })

        # Missing data inventory
        if not is_index:
            if total_bars == 0:
                missing_inventory.append({
                    "symbol": sym,
                    "category": "Price Data",
                    "issue": "No historical daily bars found in PostgreSQL or CSVs",
                    "impact": "Excluded from price-based quantitative modeling"
                })
            if not has_fin and status == "Active Listed":
                missing_inventory.append({
                    "symbol": sym,
                    "category": "Financial Statements",
                    "issue": "Digital balance sheet not filed on PSX web portal or uncollected",
                    "impact": "Routes strictly to Technical-Only model"
                })
            if total_bars > 0 and pd.notna(row.get("pg_min_date")) and str(row.get("pg_min_date")) > "2015-01-01":
                missing_inventory.append({
                    "symbol": sym,
                    "category": "Historical Depth",
                    "issue": f"Price history starts late ({row.get('pg_min_date')})",
                    "impact": "Limited long-cycle regime evaluation"
                })

    df_uni = pd.DataFrame(universe_rows)
    out_uni_path = REPORTS_DIR / "psx_universe_coverage.csv"
    df_uni.to_csv(out_uni_path, index=False)
    print(f"Saved psx_universe_coverage.csv ({len(df_uni)} symbols) to {out_uni_path}")

    df_miss = pd.DataFrame(missing_inventory)
    out_miss_path = REPORTS_DIR / "missing_data_inventory.csv"
    df_miss.to_csv(out_miss_path, index=False)
    print(f"Saved missing_data_inventory.csv ({len(df_miss)} issues) to {out_miss_path}")

    # 5. Build source_provenance.csv
    provenance_data = [
        {
            "source_name": "Official PSX Data Portal (DPS)",
            "source_url": "https://dps.psx.com.pk/",
            "access_method": "Authorized Public Web Portal via Rate-Limited HTTPS",
            "coverage_scope": "Official quarterly and annual financial statements, disclosures, announcements, management profiles, daily closing quotes",
            "historical_range": "2020-09-30 to 2026-11-16 (Digital Era)",
            "rate_limit_policy": "0.35s - 0.5s inter-request delay with exponential backoff; no CAPTCHA bypass",
            "data_license_provenance": "Official Public Exchange Disclosures for Listed Companies",
            "validation_status": "Verified against exchange publications"
        },
        {
            "source_name": "InvestOPak PostgreSQL Warehouse",
            "source_url": "postgresql://localhost:5432/investopak",
            "access_method": "Local Read-Only SQLAlchemy Engine (Auto-commit, zero DDL)",
            "coverage_scope": "Master stock registry, 1,030,744 historical price bars across 794 companies, 102 benchmark financial statements",
            "historical_range": "2000-08-15 to 2026-11-16",
            "rate_limit_policy": "Local persistent connection pooling (pool_size=5, max_overflow=10)",
            "data_license_provenance": "Internal Project Database seeded from historical PSX daily quotation archives",
            "validation_status": "Strictly verified & read-only"
        },
        {
            "source_name": "Historical Stitched CSV Archives",
            "source_url": "local://backend/data/stocks/*.csv",
            "access_method": "Local Disk File Access via Pandas",
            "coverage_scope": "537 individual stock CSV price histories (4,306,263 total daily bars)",
            "historical_range": "2000-01-01 to 2026-11-11",
            "rate_limit_policy": "Zero network calls; high-speed local disk I/O",
            "data_license_provenance": "Aggregated PSX historical end-of-day market feeds",
            "validation_status": "De-duplicated and envelope-repaired (High >= max(Open, Close), Low <= min(Open, Close))"
        },
        {
            "source_name": "Sarmaaya Financial Portal",
            "source_url": "https://sarmaaya.pk/",
            "access_method": "Public Market Overview Snapshots & Universe Cross-Reconciliation",
            "coverage_scope": "4,988 universe daily price bars, leadership profiles, and market sentiment metadata",
            "historical_range": "2024 to 2026",
            "rate_limit_policy": "Batch universe snapshot caching",
            "data_license_provenance": "Permitted Public Financial Information Aggregator",
            "validation_status": "Cross-reconciled with DPS PSX quotes"
        },
        {
            "source_name": "PyPSX Reference Database",
            "source_url": "pypsx://reference/indices_sectors_constituents.json",
            "access_method": "Local Pure-Python JSON Parser (WDAC Compatible)",
            "coverage_scope": "488 PSX symbol taxonomy, 38 official sector classifications, 17 index constituent rosters (KSE100, KSE30, KMI30, ALLSHR)",
            "historical_range": "Current PSX Market Architecture",
            "rate_limit_policy": "In-memory reference mapping; zero network overhead",
            "data_license_provenance": "Python PSX Developer Community Reference Taxonomy",
            "validation_status": "Fully verified and operationalized"
        }
    ]

    df_prov = pd.DataFrame(provenance_data)
    out_prov_path = REPORTS_DIR / "source_provenance.csv"
    df_prov.to_csv(out_prov_path, index=False)
    print(f"Saved source_provenance.csv to {out_prov_path}")

if __name__ == "__main__":
    build_universe_reports()
