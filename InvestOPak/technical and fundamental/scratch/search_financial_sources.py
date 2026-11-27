"""Check all sources of financial statements in repo and database."""
import os
import json
import pandas as pd
from pathlib import Path
from sqlalchemy import create_engine, text

# Check quant tables in DB
DB_URL = "postgresql+psycopg2://postgres:Invest%26Pak_db.@localhost:5432/investopak"
engine = create_engine(DB_URL)

with engine.connect() as conn:
    print("--- Checking quant schema tables ---")
    for t in ["dataset_versions", "feature_sets", "strategy_configs"]:
        try:
            cnt = conn.execute(text(f"SELECT count(*) FROM quant.{t}")).scalar()
            print(f"quant.{t}: {cnt} rows")
        except Exception as e:
            print(f"quant.{t}: {e}")

# Check backend/data/
backend_data = Path("PSX-prototype-/InvestOPak/backend/data")
print("\n--- Files in backend/data ---")
if backend_data.exists():
    for p in backend_data.iterdir():
        print(f"  {p.name} ({p.stat().st_size} bytes)")

# Check if any CSV files have financial data
for f in ["fundamental_metrics.csv", "financial_statements.csv", "balance_sheets.csv", "income_statements.csv"]:
    matches = list(Path("PSX-prototype-").glob(f"**/{f}"))
    if matches:
        print(f"Found {f}:", matches)
