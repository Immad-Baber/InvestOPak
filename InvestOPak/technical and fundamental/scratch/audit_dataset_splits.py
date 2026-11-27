"""Audit training data fundamental features across train, val, and test splits."""
import pandas as pd
from pathlib import Path

parquet_path = Path("PSX-prototype-/InvestOPak/module 1 technical and fundamental/data/processed/combined_universe_dataset.parquet")
df = pd.read_parquet(parquet_path)

print(f"Total rows in dataset: {len(df)}")
print(f"Columns ({len(df.columns)}):", list(df.columns))

# Split dates
df["date_dt"] = pd.to_datetime(df["date"])
train_df = df[df["date_dt"] <= "2018-11-15"]
val_df = df[(df["date_dt"] > "2018-12-17") & (df["date_dt"] <= "2022-10-06")]
test_df = df[df["date_dt"] >= "2022-11-04"]

print(f"Train rows: {len(train_df)}, Val rows: {len(val_df)}, Test rows: {len(test_df)}")

# Check fundamental features in train vs val vs test
fund_cols = [c for c in df.columns if c.startswith("fund_")]
print(f"\nFundamental columns ({len(fund_cols)}):", fund_cols)

print("\n--- FUNDAMENTALS IN TRAIN (pre-2018) ---")
print("Non-zero percentage in Train:")
for c in fund_cols:
    non_zero = (train_df[c] != 0).mean() * 100
    print(f"  {c}: {non_zero:.2f}% non-zero")

print("\n--- FUNDAMENTALS IN TEST (2022-2026) ---")
print("Non-zero percentage in Test:")
for c in fund_cols:
    non_zero = (test_df[c] != 0).mean() * 100
    print(f"  {c}: {non_zero:.2f}% non-zero")
