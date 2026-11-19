import pandas as pd
import json
from pathlib import Path

parquet_path = Path("PSX-prototype-/InvestOPak/module 1 technical and fundamental/data/processed/combined_universe_dataset.parquet")
df = pd.read_parquet(parquet_path)

print(f"Total rows in combined_universe_dataset: {len(df)}")
print("Columns:", list(df.columns))

if "ticker" in df.columns:
    tickers = df["ticker"].unique()
elif "symbol" in df.columns:
    tickers = df["symbol"].unique()
else:
    tickers = ["Unknown"]
print(f"Tickers in dataset: {tickers}")

# Check fund_has_data distribution
if "fund_has_data" in df.columns:
    has_data_counts = df["fund_has_data"].value_counts()
    print("fund_has_data value counts:\n", has_data_counts)
    
    # Check by date
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
        has_data_df = df[df["fund_has_data"] == 1]
        print(f"Real fundamental observations: {len(has_data_df)}")
        if not has_data_df.empty:
            print(f"Earliest fundamental date: {has_data_df['date'].min()}")
            print(f"Latest fundamental date: {has_data_df['date'].max()}")
            print("Real fundamentals by ticker:")
            print(has_data_df["ticker"].value_counts() if "ticker" in has_data_df.columns else "No ticker col")
        
        missing_df = df[df["fund_has_data"] == 0]
        print(f"Missing fundamentals observations: {len(missing_df)}")

# Check training split (2000 to 2018)
train_mask = (df["date"] < "2018-12-17")
train_df = df[train_mask]
print(f"Training split rows: {len(train_df)}")
print(f"Training rows with real fundamentals: {(train_df['fund_has_data'] == 1).sum()}")
print(f"Training rows with missing fundamentals: {(train_df['fund_has_data'] == 0).sum()}")
