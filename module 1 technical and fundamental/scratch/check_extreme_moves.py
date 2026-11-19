from pathlib import Path
import pandas as pd
import numpy as np

p = Path("PSX-prototype-/InvestOPak/module 1 technical and fundamental")
df = pd.read_parquet(p / "data" / "processed" / "v3_verified_universe_dataset.parquet")
val_df = df[(df["date"] >= "2024-01-29") & (df["date"] <= "2025-06-30")].copy()

val_df = val_df.sort_values(["ticker", "date"]).reset_index(drop=True)
val_df["pct_change"] = val_df.groupby("ticker")["raw_close"].pct_change() * 100.0

extreme_tickers = val_df[val_df["pct_change"].abs() > 15.0]["ticker"].unique()
print("Total tickers in val:", val_df["ticker"].nunique())
print("Tickers with >15% single-day move in validation:", len(extreme_tickers))

extreme_100 = val_df[val_df["pct_change"].abs() > 100.0]["ticker"].unique()
print("Tickers with >100% single-day move:", len(extreme_100))
print("Tickers with >100% moves:", list(extreme_100)[:20])
