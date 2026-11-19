"""Scan universe for duplicate ticker series and symbol aliases."""
import pandas as pd
from pathlib import Path

module_root = Path("PSX-prototype-/InvestOPak/module 1 technical and fundamental")
prices_dir = module_root / "data" / "processed" / "prices"

dataset_path = module_root / "data" / "processed" / "v3_verified_universe_dataset.parquet"
df = pd.read_parquet(dataset_path)
val_mask = (df["date"] >= "2024-01-29") & (df["date"] <= "2025-06-30")
val_df = df[val_mask].copy()

tickers = val_df["ticker"].unique()
print(f"Total tickers in val: {len(tickers)}")

# Check pairwise identical closes on common dates
duplicates = []
checked = set()
for t1 in tickers:
    s1 = val_df[val_df["ticker"] == t1].set_index("date")["raw_close"]
    for t2 in tickers:
        if t1 >= t2 or (t1, t2) in checked:
            continue
        checked.add((t1, t2))
        s2 = val_df[val_df["ticker"] == t2].set_index("date")["raw_close"]
        common = s1.index.intersection(s2.index)
        if len(common) > 20:
            diff = (s1.loc[common] - s2.loc[common]).abs().max()
            if diff < 0.01:
                duplicates.append((t1, t2, len(common)))

print("\n--- DUPLICATE TICKERS WITH IDENTICAL PRICES ---")
for t1, t2, count in duplicates:
    print(f"Duplicate pair: {t1} <==> {t2} ({count} shared dates with identical prices)")
