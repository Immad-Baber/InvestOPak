from pathlib import Path
import sys
import json
import pandas as pd

sys.path.insert(0, "PSX-prototype-/InvestOPak/module 1 technical and fundamental")
from features.combined_dataset import build_universe_dataset

pilot = [
    "OGDC", "PPL", "POL", "ENGRO", "FFC", "HUBC", "LUCK", "DGKC",
    "MCB", "UBL", "HBL", "SYS", "TRG", "PSO", "ATRL", "SEARL",
    "AGP", "EFERT", "CHCC", "DOL"
]

print(f"Building expanded dataset for {len(pilot)} stocks...")
df_expanded, meta = build_universe_dataset(tickers=pilot, save_cache=False)
print("Expanded dataset shape:", df_expanded.shape)

# Tickers with usable fundamentals
usable_tickers = []
for sym in pilot:
    sub = df_expanded[df_expanded["ticker"] == sym]
    if not sub.empty and (sub["fund_has_data"] == 1).any():
        usable_tickers.append(sym)

print(f"Number of companies with usable financial statements: {len(usable_tickers)} / {len(pilot)}")
print("Usable companies:", usable_tickers)

# Counts
real_fund_bars = int((df_expanded["fund_has_data"] == 1).sum())
missing_fund_bars = int((df_expanded["fund_has_data"] == 0).sum())
total_bars = len(df_expanded)

print(f"Total observations: {total_bars}")
print(f"Observations with real fundamentals: {real_fund_bars} ({real_fund_bars/total_bars*100:.2f}%)")
print(f"Observations with missing fundamentals: {missing_fund_bars} ({missing_fund_bars/total_bars*100:.2f}%)")

# Date coverage
df_funds = df_expanded[df_expanded["fund_has_data"] == 1]
min_fund_date = str(df_funds["date"].min().date()) if not df_funds.empty else "None"
max_fund_date = str(df_funds["date"].max().date()) if not df_funds.empty else "None"
print(f"Fundamental statement date coverage: {min_fund_date} to {max_fund_date}")

# Training observations (2000 to 2018-12-17)
train_mask = (df_expanded["date"] < "2018-12-17")
train_df = df_expanded[train_mask]
train_real_funds = int((train_df["fund_has_data"] == 1).sum())
train_missing_funds = int((train_df["fund_has_data"] == 0).sum())
print(f"Training split total rows: {len(train_df)}")
print(f"Training observations with real fundamentals: {train_real_funds}")
print(f"Training observations with missing fundamentals: {train_missing_funds}")

# Save metrics to reports
report = {
    "total_pilot_stocks": len(pilot),
    "usable_stocks_count": len(usable_tickers),
    "usable_stocks": usable_tickers,
    "total_observations": total_bars,
    "real_fundamental_observations": real_fund_bars,
    "missing_fundamental_observations": missing_fund_bars,
    "real_fundamental_pct": round(real_fund_bars / total_bars * 100, 2),
    "date_coverage": {"start": min_fund_date, "end": max_fund_date},
    "training_rows": len(train_df),
    "training_real_fundamentals": train_real_funds,
    "training_missing_fundamentals": train_missing_funds,
    "pipeline_uses_dps_data": True
}

with open("PSX-prototype-/InvestOPak/module 1 technical and fundamental/reports/data_integration_audit.json", "w") as f:
    json.dump(report, f, indent=2)
print("Saved reports/data_integration_audit.json")
