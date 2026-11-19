"""Evaluate and compare target labeling schemes on Train and Validation data."""
import numpy as np
import pandas as pd
from pathlib import Path

parquet_path = Path("PSX-prototype-/InvestOPak/module 1 technical and fundamental/data/processed/combined_universe_dataset.parquet")
df = pd.read_parquet(parquet_path)

# Only evaluate on Train and Validation data (before 2022-10-06)
train_val = df[df["date"] <= "2022-10-06"].copy()
print(f"Train + Val samples: {len(train_val)}")

ret_20d = train_val["future_20_day_return_pct"].values

# 1. Existing (+/- 3%)
c_exist = np.where(ret_20d > 3.0, 2, np.where(ret_20d < -3.0, 0, 1))

# 2. Fixed +/- 4%
c_4pct = np.where(ret_20d > 4.0, 2, np.where(ret_20d < -4.0, 0, 1))

# 3. Fixed +/- 5%
c_5pct = np.where(ret_20d > 5.0, 2, np.where(ret_20d < -5.0, 0, 1))

# 4. Volatility-adjusted (0.75 * 20D historical volatility)
vol_20d = train_val["tech_hist_vol_20d"].values
threshold = np.clip(vol_20d * 0.15, 3.0, 8.0) # 20D vol scaled to 20-day horizon
c_vol = np.where(ret_20d > threshold, 2, np.where(ret_20d < -threshold, 0, 1))

# 5. Cost-aware threshold (accounts for 35 bps roundtrip cost + 3.0% hurdle)
hurdle_up = 3.35
hurdle_dn = -3.35
c_cost = np.where(ret_20d > hurdle_up, 2, np.where(ret_20d < hurdle_dn, 0, 1))

results = {}
for name, arr in [
    ("Existing (+/- 3%)", c_exist),
    ("Fixed (+/- 4%)", c_4pct),
    ("Fixed (+/- 5%)", c_5pct),
    ("Volatility-Adjusted", c_vol),
    ("Cost-Aware (+/- 3.35%)", c_cost)
]:
    counts = pd.Series(arr).value_counts().sort_index()
    pcts = (counts / len(arr) * 100).to_dict()
    # Shannon entropy (measure of class balance, max is log2(3) = 1.585)
    probs = (counts / len(arr)).values
    entropy = -np.sum(probs * np.log2(probs))
    results[name] = {
        "bearish_pct": round(pcts.get(0, 0), 2),
        "sideways_pct": round(pcts.get(1, 0), 2),
        "bullish_pct": round(pcts.get(2, 0), 2),
        "entropy": round(entropy, 4)
    }

print("\n--- TARGET LABELING SCHEME COMPARISON (Train + Val) ---")
for k, v in results.items():
    print(f"{k}: Bearish={v['bearish_pct']}%, Sideways={v['sideways_pct']}%, Bullish={v['bullish_pct']}%, Entropy={v['entropy']}")
