"""Evaluate in-sample and out-of-sample performance in the active fundamental era (2022-2026)."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error
import xgboost as xgb

parquet_path = Path("PSX-prototype-/InvestOPak/module 1 technical and fundamental/data/processed/combined_universe_dataset.parquet")
df = pd.read_parquet(parquet_path)

# Filter to the period where financial statements exist (October 2022 onwards)
fund_df = df[df["fund_has_data"] > 0].copy()
fund_df["date_dt"] = pd.to_datetime(fund_df["date"])
fund_df = fund_df.sort_values("date_dt").reset_index(drop=True)

print(f"Total rows with active fundamentals: {len(fund_df)}")
print(f"Date range: {fund_df['date'].min()} to {fund_df['date'].max()}")

# Chronological split within active fundamental era
# Train: Oct 2022 to Dec 2024 (70%)
# Val:   Jan 2025 to Jul 2025 (15%)
# Test:  Aug 2025 to Oct 2026 (15%)
n = len(fund_df)
train_end = int(n * 0.70)
val_end = int(n * 0.85)

train_f = fund_df.iloc[:train_end]
val_f = fund_df.iloc[train_end:val_end]
test_f = fund_df.iloc[val_end:]

print(f"Active Fund Splits: Train={len(train_f)} ({train_f['date'].min()} to {train_f['date'].max()}), Val={len(val_f)}, Test={len(test_f)} ({test_f['date'].min()} to {test_f['date'].max()})")

tech_cols = [c for c in fund_df.columns if c.startswith("tech_")]
fund_cols = [c for c in fund_df.columns if c.startswith("fund_")]
comb_cols = tech_cols + fund_cols

# 1. Tech only
clf_t = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
clf_t.fit(train_f[tech_cols], train_f["future_direction"])
acc_t = accuracy_score(test_f["future_direction"], clf_t.predict(test_f[tech_cols]))
f1_t = f1_score(test_f["future_direction"], clf_t.predict(test_f[tech_cols]), average="macro")

# 2. Fund only
clf_f = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
clf_f.fit(train_f[fund_cols], train_f["future_direction"])
acc_f = accuracy_score(test_f["future_direction"], clf_f.predict(test_f[fund_cols]))
f1_f = f1_score(test_f["future_direction"], clf_f.predict(test_f[fund_cols]), average="macro")

# 3. Combined
clf_c = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.03, random_state=42)
clf_c.fit(train_f[comb_cols], train_f["future_direction"])
acc_c = accuracy_score(test_f["future_direction"], clf_c.predict(test_f[comb_cols]))
f1_c = f1_score(test_f["future_direction"], clf_c.predict(test_f[comb_cols]), average="macro")

print(f"\n--- ACTIVE FUNDAMENTAL REGIME RESULTS (2022-2026 Walk-Forward) ---")
print(f"Technical Only:   Accuracy={acc_t*100:.2f}%, Macro F1={f1_t:.4f}")
print(f"Fundamental Only: Accuracy={acc_f*100:.2f}%, Macro F1={f1_f:.4f}")
print(f"Combined Model:   Accuracy={acc_c*100:.2f}%, Macro F1={f1_c:.4f}")
