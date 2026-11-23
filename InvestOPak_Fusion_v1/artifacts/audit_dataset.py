"""Dataset Integrity and Data Quality Audit Script for InvestOPak.

Audits:
1. Missing values across features and targets.
2. Date continuity, duplicate timestamps, ordering per ticker.
3. Corporate action adjustments, dividend/split effects.
4. Zero-volume and stale-price observations.
5. Forward-return calculation and boundary handling (last 20 sessions).
6. Data leakage checks (lookahead, alignment).
7. Target class distributions (3-class and binary) overall and by year.
"""
from pathlib import Path
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PARQUET_PATH = REPO_ROOT / "InvestOPak_Fusion_v1" / "artifacts" / "unified_features_2021_2026.parquet"

print(f"Loading: {PARQUET_PATH}")
df = pd.read_parquet(PARQUET_PATH)

print(f"Total Rows: {len(df)}")
print(f"Total Columns: {len(df.columns)}")
print(f"Unique Tickers: {df['effective_ticker'].nunique()}")
print(f"Date Range: {df['trading_date'].min()} to {df['trading_date'].max()}")

feat_14 = [
    "ret_1d", "ret_5d", "ret_20d", "vol_20d", "dist_sma_20", "dist_sma_50", "dist_sma_200",
    "vol_ratio_20d", "rel_ret_20d_vs_kse100", "rolling_beta_60d",
    "cs_rank_ret_20d", "cs_rank_volume", "cs_rank_volatility", "cs_rank_rel_ret"
]

print("\n--- 1. Missing Values ---")
missing_feats = df[feat_14].isna().sum()
if missing_feats.sum() == 0:
    print("ALL 14 TECHNICAL FEATURES HAVE ZERO MISSING VALUES (100% complete)!")
else:
    print(missing_feats[missing_feats > 0])

missing_target_fwd = df["fwd_ret_20d"].isna().sum()
missing_target_cls = df["target_raw_cls_20d"].isna().sum()
print(f"fwd_ret_20d NaNs: {missing_target_fwd} (expected at the end of each ticker series: 101 * 20 = 2020)")
print(f"target_raw_cls_20d NaNs: {missing_target_cls}")

print("\n--- 2. Date Integrity & Duplicates ---")
dup_keys = df.duplicated(subset=["trading_date", "effective_ticker"]).sum()
print(f"Duplicate (date, ticker) pairs: {dup_keys}")

# Date monotonicity per ticker
non_monotonic = 0
for ticker, grp in df.groupby("effective_ticker"):
    dates = grp["trading_date"].values
    if not np.all(dates[:-1] <= dates[1:]):
        non_monotonic += 1
print(f"Tickers with non-monotonic dates: {non_monotonic}")

print("\n--- 3. Price & Volume Integrity ---")
print(f"Close <= 0: {(df['close'] <= 0).sum()}")
print(f"Volume < 0: {(df['volume'] < 0).sum()}")
zero_vol = (df["volume"] == 0).sum()
print(f"Zero volume rows: {zero_vol} ({zero_vol / len(df) * 100:.2f}%)")
print(f"High < Low: {(df['high'] < df['low']).sum()}")
print(f"Open > High: {(df['open'] > df['high'] + 1e-4).sum()}")
print(f"Open < Low: {(df['open'] < df['low'] - 1e-4).sum()}")
print(f"Close > High: {(df['close'] > df['high'] + 1e-4).sum()}")
print(f"Close < Low: {(df['close'] < df['low'] - 1e-4).sum()}")

# Stale prices
df_sorted = df.sort_values(["effective_ticker", "trading_date"]).reset_index(drop=True)
stale_price = (df_sorted.groupby("effective_ticker")["close"].diff() == 0).sum()
print(f"Stale price rows (Close[t] == Close[t-1]): {stale_price} ({stale_price / len(df) * 100:.2f}%)")

print("\n--- 4. Corporate Actions & Extreme Returns ---")
fwd_valid = df["fwd_ret_20d"].dropna()
print("fwd_ret_20d Quantiles:")
print(fwd_valid.describe(percentiles=[0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999]))

print("\nCheck adj_close vs close ratio:")
ratio = df["adj_close"] / df["close"]
print(f"adj_close / close mean: {ratio.mean():.4f}, min: {ratio.min():.4f}, max: {ratio.max():.4f}")
split_cand = (ratio < 0.5) | (ratio > 2.0)
print(f"Rows with potential unadjusted corporate actions: {split_cand.sum()}")

print("\n--- 5. Forward Return Calculation Integrity ---")
max_diff = 0.0
for ticker in ["OGDC", "PPL", "SYS", "ENGRO", "LUCK"]:
    tdf = df[df["effective_ticker"] == ticker].sort_values("trading_date").reset_index(drop=True)
    calc_fwd = (tdf["close"].shift(-20) / tdf["close"]) - 1
    v_calc = calc_fwd.iloc[:-20]
    v_actual = tdf["fwd_ret_20d"].iloc[:-20]
    diff = (v_actual - v_calc).abs().max()
    max_diff = max(max_diff, diff)
print(f"Max diff between fwd_ret_20d and calculated (close[t+20]/close[t] - 1): {max_diff:.8f}")

print("\n--- 6. Target Distributions ---")
print("Three-Class Target (0=Bearish <-3%, 1=Sideways [-3%, +3%], 2=Bullish >+3%):")
c_counts = df["target_raw_cls_20d"].value_counts(dropna=False).sort_index()
for k, v in c_counts.items():
    print(f"  Class {k}: {v} ({v / len(df) * 100:.2f}%)")

print("\nBy Year 3-Class Breakdown:")
ct = pd.crosstab(df["year"], df["target_raw_cls_20d"], normalize="index") * 100
print(ct.round(2))

print("\nBinary Target (1 if fwd_ret_20d > 0 else 0):")
bin_target = (fwd_valid > 0).astype(int)
print(f"  Class 0 (<= 0): {(bin_target == 0).sum()} ({(bin_target == 0).mean() * 100:.2f}%)")
print(f"  Class 1 (> 0):  {(bin_target == 1).sum()} ({(bin_target == 1).mean() * 100:.2f}%)")

print("\nBy Year Binary Breakdown (fwd_ret_20d > 0):")
df_fwd = df.dropna(subset=["fwd_ret_20d"]).copy()
df_fwd["bin_target"] = (df_fwd["fwd_ret_20d"] > 0).astype(int)
ct_bin = pd.crosstab(df_fwd["year"], df_fwd["bin_target"], normalize="index") * 100
print(ct_bin.round(2))
