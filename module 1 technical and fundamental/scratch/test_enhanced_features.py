"""Test enhanced technical and fundamental feature engineering."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error
import xgboost as xgb

parquet_path = Path("PSX-prototype-/InvestOPak/module 1 technical and fundamental/data/processed/combined_universe_dataset.parquet")
df = pd.read_parquet(parquet_path)

# Chronological sorting by ticker and date
df["date_dt"] = pd.to_datetime(df["date"])
df = df.sort_values(["ticker", "date_dt"]).reset_index(drop=True)

# 1. Compute new technical features per ticker
new_tech_dfs = []
for ticker, group in df.groupby("ticker", group_keys=False):
    g = group.copy()
    c = g["close"]
    v = g["volume"]
    ret_1d = g["tech_log_ret_1d"] if "tech_log_ret_1d" in g.columns else c.pct_change().fillna(0)

    # Moving averages & distances
    sma10 = c.rolling(10, min_periods=5).mean()
    sma100 = c.rolling(100, min_periods=20).mean()
    sma20 = g["tech_sma_20"]
    sma50 = g["tech_sma_50"]
    sma200 = g["tech_sma_200"]

    g["tech_dist_sma10_pct"] = ((c - sma10) / sma10 * 100).fillna(0)
    g["tech_dist_sma20_pct"] = ((c - sma20) / sma20 * 100).fillna(0)
    g["tech_dist_sma50_pct"] = ((c - sma50) / sma50 * 100).fillna(0)
    g["tech_dist_sma100_pct"] = ((c - sma100) / sma100 * 100).fillna(0)
    g["tech_dist_sma200_pct"] = ((c - sma200) / sma200 * 100).fillna(0)

    # MA slopes & Cross
    g["tech_sma20_slope_5d"] = ((sma20 / sma20.shift(5) - 1.0) * 100).fillna(0)
    g["tech_sma50_slope_5d"] = ((sma50 / sma50.shift(5) - 1.0) * 100).fillna(0)
    g["tech_sma50_over_sma200"] = ((sma50 / sma200 - 1.0) * 100).fillna(0)

    # Rate of Change (ROC)
    g["tech_roc_10"] = ((c / c.shift(10) - 1.0) * 100).fillna(0)
    g["tech_roc_20"] = ((c / c.shift(20) - 1.0) * 100).fillna(0)
    g["tech_roc_60"] = ((c / c.shift(60) - 1.0) * 100).fillna(0)

    # Downside volatility (semi-variance)
    neg_ret = ret_1d.clip(upper=0)
    g["tech_downside_vol_20d"] = (neg_ret.rolling(20, min_periods=5).std() * np.sqrt(252) * 100).fillna(0)

    # Liquidity & zero volume
    g["tech_zero_volume_ratio_20d"] = ((v == 0).astype(float).rolling(20, min_periods=5).mean()).fillna(0)
    turnover_m = (c * v) / 1e6
    amihud = (ret_1d.abs() / (turnover_m + 1.0)).rolling(20, min_periods=5).mean()
    g["tech_amihud_illiquidity_20d"] = amihud.clip(upper=10.0).fillna(0)

    # Enhanced fundamental ratios
    pe = g["fund_pe_ratio"].replace(0, np.nan)
    pb = g["fund_pb_ratio"].replace(0, np.nan)
    g["fund_earnings_yield"] = (100.0 / pe).clip(-50.0, 50.0).fillna(0)
    g["fund_book_to_market"] = (1.0 / pb).clip(0, 10.0).fillna(0)

    new_tech_dfs.append(g)

df_enhanced = pd.concat(new_tech_dfs, ignore_index=True)
df_enhanced = df_enhanced.sort_values(["date_dt", "ticker"]).reset_index(drop=True)

# Splits
train_df = df_enhanced[df_enhanced["date"] <= "2018-11-15"].copy()
val_df = df_enhanced[(df_enhanced["date"] > "2018-12-17") & (df_enhanced["date"] <= "2022-10-06")].copy()
test_df = df_enhanced[df_enhanced["date"] >= "2022-11-04"].copy()

# Feature lists
feature_cols = [c for c in df_enhanced.columns if c.startswith("tech_") or c.startswith("fund_")]
print(f"Total Enhanced Features: {len(feature_cols)}")

y_train_cls = train_df["future_direction"].values
y_val_cls = val_df["future_direction"].values
sw_train = compute_sample_weight("balanced", y_train_cls)

clf = xgb.XGBClassifier(
    n_estimators=180,
    max_depth=4,
    learning_rate=0.03,
    subsample=0.85,
    colsample_bytree=0.80,
    min_child_weight=4,
    reg_alpha=0.2,
    reg_lambda=1.5,
    random_state=42
)
clf.fit(train_df[feature_cols], y_train_cls, sample_weight=sw_train)
p_val = clf.predict(val_df[feature_cols])

print("\n--- ENHANCED FEATURES + BALANCED XGBOOST ON VALIDATION SET ---")
print(f"Validation Accuracy:     {accuracy_score(y_val_cls, p_val):.4f}")
print(f"Validation Balanced Acc: {balanced_accuracy_score(y_val_cls, p_val):.4f}")
print(f"Validation Macro F1:     {f1_score(y_val_cls, p_val, average='macro'):.4f}")

# Check regressor
y_train_reg = train_df["future_20_day_return_pct"].values
y_val_reg = val_df["future_20_day_return_pct"].values

reg = xgb.XGBRegressor(
    n_estimators=180,
    max_depth=3,
    learning_rate=0.03,
    subsample=0.80,
    colsample_bytree=0.80,
    min_child_weight=5,
    reg_alpha=0.5,
    reg_lambda=2.0,
    random_state=42
)
reg.fit(train_df[feature_cols], y_train_reg)
p_reg_val = reg.predict(val_df[feature_cols])

mae_val = mean_absolute_error(y_val_reg, p_reg_val)
hit_val = np.mean(np.sign(y_val_reg) == np.sign(p_reg_val)) * 100.0

print(f"Validation MAE:          {mae_val:.4f}%")
print(f"Validation Hit Rate:     {hit_val:.2f}%")
