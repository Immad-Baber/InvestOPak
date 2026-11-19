"""Feature selection and importance study on Train/Val splits."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error
import xgboost as xgb

parquet_path = Path("PSX-prototype-/InvestOPak/module 1 technical and fundamental/data/processed/combined_universe_dataset.parquet")
df = pd.read_parquet(parquet_path)

train_df = df[df["date"] <= "2018-11-15"].copy()
val_df = df[(df["date"] > "2018-12-17") & (df["date"] <= "2022-10-06")].copy()
test_df = df[df["date"] >= "2022-11-04"].copy()

# Base features
all_features = [c for c in df.columns if c.startswith("tech_") or c.startswith("fund_")]

clf = xgb.XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.03, subsample=0.85, colsample_bytree=0.85, random_state=42)
clf.fit(train_df[all_features], train_df["future_direction"])

# Get feature importance
importances = pd.Series(clf.feature_importances_, index=all_features).sort_values(ascending=False)
print("--- TOP 20 FEATURE IMPORTANCES ---")
print(importances.head(20))

print("\n--- BOTTOM 10 FEATURE IMPORTANCES ---")
print(importances.tail(10))

# Evaluate pruning bottom features
top_25_features = importances.head(25).index.tolist()

clf_pruned = xgb.XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.03, subsample=0.85, colsample_bytree=0.85, random_state=42)
clf_pruned.fit(train_df[top_25_features], train_df["future_direction"])

p_val_all = clf.predict(val_df[all_features])
p_val_pruned = clf_pruned.predict(val_df[top_25_features])

p_test_all = clf.predict(test_df[all_features])
p_test_pruned = clf_pruned.predict(test_df[top_25_features])

print(f"\nVal Acc (All {len(all_features)}): {accuracy_score(val_df['future_direction'], p_val_all):.4f} | Pruned ({len(top_25_features)}): {accuracy_score(val_df['future_direction'], p_val_pruned):.4f}")
print(f"Test Acc (All {len(all_features)}): {accuracy_score(test_df['future_direction'], p_test_all):.4f} | Pruned ({len(top_25_features)}): {accuracy_score(test_df['future_direction'], p_test_pruned):.4f}")
print(f"Test Bal Acc (All): {balanced_accuracy_score(test_df['future_direction'], p_test_all):.4f} | Pruned: {balanced_accuracy_score(test_df['future_direction'], p_test_pruned):.4f}")
print(f"Test Macro F1 (All): {f1_score(test_df['future_direction'], p_test_all, average='macro'):.4f} | Pruned: {f1_score(test_df['future_direction'], p_test_pruned, average='macro'):.4f}")

# Regressor evaluation with top features
reg = xgb.XGBRegressor(n_estimators=150, max_depth=3, learning_rate=0.03, subsample=0.85, colsample_bytree=0.85, min_child_weight=5, reg_alpha=0.5, reg_lambda=2.0, random_state=42)
reg.fit(train_df[top_25_features], train_df["future_20_day_return_pct"])

p_reg_test = reg.predict(test_df[top_25_features])
mae_test = mean_absolute_error(test_df["future_20_day_return_pct"], p_reg_test)
hit_test = np.mean(np.sign(test_df["future_20_day_return_pct"]) == np.sign(p_reg_test)) * 100.0

print(f"\nTest Regressor MAE: {mae_test:.4f}% | Hit Rate: {hit_test:.2f}%")
