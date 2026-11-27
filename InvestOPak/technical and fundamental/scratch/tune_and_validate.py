"""Experiment and tune improved models strictly on Train and Validation sets."""
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, mean_absolute_error
import xgboost as xgb

parquet_path = Path("PSX-prototype-/InvestOPak/module 1 technical and fundamental/data/processed/combined_universe_dataset.parquet")
df = pd.read_parquet(parquet_path)

# Chronological split matching baseline
train_df = df[df["date"] <= "2018-11-15"].copy()
val_df = df[(df["date"] > "2018-12-17") & (df["date"] <= "2022-10-06")].copy()
test_df = df[df["date"] >= "2022-11-04"].copy()

print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

# Existing feature sets
tech_cols = [c for c in df.columns if c.startswith("tech_")]
fund_cols = [c for c in df.columns if c.startswith("fund_")]
all_cols = tech_cols + fund_cols

print(f"Tech cols: {len(tech_cols)}, Fund cols: {len(fund_cols)}, Total: {len(all_cols)}")

# Target
y_train_cls = train_df["future_direction"].values
y_val_cls = val_df["future_direction"].values
y_train_reg = train_df["future_20_day_return_pct"].values
y_val_reg = val_df["future_20_day_return_pct"].values

# Baseline unweighted XGBoost on Val
clf_base = xgb.XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42)
clf_base.fit(train_df[all_cols], y_train_cls)
p_val_base = clf_base.predict(val_df[all_cols])
print("\n--- BASELINE MODEL ON VALIDATION SET ---")
print(f"Accuracy: {accuracy_score(y_val_cls, p_val_base):.4f}")
print(f"Balanced Acc: {balanced_accuracy_score(y_val_cls, p_val_base):.4f}")
print(f"Macro F1: {f1_score(y_val_cls, p_val_base, average='macro'):.4f}")

# Weighted + Tuned XGBoost on Val
sw_train = compute_sample_weight("balanced", y_train_cls)

clf_tuned = xgb.XGBClassifier(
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
clf_tuned.fit(train_df[all_cols], y_train_cls, sample_weight=sw_train)
p_val_tuned = clf_tuned.predict(val_df[all_cols])

print("\n--- BALANCED & TUNED MODEL ON VALIDATION SET ---")
print(f"Accuracy: {accuracy_score(y_val_cls, p_val_tuned):.4f}")
print(f"Balanced Acc: {balanced_accuracy_score(y_val_cls, p_val_tuned):.4f}")
print(f"Macro F1: {f1_score(y_val_cls, p_val_tuned, average='macro'):.4f}")

# Regressor tuning
reg_base = xgb.XGBRegressor(n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42)
reg_base.fit(train_df[all_cols], y_train_reg)
p_reg_val_base = reg_base.predict(val_df[all_cols])
mae_base = mean_absolute_error(y_val_reg, p_reg_val_base)
hit_base = np.mean(np.sign(y_val_reg) == np.sign(p_reg_val_base)) * 100.0

reg_tuned = xgb.XGBRegressor(
    n_estimators=180,
    max_depth=3, # shallower depth reduces regression overfitting on noisy 20-day returns
    learning_rate=0.03,
    subsample=0.80,
    colsample_bytree=0.80,
    min_child_weight=5,
    reg_alpha=0.5,
    reg_lambda=2.0,
    random_state=42
)
reg_tuned.fit(train_df[all_cols], y_train_reg)
p_reg_val_tuned = reg_tuned.predict(val_df[all_cols])
mae_tuned = mean_absolute_error(y_val_reg, p_reg_val_tuned)
hit_tuned = np.mean(np.sign(y_val_reg) == np.sign(p_reg_val_tuned)) * 100.0

print("\n--- REGRESSOR ON VALIDATION SET ---")
print(f"Baseline Regressor: MAE={mae_base:.4f}%, Directional Hit={hit_base:.2f}%")
print(f"Tuned Regressor:    MAE={mae_tuned:.4f}%, Directional Hit={hit_tuned:.2f}%")
