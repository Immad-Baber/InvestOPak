import json
import logging
from pathlib import Path
import numpy as np
import pandas as pd
import xgboost as xgb
import sys

sys.path.insert(0, "PSX-prototype-/InvestOPak/module 1 technical and fundamental")
from config import settings
from models.model_registry import ModelRegistry
from evaluation.walk_forward import WalkForwardSplitter
from evaluation.backtesting import FinancialBacktester

# 1. Load Model Bundle v2
reg = ModelRegistry(settings.ARTIFACTS_DIR / "trained_models")
bundle_v2 = reg.load_bundle("combined_v2")
bundle_v1 = reg.load_bundle("combined_v1")

print("=== 1. Actual Training Features in v2 ===")
print(f"Feature count: {len(bundle_v2.feature_names)}")
print("Features:", bundle_v2.feature_names)

# 2. Load dataset and split
df = pd.read_parquet("PSX-prototype-/InvestOPak/module 1 technical and fundamental/data/processed/combined_universe_dataset.parquet")
splitter = WalkForwardSplitter(train_ratio=0.70, val_ratio=0.15, test_ratio=0.15, purge_window_days=20, embargo_days=20)
train_df, val_df, test_df, meta = splitter.split(df)

print("\n=== 2. Class Distributions ===")
for name, split_df in [("Train", train_df), ("Val", val_df), ("Test", test_df)]:
    vc = split_df["future_direction"].value_counts(normalize=True).to_dict()
    print(f"{name:5s} -> Bearish(0): {vc.get(0, 0)*100:.1f}%, Sideways(1): {vc.get(1, 0)*100:.1f}%, Bullish(2): {vc.get(2, 0)*100:.1f}%")

# 3. Model Predictions on Test
X_test_v2 = test_df[[c for c in bundle_v2.feature_names if c in test_df.columns]]
preds_v2 = bundle_v2.classifier.predict(X_test_v2)
probs_v2 = bundle_v2.classifier.predict_proba(X_test_v2)

X_test_v1 = test_df[[c for c in bundle_v1.feature_names if c in test_df.columns]]
preds_v1 = bundle_v1.classifier.predict(X_test_v1)

print("\n=== 3. Prediction Activity on Test (2022–2026) ===")
print("v1 test predictions:", pd.Series(preds_v1).value_counts().to_dict())
print("v2 test predictions:", pd.Series(preds_v2).value_counts().to_dict())

# 4. Backtest Comparison & Drawdown Breakdown
backtester = FinancialBacktester(transaction_cost_bps=25.0, slippage_bps=10.0)

sig_v1 = pd.Series((preds_v1 == 2).astype(int), index=test_df.index)
res_v1 = backtester.run_backtest(test_df, signals=sig_v1)

sig_v2 = pd.Series((preds_v2 == 2).astype(int), index=test_df.index)
res_v2 = backtester.run_backtest(test_df, signals=sig_v2)

print("\n=== 4. Backtest Performance Breakdown ===")
print(f"v1 Baseline -> Total Return: {res_v1.get('total_return_pct'):.2f}%, Sharpe: {res_v1.get('sharpe_ratio'):.2f}, Max Drawdown: {res_v1.get('max_drawdown_pct'):.2f}%, Trades: {res_v1.get('total_trades')}")
print(f"v2 Improved -> Total Return: {res_v2.get('total_return_pct'):.2f}%, Sharpe: {res_v2.get('sharpe_ratio'):.2f}, Max Drawdown: {res_v2.get('max_drawdown_pct'):.2f}%, Trades: {res_v2.get('total_trades')}")

# 5. Stock-by-Stock Performance for v2
print("\n=== 5. Stock-by-Stock Performance (v2) ===")
stock_results = {}
for ticker in test_df["ticker"].unique():
    t_mask = (test_df["ticker"] == ticker)
    sub_df = test_df[t_mask]
    sub_sig = sig_v2[t_mask]
    sub_res = backtester.run_backtest(sub_df, signals=sub_sig)
    
    sub_y = sub_df["future_direction"].astype(int).values
    sub_pred = preds_v2[t_mask.values]
    acc = np.mean(sub_y == sub_pred) * 100.0
    
    stock_results[ticker] = {
        "accuracy": round(acc, 2),
        "total_return": round(sub_res.get("total_return_pct", 0.0), 2),
        "sharpe": round(sub_res.get("sharpe_ratio", 0.0), 2),
        "max_drawdown": round(sub_res.get("max_drawdown_pct", 0.0), 2),
        "trades": sub_res.get("total_trades", 0)
    }
    print(f"  {ticker:6s} -> Acc: {acc:.2f}%, Return: {sub_res.get('total_return_pct', 0.0):.2f}%, Sharpe: {sub_res.get('sharpe_ratio', 0.0):.2f}, MDD: {sub_res.get('max_drawdown_pct', 0.0):.2f}%")

# Save detailed report
with open("PSX-prototype-/InvestOPak/module 1 technical and fundamental/reports/model_v2_verification.json", "w") as f:
    json.dump({
        "features": bundle_v2.feature_names,
        "class_distributions": {
            "train": train_df["future_direction"].value_counts(normalize=True).to_dict(),
            "val": val_df["future_direction"].value_counts(normalize=True).to_dict(),
            "test": test_df["future_direction"].value_counts(normalize=True).to_dict()
        },
        "v1_vs_v2_backtest": {
            "v1": res_v1,
            "v2": res_v2
        },
        "stock_breakdown": stock_results
    }, f, indent=2, default=str)
print("\nSaved reports/model_v2_verification.json")
