"""Small Reproducible Benchmark (Verification Test on Fold 2025)."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import pandas as pd
from tree_benchmark_v1.src.models import FEATURE_NAMES, get_three_class_models, get_binary_models
from tree_benchmark_v1.src.metrics import evaluate_three_class_predictions, evaluate_binary_predictions
PARQUET_PATH = REPO_ROOT / "InvestOPak_Fusion_v1" / "artifacts" / "unified_features_2021_2026.parquet"

print("--- Running Small Reproducible Benchmark on Fold 2025 ---")
df = pd.read_parquet(PARQUET_PATH)

train_df = df[(df["year"] <= 2024) & (df["trading_date"] <= "2024-12-05")].copy()
test_df = df[df["year"] == 2025].copy().sort_values("trading_date").reset_index(drop=True)

X_tr = train_df[FEATURE_NAMES].values
y_tr = train_df["target_raw_cls_20d"].values
X_te = test_df[FEATURE_NAMES].values
y_te = test_df["target_raw_cls_20d"].values

train_counts = np.bincount(y_tr, minlength=3)
train_prior = train_counts / train_counts.sum()

fwd_ret = test_df["fwd_ret_20d"].values
dates = test_df["trading_date"].values

print(f"Train samples: {len(X_tr)}, Test samples: {len(X_te)}")

# 1. 3-Class Check
print("\n[3-Class Verification]")
models_3cls = get_three_class_models(seed=42)
for name, clf in models_3cls.items():
    clf.fit(X_tr, y_tr)
    probs = clf.predict_proba(X_te)
    m = evaluate_three_class_predictions(y_te, probs, fwd_ret, dates, train_prior)
    print(f"  {name:20s} Acc: {m['accuracy']*100:.2f}% | LogLoss: {m['log_loss']:.4f} | Rank IC: {m['spearman_rank_ic']:+.4f}")

# 2. Binary Check
print("\n[Binary Verification]")
y_tr_bin = (train_df["fwd_ret_20d"].values > 0).astype(int)
y_te_bin = (test_df["fwd_ret_20d"].values > 0).astype(int)
models_bin = get_binary_models(seed=42)
for name, clf in models_bin.items():
    clf.fit(X_tr, y_tr_bin)
    probs = clf.predict_proba(X_te)[:, 1]
    m = evaluate_binary_predictions(y_te_bin, probs, fwd_ret, dates, float(y_tr_bin.mean()))
    print(f"  {name:20s} Acc: {m['accuracy']*100:.2f}% | ROC-AUC: {m['roc_auc'] or 0.0:.4f} | LogLoss: {m['log_loss']:.4f}")

print("\nSmall reproducible benchmark completed successfully!")
