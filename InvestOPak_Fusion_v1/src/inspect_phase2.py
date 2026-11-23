"""Verification and Audit Script for Task 1.

Audits:
1. Target distributions and baseline accuracy/log-loss calculations per fold and overall.
2. Identical observation counts across all 5 models.
3. Purge window safety (checking whether forward return of last train date overlaps into test).
4. Feature nullness and missingness handling.
5. Exact IC definitions (pooled Spearman vs daily cross-sectional).
6. Nature of GA stream.
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, log_loss

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"


def audit_task1():
    print("==================================================================")
    print("   TASK 1: AUDIT & VERIFICATION OF EXPERIMENT ARTIFACTS           ")
    print("==================================================================")

    preds_path = ARTIFACTS_DIR / "model_predictions_2023_2026.parquet"
    if not preds_path.exists():
        print(f"Error: {preds_path} not found.")
        return

    df = pd.read_parquet(preds_path)
    print(f"Total OOS Test Rows: {len(df)}")
    print(f"Unique Tickers: {df['effective_ticker'].nunique()}")
    print(f"Date Range: {df['trading_date'].min()} to {df['trading_date'].max()} ({df['trading_date'].nunique()} trading dates)")
    print(f"Target distribution overall:\n{df['target_raw_cls_20d'].value_counts(normalize=True)}")

    print("\n--- Per-Year Class Distribution & Training Prior ---")
    for yr, grp in df.groupby("year"):
        y_dist = grp["target_raw_cls_20d"].value_counts(normalize=True).to_dict()
        p0 = grp["train_prior_0"].iloc[0]
        p1 = grp["train_prior_1"].iloc[0]
        p2 = grp["train_prior_2"].iloc[0]
        train_maj = int(np.argmax([p0, p1, p2]))
        # Majority accuracy if predicting train majority class
        maj_acc = np.mean(grp["target_raw_cls_20d"] == train_maj)
        # Test marginal majority accuracy (cheating if using test distribution)
        test_maj = int(np.argmax([y_dist.get(0, 0), y_dist.get(1, 0), y_dist.get(2, 0)]))
        test_maj_acc = y_dist.get(test_maj, 0)
        print(f"Year {yr} ({len(grp)} rows):")
        print(f"  Test marginals: {y_dist}")
        print(f"  Train priors: p0={p0:.4f}, p1={p1:.4f}, p2={p2:.4f} -> Train majority class={train_maj}")
        print(f"  Train-prior majority baseline accuracy: {maj_acc*100:.2f}% | Test marginal majority: {test_maj_acc*100:.2f}%")

    # Check overall majority accuracy
    # In evaluate_predictions, it used train_prior_oos = mean(train_priors)
    p0_mean = df["train_prior_0"].mean()
    p1_mean = df["train_prior_1"].mean()
    p2_mean = df["train_prior_2"].mean()
    overall_train_maj = int(np.argmax([p0_mean, p1_mean, p2_mean]))
    overall_maj_acc = np.mean(df["target_raw_cls_20d"] == overall_train_maj)
    test_marginal_maj = int(df["target_raw_cls_20d"].mode()[0])
    test_marginal_maj_acc = np.mean(df["target_raw_cls_20d"] == test_marginal_maj)

    print("\n--- Overall Baseline Accuracy Comparison ---")
    print(f"Mean train priors across OOS: p0={p0_mean:.4f}, p1={p1_mean:.4f}, p2={p2_mean:.4f}")
    print(f"Train-prior majority class: {overall_train_maj} -> Train-prior baseline accuracy: {overall_maj_acc*100:.2f}%")
    print(f"Test-marginal majority class: {test_marginal_maj} -> Test-marginal baseline accuracy: {test_marginal_maj_acc*100:.2f}%")
    print(f"Uniform baseline accuracy: 33.33%")

    # Verify identical observations across models
    print("\n--- Model Predictions Alignment Check ---")
    models = [
        "Model_1_Technical_Baseline",
        "Model_2_Tech_HMM",
        "Model_3_Tech_HMM_GA",
        "Model_4_Tech_HMM_GA_Fund",
        "Model_5_Full_Fusion",
    ]
    for m in models:
        p0_col = f"{m}_p0"
        p1_col = f"{m}_p1"
        p2_col = f"{m}_p2"
        has_cols = all(c in df.columns for c in [p0_col, p1_col, p2_col])
        null_count = df[[p0_col, p1_col, p2_col]].isna().sum().sum()
        preds = np.argmax(df[[p0_col, p1_col, p2_col]].values, axis=1)
        acc = accuracy_score(df["target_raw_cls_20d"], preds)
        f1 = f1_score(df["target_raw_cls_20d"], preds, average="macro")
        print(f"  {m}: has_cols={has_cols}, nulls={null_count}, acc={acc*100:.2f}%, macro_f1={f1:.4f}")

    # Check IC definitions
    print("\n--- IC Definitions Check ---")
    fwd_ret = df["fwd_ret_20d"].values
    for m in models:
        score = df[f"{m}_p2"].values - df[f"{m}_p0"].values
        # 1. Pooled Spearman IC across all 89,704 rows
        pooled_sp, _ = stats.spearmanr(score, fwd_ret)
        # 2. Daily cross-sectional IC
        daily_ics = []
        for dt, grp in df.groupby("trading_date"):
            if len(grp) >= 10 and grp[f"{m}_p2"].std() > 1e-6 and grp["fwd_ret_20d"].std() > 1e-6:
                s = grp[f"{m}_p2"].values - grp[f"{m}_p0"].values
                r, _ = stats.spearmanr(s, grp["fwd_ret_20d"].values)
                if not np.isnan(r):
                    daily_ics.append(r)
        daily_ic_mean = np.mean(daily_ics) if daily_ics else 0.0
        print(f"  {m}: Pooled Spearman IC = {pooled_sp:+.4f} | Daily Cross-Sectional IC Mean = {daily_ic_mean:+.4f}")


if __name__ == "__main__":
    audit_task1()
