"""Task 4: Leakage-Free Out-of-Fold Stacking Ensemble.

Implements:
1. Chronological expanding purged K-Fold cross-validation inside each training fold.
2. Generating strictly out-of-fold predictions for base models (XGBoost, RandomForest, ExtraTrees, HistGB).
3. Meta-classifier (LogisticRegression with L2 regularization) trained purely on OOF base predictions.
4. Base models retrained on full train fold to predict on unseen test year.
5. Meta-classifier generates final stacked predictions on the held-out test year.
6. Evaluates both 3-class and binary stacked ensembles.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tree_benchmark_v1.src.metrics import (
    evaluate_binary_predictions,
    evaluate_three_class_predictions,
    paired_date_block_bootstrap,
)
from tree_benchmark_v1.src.models import (
    FEATURE_NAMES,
    get_binary_models,
    get_three_class_models,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("benchmark.stacking")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PARQUET_PATH = REPO_ROOT / "InvestOPak_Fusion_v1" / "artifacts" / "unified_features_2021_2026.parquet"
ARTIFACTS_DIR = REPO_ROOT / "tree_benchmark_v1" / "artifacts"


def get_oof_predictions(
    train_df: pd.DataFrame,
    feature_names: List[str],
    target_col: str,
    is_binary: bool = False,
    n_splits: int = 3,
    purge_sessions: int = 20,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Generate strictly out-of-fold base model predictions on train_df using purged expanding folds."""
    unique_dates = np.array(sorted(train_df["trading_date"].unique()))
    n_dates = len(unique_dates)

    # Minimum dates for initial training split (at least 120 dates)
    split_points = np.linspace(min(120, n_dates // 2), n_dates, n_splits + 1, dtype=int)

    oof_preds_list = []
    oof_y_list = []
    oof_dates_list = []

    model_factory = get_binary_models if is_binary else get_three_class_models

    for i in range(n_splits):
        train_end_idx = split_points[i]
        val_start_idx = split_points[i]
        val_end_idx = split_points[i + 1]

        # Purge: end of sub-train is purged by purge_sessions before val_start
        sub_purge_cutoff_idx = max(0, train_end_idx - purge_sessions)
        sub_train_dates = unique_dates[:sub_purge_cutoff_idx]
        val_dates = unique_dates[val_start_idx:val_end_idx]

        sub_train = train_df[train_df["trading_date"].isin(sub_train_dates)]
        val = train_df[train_df["trading_date"].isin(val_dates)]

        if len(sub_train) < 500 or len(val) == 0:
            continue

        X_tr = sub_train[feature_names].values
        y_tr = sub_train[target_col].values
        X_val = val[feature_names].values
        y_val = val[target_col].values

        base_models = model_factory(seed=42 + i)
        val_preds_for_split = []

        for name, clf in base_models.items():
            clf.fit(X_tr, y_tr)
            if is_binary:
                p = clf.predict_proba(X_val)[:, 1:2]  # (N, 1)
            else:
                p = clf.predict_proba(X_val)  # (N, 3)
            val_preds_for_split.append(p)

        val_features_meta = np.hstack(val_preds_for_split)
        oof_preds_list.append(val_features_meta)
        oof_y_list.append(y_val)
        oof_dates_list.append(val["trading_date"].values)

    if not oof_preds_list:
        raise ValueError("Not enough dates to generate OOF splits.")

    X_meta = np.vstack(oof_preds_list)
    y_meta = np.concatenate(oof_y_list)
    dates_meta = np.concatenate(oof_dates_list)

    return X_meta, y_meta, dates_meta


def run_stacking_investigation() -> Dict[str, Any]:
    logger.info("==================================================================")
    logger.info("      STARTING TASK 4: LEAKAGE-FREE STACKING ENSEMBLE BENCHMARK   ")
    logger.info("==================================================================")

    df = pd.read_parquet(PARQUET_PATH)
    unique_dates = np.array(sorted(df["trading_date"].unique()))

    test_years = [2023, 2024, 2025, 2026]
    purge_sessions = 20

    # 1. Three-Class Stacking
    logger.info("--- 1. Evaluating Three-Class Stacking Ensemble ---")
    stacked_3cls_preds = []
    stacked_3cls_meta = []
    yearly_3cls_results = {}

    for yr in test_years:
        logger.info("Fold %d: Generating 3-class OOF training predictions...", yr)
        test_mask = df["year"] == yr
        test_df = df[test_mask].copy().sort_values("trading_date").reset_index(drop=True)

        first_test_date = test_df["trading_date"].min()
        test_date_idx = np.where(unique_dates == first_test_date)[0][0]
        purge_cutoff_idx = max(0, test_date_idx - purge_sessions)
        purge_cutoff_date = unique_dates[purge_cutoff_idx]

        train_mask = (df["year"] < yr) & (df["trading_date"] <= purge_cutoff_date)
        train_df = df[train_mask].copy().reset_index(drop=True)

        X_train = train_df[FEATURE_NAMES].values
        y_train = train_df["target_raw_cls_20d"].values
        X_test = test_df[FEATURE_NAMES].values
        y_test = test_df["target_raw_cls_20d"].values

        train_counts = np.bincount(y_train, minlength=3)
        train_prior = train_counts / train_counts.sum()

        # Step A: Generate OOF meta-features on train_df
        X_meta_oof, y_meta_oof, _ = get_oof_predictions(
            train_df=train_df,
            feature_names=FEATURE_NAMES,
            target_col="target_raw_cls_20d",
            is_binary=False,
            n_splits=3,
            purge_sessions=20,
        )

        # Step B: Train meta-classifier on OOF predictions
        meta_clf = LogisticRegression(C=1.0, max_iter=200, random_state=42)
        meta_clf.fit(X_meta_oof, y_meta_oof)

        # Step C: Train base models on full train_df
        base_models = get_three_class_models(seed=42)
        test_base_preds = []
        for name, clf in base_models.items():
            clf.fit(X_train, y_train)
            test_base_preds.append(clf.predict_proba(X_test))

        X_test_meta = np.hstack(test_base_preds)
        p_stacked = meta_clf.predict_proba(X_test_meta)
        stacked_3cls_preds.append(p_stacked)

        # Evaluate fold
        fwd_ret = test_df["fwd_ret_20d"].values
        dates = test_df["trading_date"].values
        yr_m = evaluate_three_class_predictions(y_test, p_stacked, fwd_ret, dates, train_prior)
        yearly_3cls_results[yr] = yr_m
        logger.info("  [Stacked 3-Class %d] Acc: %.2f%% | BAcc: %.2f%% | LogLoss: %.4f | Rank IC: %+.4f",
                    yr, yr_m["accuracy"] * 100, yr_m["balanced_accuracy"] * 100, yr_m["log_loss"], yr_m["spearman_rank_ic"])

        fold_meta = test_df[["trading_date", "effective_ticker", "fwd_ret_20d", "target_raw_cls_20d", "year"]].copy()
        fold_meta["train_prior_0"] = train_prior[0]
        fold_meta["train_prior_1"] = train_prior[1]
        fold_meta["train_prior_2"] = train_prior[2]
        stacked_3cls_meta.append(fold_meta)

    meta_3cls_full = pd.concat(stacked_3cls_meta, ignore_index=True)
    p_3cls_all = np.vstack(stacked_3cls_preds)
    y_3cls_all = meta_3cls_full["target_raw_cls_20d"].values
    fwd_3cls_all = meta_3cls_full["fwd_ret_20d"].values
    dates_3cls_all = meta_3cls_full["trading_date"].values
    prior_3cls_all = meta_3cls_full[["train_prior_0", "train_prior_1", "train_prior_2"]].values.mean(axis=0)

    overall_3cls_stacking = evaluate_three_class_predictions(y_3cls_all, p_3cls_all, fwd_3cls_all, dates_3cls_all, prior_3cls_all)
    logger.info("===> OVERALL THREE-CLASS STACKING: Acc: %.2f%% | Macro-F1: %.4f | LogLoss: %.4f | Rank IC: %+.4f (NW t: %+.2f)",
                overall_3cls_stacking["accuracy"] * 100, overall_3cls_stacking["macro_f1"],
                overall_3cls_stacking["log_loss"], overall_3cls_stacking["spearman_rank_ic"],
                overall_3cls_stacking["daily_ic_nw_t"])

    # 2. Binary Stacking
    logger.info("\n--- 2. Evaluating Binary Stacking Ensemble ---")
    df_fwd = df.copy()
    df_fwd["target_binary"] = (df_fwd["fwd_ret_20d"] > 0).astype(int)

    stacked_bin_preds = []
    stacked_bin_meta = []
    yearly_bin_results = {}

    for yr in test_years:
        logger.info("Fold %d: Generating binary OOF training predictions...", yr)
        test_mask = df_fwd["year"] == yr
        test_df = df_fwd[test_mask].copy().sort_values("trading_date").reset_index(drop=True)

        first_test_date = test_df["trading_date"].min()
        test_date_idx = np.where(unique_dates == first_test_date)[0][0]
        purge_cutoff_idx = max(0, test_date_idx - purge_sessions)
        purge_cutoff_date = unique_dates[purge_cutoff_idx]

        train_mask = (df_fwd["year"] < yr) & (df_fwd["trading_date"] <= purge_cutoff_date)
        train_df = df_fwd[train_mask].copy().reset_index(drop=True)

        X_train = train_df[FEATURE_NAMES].values
        y_train_bin = train_df["target_binary"].values
        X_test = test_df[FEATURE_NAMES].values
        y_test_bin = test_df["target_binary"].values

        train_prior_pos = float(y_train_bin.mean())

        # Step A: OOF meta-features
        X_meta_oof, y_meta_oof, _ = get_oof_predictions(
            train_df=train_df,
            feature_names=FEATURE_NAMES,
            target_col="target_binary",
            is_binary=True,
            n_splits=3,
            purge_sessions=20,
        )

        # Step B: Meta-classifier
        meta_clf = LogisticRegression(C=1.0, max_iter=200, random_state=42)
        meta_clf.fit(X_meta_oof, y_meta_oof)

        # Step C: Full train base models
        base_models = get_binary_models(seed=42)
        test_base_preds = []
        for name, clf in base_models.items():
            clf.fit(X_train, y_train_bin)
            test_base_preds.append(clf.predict_proba(X_test)[:, 1:2])

        X_test_meta = np.hstack(test_base_preds)
        p_stacked_bin = meta_clf.predict_proba(X_test_meta)[:, 1]
        stacked_bin_preds.append(p_stacked_bin)

        fwd_ret = test_df["fwd_ret_20d"].values
        dates = test_df["trading_date"].values
        yr_m_bin = evaluate_binary_predictions(y_test_bin, p_stacked_bin, fwd_ret, dates, train_prior_pos)
        yearly_bin_results[yr] = yr_m_bin
        logger.info("  [Stacked Binary %d] Acc: %.2f%% | ROC-AUC: %.4f | LogLoss: %.4f | Rank IC: %+.4f",
                    yr, yr_m_bin["accuracy"] * 100, yr_m_bin["roc_auc"] or 0.0, yr_m_bin["log_loss"], yr_m_bin["spearman_rank_ic"])

        fold_meta = test_df[["trading_date", "effective_ticker", "fwd_ret_20d", "year"]].copy()
        fold_meta["target_binary"] = y_test_bin
        fold_meta["train_prior_pos"] = train_prior_pos
        stacked_bin_meta.append(fold_meta)

    meta_bin_full = pd.concat(stacked_bin_meta, ignore_index=True)
    p_bin_all = np.concatenate(stacked_bin_preds)
    y_bin_all = meta_bin_full["target_binary"].values
    fwd_bin_all = meta_bin_full["fwd_ret_20d"].values
    dates_bin_all = meta_bin_full["trading_date"].values
    prior_bin_all = float(meta_bin_full["train_prior_pos"].mean())

    overall_bin_stacking = evaluate_binary_predictions(y_bin_all, p_bin_all, fwd_bin_all, dates_bin_all, prior_bin_all)
    logger.info("===> OVERALL BINARY STACKING: Acc: %.2f%% | ROC-AUC: %.4f | LogLoss: %.4f | Rank IC: %+.4f (NW t: %+.2f)",
                overall_bin_stacking["accuracy"] * 100, overall_bin_stacking["roc_auc"] or 0.0,
                overall_bin_stacking["log_loss"], overall_bin_stacking["spearman_rank_ic"],
                overall_bin_stacking["daily_ic_nw_t"])

    results_payload = {
        "task": "Task 4: Leakage-Free Out-of-Fold Stacking Ensemble",
        "sample_period": "2023-2026 Out-of-Sample",
        "total_test_rows": len(y_3cls_all),
        "three_class_stacking": {
            "overall": overall_3cls_stacking,
            "yearly": yearly_3cls_results,
        },
        "binary_stacking": {
            "overall": overall_bin_stacking,
            "yearly": yearly_bin_results,
        },
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_json = ARTIFACTS_DIR / "stacking_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)
    logger.info("Saved stacking results to %s", out_json.name)

    return results_payload


if __name__ == "__main__":
    run_stacking_investigation()
