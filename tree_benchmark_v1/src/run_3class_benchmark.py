"""Task 2: Fair Three-Class Benchmark Across Tree Ensembles.

Evaluates:
1. XGBoost (Existing Production Reference Baseline)
2. RandomForestClassifier
3. ExtraTreesClassifier
4. HistGradientBoostingClassifier

Using strictly identical:
- 14 technical features
- Purged expanding walk-forward splits (2023–2026, 89,704 observations)
- 20-session purge before test year
- Identical target: target_raw_cls_20d (0: Bearish, 1: Sideways, 2: Bullish)
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
import sys
import time
from typing import Any, Dict
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tree_benchmark_v1.src.metrics import (
    evaluate_three_class_predictions,
    paired_date_block_bootstrap,
)
from tree_benchmark_v1.src.models import FEATURE_NAMES, get_three_class_models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("benchmark.three_class")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PARQUET_PATH = REPO_ROOT / "InvestOPak_Fusion_v1" / "artifacts" / "unified_features_2021_2026.parquet"
ARTIFACTS_DIR = REPO_ROOT / "tree_benchmark_v1" / "artifacts"


def run_three_class_benchmark() -> Dict[str, Any]:
    logger.info("==================================================================")
    logger.info("     STARTING TASK 2: FAIR THREE-CLASS TREE ENSEMBLE BENCHMARK    ")
    logger.info("==================================================================")

    df = pd.read_parquet(PARQUET_PATH)
    unique_dates = np.array(sorted(df["trading_date"].unique()))

    test_years = [2023, 2024, 2025, 2026]
    purge_sessions = 20

    model_names = ["XGBoost", "RandomForest", "ExtraTrees", "HistGradientBoosting"]
    all_preds_dict = {m: [] for m in model_names}
    all_meta_list = []
    yearly_results = {yr: {} for yr in test_years}

    for yr in test_years:
        logger.info("---------------- Evaluating Test Year %d ----------------", yr)
        test_mask = df["year"] == yr
        test_df = df[test_mask].copy().sort_values("trading_date").reset_index(drop=True)

        first_test_date = test_df["trading_date"].min()
        test_date_idx = np.where(unique_dates == first_test_date)[0][0]
        purge_cutoff_idx = max(0, test_date_idx - purge_sessions)
        purge_cutoff_date = unique_dates[purge_cutoff_idx]

        train_mask = (df["year"] < yr) & (df["trading_date"] <= purge_cutoff_date)
        train_df = df[train_mask].copy().reset_index(drop=True)

        logger.info(
            "Train set: %s to %s (%d rows) | Purged [%s to %s] | Test: %s to %s (%d rows)",
            train_df["trading_date"].min(),
            train_df["trading_date"].max(),
            len(train_df),
            purge_cutoff_date,
            first_test_date,
            test_df["trading_date"].min(),
            test_df["trading_date"].max(),
            len(test_df),
        )

        X_train = train_df[FEATURE_NAMES].values
        y_train = train_df["target_raw_cls_20d"].values
        X_test = test_df[FEATURE_NAMES].values
        y_test = test_df["target_raw_cls_20d"].values

        train_counts = np.bincount(y_train, minlength=3)
        train_prior = train_counts / train_counts.sum()

        meta_fold = test_df[["trading_date", "effective_ticker", "fwd_ret_20d", "target_raw_cls_20d", "year"]].copy()
        meta_fold["train_prior_0"] = train_prior[0]
        meta_fold["train_prior_1"] = train_prior[1]
        meta_fold["train_prior_2"] = train_prior[2]
        all_meta_list.append(meta_fold)

        models = get_three_class_models(seed=42)

        for name, clf in models.items():
            t0 = time.time()
            clf.fit(X_train, y_train)
            fit_time = time.time() - t0

            probs = clf.predict_proba(X_test)
            all_preds_dict[name].append(probs)

            # Evaluate this year fold
            fwd_ret = test_df["fwd_ret_20d"].values
            dates = test_df["trading_date"].values
            yr_metrics = evaluate_three_class_predictions(y_test, probs, fwd_ret, dates, train_prior)
            yr_metrics["fit_time_seconds"] = round(fit_time, 2)
            yearly_results[yr][name] = yr_metrics
            logger.info("  [%s %d] Acc: %.2f%% | BAcc: %.2f%% | Macro-F1: %.4f | Log Loss: %.4f | Rank IC: %+.4f (NW t: %+.2f) in %.1fs",
                        name, yr, yr_metrics["accuracy"] * 100, yr_metrics["balanced_accuracy"] * 100,
                        yr_metrics["macro_f1"], yr_metrics["log_loss"], yr_metrics["spearman_rank_ic"],
                        yr_metrics["daily_ic_nw_t"], fit_time)

    # Concatenate across all test years
    full_meta = pd.concat(all_meta_list, ignore_index=True)
    y_all = full_meta["target_raw_cls_20d"].values
    fwd_ret_all = full_meta["fwd_ret_20d"].values
    dates_all = full_meta["trading_date"].values
    priors_all = full_meta[["train_prior_0", "train_prior_1", "train_prior_2"]].values.mean(axis=0)

    overall_metrics = {}
    preds_table = full_meta.copy()

    for name in model_names:
        probs_all = np.vstack(all_preds_dict[name])
        preds_table[f"{name}_p0"] = probs_all[:, 0]
        preds_table[f"{name}_p1"] = probs_all[:, 1]
        preds_table[f"{name}_p2"] = probs_all[:, 2]

        m = evaluate_three_class_predictions(y_all, probs_all, fwd_ret_all, dates_all, priors_all)
        overall_metrics[name] = m
        logger.info(
            "===> OVERALL 2023-2026 [%s] Acc: %.2f%% | BAcc: %.2f%% | Macro-F1: %.4f | LogLoss: %.4f | AUC-OvR: %.4f | Rank IC: %+.4f (NW t: %+.2f)",
            name,
            m["accuracy"] * 100,
            m["balanced_accuracy"] * 100,
            m["macro_f1"],
            m["log_loss"],
            m["roc_auc_ovr_macro"] or 0.0,
            m["spearman_rank_ic"],
            m["daily_ic_nw_t"],
        )

    # Paired Date-Block Bootstrap vs XGBoost Baseline
    logger.info("Computing Paired Date-Block Bootstrap (1,000 resamples, 20-day blocks) vs XGBoost Baseline...")
    xgb_probs = np.vstack(all_preds_dict["XGBoost"])
    xgb_loss = -np.log(np.clip(xgb_probs[np.arange(len(y_all)), y_all], 1e-15, 1.0 - 1e-15))
    xgb_score = xgb_probs[:, 2] - xgb_probs[:, 0]
    xgb_acc = (np.argmax(xgb_probs, axis=1) == y_all).astype(float)

    bootstrap_vs_xgb = {}
    for name in ["RandomForest", "ExtraTrees", "HistGradientBoosting"]:
        mod_probs = np.vstack(all_preds_dict[name])
        mod_loss = -np.log(np.clip(mod_probs[np.arange(len(y_all)), y_all], 1e-15, 1.0 - 1e-15))
        mod_score = mod_probs[:, 2] - mod_probs[:, 0]
        mod_acc = (np.argmax(mod_probs, axis=1) == y_all).astype(float)

        boot = paired_date_block_bootstrap(
            dates=dates_all,
            y_true=y_all,
            loss_base=xgb_loss,
            loss_model=mod_loss,
            score_base=xgb_score,
            score_model=mod_score,
            fwd_ret=fwd_ret_all,
            acc_base=xgb_acc,
            acc_model=mod_acc,
            n_resamples=1000,
            block_size=20,
            seed=42,
        )
        bootstrap_vs_xgb[name] = boot
        logger.info(
            "Bootstrap [%s vs XGBoost]: Delta Acc = %+.4f (95%% CI %s, p=%.4f) | Delta Loss = %+.4f (95%% CI %s, p=%.4f) | Delta IC = %+.4f (95%% CI %s, p=%.4f)",
            name,
            boot["delta_accuracy_mean"],
            boot["delta_accuracy_ci95"],
            boot["delta_accuracy_p_value"],
            boot["delta_log_loss_mean"],
            boot["delta_log_loss_ci95"],
            boot["delta_log_loss_p_value"],
            boot["delta_ic_mean"],
            boot["delta_ic_ci95"],
            boot["delta_ic_p_value"],
        )

    # Save artifacts
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_preds_parquet = ARTIFACTS_DIR / "three_class_predictions.parquet"
    preds_table.to_parquet(out_preds_parquet, index=False)
    logger.info("Saved 3-class predictions table to %s (%d rows)", out_preds_parquet.name, len(preds_table))

    results_payload = {
        "task": "Task 2: Fair Three-Class Benchmark",
        "sample_period": "2023-2026 Out-of-Sample",
        "total_test_rows": len(y_all),
        "overall_performance": overall_metrics,
        "yearly_performance": yearly_results,
        "bootstrap_vs_xgboost": bootstrap_vs_xgb,
    }

    out_json = ARTIFACTS_DIR / "three_class_benchmark_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)
    logger.info("Saved 3-class benchmark results JSON to %s", out_json.name)

    return results_payload


if __name__ == "__main__":
    run_three_class_benchmark()
