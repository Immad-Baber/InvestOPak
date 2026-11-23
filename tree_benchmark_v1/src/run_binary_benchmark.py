"""Task 3: Binary UP/DOWN Benchmark Across Tree Ensembles.

Evaluates:
1. XGBoost Binary
2. RandomForestClassifier Binary
3. ExtraTreesClassifier Binary
4. HistGradientBoostingClassifier Binary

Binary Target:
y = 1 if fwd_ret_20d > 0.0 else 0 (UP vs DOWN)

Using identical:
- 14 technical features
- Purged expanding walk-forward splits (2023–2026, 89,704 observations)
- 20-session purge before test year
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
    evaluate_binary_predictions,
    paired_date_block_bootstrap,
)
from tree_benchmark_v1.src.models import FEATURE_NAMES, get_binary_models

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("benchmark.binary")

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
PARQUET_PATH = REPO_ROOT / "InvestOPak_Fusion_v1" / "artifacts" / "unified_features_2021_2026.parquet"
ARTIFACTS_DIR = REPO_ROOT / "tree_benchmark_v1" / "artifacts"


def run_binary_benchmark() -> Dict[str, Any]:
    logger.info("==================================================================")
    logger.info("        STARTING TASK 3: BINARY UP/DOWN TREE ENSEMBLE BENCHMARK   ")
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
        logger.info("---------------- Evaluating Binary Test Year %d ----------------", yr)
        test_mask = df["year"] == yr
        test_df = df[test_mask].copy().sort_values("trading_date").reset_index(drop=True)

        first_test_date = test_df["trading_date"].min()
        test_date_idx = np.where(unique_dates == first_test_date)[0][0]
        purge_cutoff_idx = max(0, test_date_idx - purge_sessions)
        purge_cutoff_date = unique_dates[purge_cutoff_idx]

        train_mask = (df["year"] < yr) & (df["trading_date"] <= purge_cutoff_date)
        train_df = df[train_mask].copy().reset_index(drop=True)

        X_train = train_df[FEATURE_NAMES].values
        y_train_bin = (train_df["fwd_ret_20d"].values > 0).astype(int)
        X_test = test_df[FEATURE_NAMES].values
        y_test_bin = (test_df["fwd_ret_20d"].values > 0).astype(int)

        train_prior_pos = float(y_train_bin.mean())

        meta_fold = test_df[["trading_date", "effective_ticker", "fwd_ret_20d", "year"]].copy()
        meta_fold["target_binary"] = y_test_bin
        meta_fold["train_prior_pos"] = train_prior_pos
        all_meta_list.append(meta_fold)

        models = get_binary_models(seed=42)

        for name, clf in models.items():
            t0 = time.time()
            clf.fit(X_train, y_train_bin)
            fit_time = time.time() - t0

            # Probability of Class 1 (UP)
            probs = clf.predict_proba(X_test)[:, 1]
            all_preds_dict[name].append(probs)

            fwd_ret = test_df["fwd_ret_20d"].values
            dates = test_df["trading_date"].values
            yr_metrics = evaluate_binary_predictions(y_test_bin, probs, fwd_ret, dates, train_prior_pos)
            yr_metrics["fit_time_seconds"] = round(fit_time, 2)
            yearly_results[yr][name] = yr_metrics
            logger.info("  [%s Binary %d] Acc: %.2f%% | BAcc: %.2f%% | ROC-AUC: %.4f | Log Loss: %.4f | Rank IC: %+.4f in %.1fs",
                        name, yr, yr_metrics["accuracy"] * 100, yr_metrics["balanced_accuracy"] * 100,
                        yr_metrics["roc_auc"] or 0.0, yr_metrics["log_loss"], yr_metrics["spearman_rank_ic"], fit_time)

    full_meta = pd.concat(all_meta_list, ignore_index=True)
    y_all = full_meta["target_binary"].values
    fwd_ret_all = full_meta["fwd_ret_20d"].values
    dates_all = full_meta["trading_date"].values
    prior_all = float(full_meta["train_prior_pos"].mean())

    overall_metrics = {}
    preds_table = full_meta.copy()

    for name in model_names:
        probs_all = np.concatenate(all_preds_dict[name])
        preds_table[f"{name}_prob_up"] = probs_all

        m = evaluate_binary_predictions(y_all, probs_all, fwd_ret_all, dates_all, prior_all)
        overall_metrics[name] = m
        logger.info(
            "===> OVERALL BINARY 2023-2026 [%s] Acc: %.2f%% | BAcc: %.2f%% | ROC-AUC: %.4f | LogLoss: %.4f | Rank IC: %+.4f (NW t: %+.2f)",
            name,
            m["accuracy"] * 100,
            m["balanced_accuracy"] * 100,
            m["roc_auc"] or 0.0,
            m["log_loss"],
            m["spearman_rank_ic"],
            m["daily_ic_nw_t"],
        )

    # Paired Date-Block Bootstrap vs Binary XGBoost Baseline
    logger.info("Computing Paired Date-Block Bootstrap (1,000 resamples, 20-day blocks) vs Binary XGBoost...")
    xgb_probs = np.concatenate(all_preds_dict["XGBoost"])
    p_xgb_2d = np.column_stack([1.0 - xgb_probs, xgb_probs])
    xgb_loss = -np.log(np.clip(p_xgb_2d[np.arange(len(y_all)), y_all], 1e-15, 1.0 - 1e-15))
    xgb_score = xgb_probs
    xgb_acc = ((xgb_probs > 0.5).astype(int) == y_all).astype(float)

    bootstrap_vs_xgb = {}
    for name in ["RandomForest", "ExtraTrees", "HistGradientBoosting"]:
        mod_probs = np.concatenate(all_preds_dict[name])
        p_mod_2d = np.column_stack([1.0 - mod_probs, mod_probs])
        mod_loss = -np.log(np.clip(p_mod_2d[np.arange(len(y_all)), y_all], 1e-15, 1.0 - 1e-15))
        mod_score = mod_probs
        mod_acc = ((mod_probs > 0.5).astype(int) == y_all).astype(float)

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
            "Bootstrap Binary [%s vs XGBoost]: Delta Acc = %+.4f (95%% CI %s, p=%.4f) | Delta Loss = %+.4f (95%% CI %s, p=%.4f) | Delta IC = %+.4f (95%% CI %s, p=%.4f)",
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

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    out_preds_parquet = ARTIFACTS_DIR / "binary_predictions.parquet"
    preds_table.to_parquet(out_preds_parquet, index=False)
    logger.info("Saved binary predictions table to %s (%d rows)", out_preds_parquet.name, len(preds_table))

    results_payload = {
        "task": "Task 3: Optional Binary Benchmark",
        "sample_period": "2023-2026 Out-of-Sample",
        "total_test_rows": len(y_all),
        "overall_performance": overall_metrics,
        "yearly_performance": yearly_results,
        "bootstrap_vs_xgboost": bootstrap_vs_xgb,
    }

    out_json = ARTIFACTS_DIR / "binary_benchmark_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results_payload, f, indent=2)
    logger.info("Saved binary benchmark results JSON to %s", out_json.name)

    return results_payload


if __name__ == "__main__":
    run_binary_benchmark()
