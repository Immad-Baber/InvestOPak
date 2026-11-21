"""Master Script: Sector-Specific Cluster Models (Approach C) and Confidence Thresholding (Approach A).

Strictly retains the 3-class target (DO NOT IMPLEMENT B):
  Class 0: Bearish (<-3%)
  Class 1: Sideways ([-3%, +3%])
  Class 2: Bullish (>+3%)
Across the exact same 2023-2026 common evaluation cohort (88,183 test sessions).
"""
from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, log_loss

import config as cfg
from data_loader import load_and_audit_multimodal_data
from models import apply_temperature, fit_temperature_scaler, get_multimodal_classifier
from purged_walk_forward import MultimodalFold, StrictTrainPreprocessor, build_common_cohort_folds
from statistical_reliability import compute_bootstrap_ci, compute_paired_mcnemar_test, precompute_date_block_bootstrap_samples

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("multimodal.sector_conviction")


def assign_sector_cluster(sector: str, is_fin: bool) -> str:
    """Map canonical sectors into 3 major macroeconomic PSX clusters."""
    if is_fin or sector in [
        "Commercial Banks", "Investment Banks & Securities", "Real Estate Investment Trust",
        "MODARABAS", "Insurance", "LEASING COMPANIES", "CLOSE - END MUTUAL FUND"
    ]:
        return "Cluster_1_Financials"
    
    if sector in [
        "Cement", "Fertilizer", "Power Generation & Distribution",
        "Oil & Gas Exploration Companies", "Oil & Gas Marketing Companies",
        "Chemical", "Refinery", "Engineering", "VANASPATI & ALLIED INDUSTRIES",
        "SYNTHETIC & RAYON"
    ]:
        return "Cluster_2_Energy_Materials"
    
    # Default to Consumer, Tech & Industrial Cyclicals
    return "Cluster_3_Consumer_Tech_Cyclicals"


def compute_metrics(y_true: np.ndarray, y_probs: np.ndarray) -> Dict[str, Any]:
    y_pred = np.argmax(y_probs, axis=1)
    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    ll = float(log_loss(y_true, y_probs, labels=[0, 1, 2]))
    oh = np.eye(3)[y_true]
    brier = float(np.mean(np.sum((y_probs - oh) ** 2, axis=1)))
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2]).tolist()

    return {
        "samples": int(len(y_true)),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1": round(macro_f1, 4),
        "log_loss": round(ll, 4),
        "brier_score": round(brier, 4),
        "confusion_matrix": cm,
    }


def run_experiment():
    t0 = time.time()
    logger.info("Starting Sector-Cluster Modeling (Approach C) & Confidence Thresholding (Approach A)...")

    # Load master multimodal dataset
    df, _ = load_and_audit_multimodal_data()

    # Load sector information from technical panel
    sec_info = pd.read_parquet(
        cfg.V2_DATA_DIR / "track_a_technical_panel.parquet",
        columns=["effective_ticker", "sector_canonical", "is_financial_sector"]
    ).drop_duplicates("effective_ticker")

    df = df.merge(sec_info, on="effective_ticker", how="left")
    df["sector_canonical"] = df["sector_canonical"].fillna("Miscellaneous")
    df["is_financial_sector"] = df["is_financial_sector"].fillna(False)

    df["cluster"] = [
        assign_sector_cluster(s, f) for s, f in zip(df["sector_canonical"], df["is_financial_sector"])
    ]

    logger.info("Cluster distribution across eligible panel:")
    for c_name, c_cnt in df["cluster"].value_counts().items():
        logger.info("   -> %s: %d sessions", c_name, c_cnt)

    # 1. Build Purged Walk-Forward Folds (2023-2026 common cohort)
    folds = build_common_cohort_folds(
        df=df,
        eval_years=cfg.COMMON_EVAL_YEARS,
        horizon_sessions=cfg.PRIMARY_HORIZON_SESSIONS,
        embargo_sessions=cfg.EMBARGO_SESSIONS,
        inner_val_fraction=0.18,
    )

    feature_cols = cfg.ALL_THREE_FEATURES  # 112 features for full multimodal model
    logger.info("Using feature set: %d features across all three modalities", len(feature_cols))

    clusters = ["Cluster_1_Financials", "Cluster_2_Energy_Materials", "Cluster_3_Consumer_Tech_Cyclicals"]

    # Storage for out-of-sample predictions
    oof_probs_cluster_model = []
    oof_probs_global_model = []
    ground_truth = []
    eval_dfs = []

    for i_fold, fold in enumerate(folds):
        yr = fold.fold_year
        logger.info("=================================================================")
        logger.info("Executing Fold %d/4 (Evaluation Year %d, Train: %d, Eval: %d)...",
                    i_fold + 1, yr, len(fold.outer_train_df), len(fold.outer_eval_df))
        logger.info("=================================================================")

        eval_df = fold.outer_eval_df.copy().reset_index(drop=True)
        eval_dfs.append(eval_df)
        y_ev = eval_df["target_cls_20d"].astype(int).to_numpy()
        ground_truth.append(y_ev)

        # Baseline: Global Monolithic Model (for reference)
        prep_out = StrictTrainPreprocessor(feature_cols)
        X_tr = prep_out.fit_transform(fold.outer_train_df)
        X_ev = prep_out.transform(eval_df)
        y_tr = fold.outer_train_df["target_cls_20d"].astype(int).to_numpy()

        prep_in = StrictTrainPreprocessor(feature_cols)
        X_in_tr = prep_in.fit_transform(fold.inner_train_df)
        X_in_va = prep_in.transform(fold.inner_val_df)
        y_in_tr = fold.inner_train_df["target_cls_20d"].astype(int).to_numpy()
        y_in_va = fold.inner_val_df["target_cls_20d"].astype(int).to_numpy()

        # Global model fit
        clf_global = get_multimodal_classifier(seed=cfg.RANDOM_SEED + yr)
        clf_global.fit(X_tr, y_tr)

        clf_global_in = get_multimodal_classifier(seed=cfg.RANDOM_SEED + yr)
        clf_global_in.fit(X_in_tr, y_in_tr)
        t_global = fit_temperature_scaler(clf_global_in.predict_proba(X_in_va), y_in_va)

        raw_glob = clf_global.predict_proba(X_ev)
        cal_glob = apply_temperature(raw_glob, t_global)
        oof_probs_global_model.append(cal_glob)

        # -------------------------------------------------------------
        # Approach C: Sector-Specific Cluster Models
        # -------------------------------------------------------------
        cluster_eval_probs = np.zeros_like(cal_glob)

        for c_name in clusters:
            tr_mask = (fold.outer_train_df["cluster"] == c_name).to_numpy()
            ev_mask = (eval_df["cluster"] == c_name).to_numpy()

            in_tr_mask = (fold.inner_train_df["cluster"] == c_name).to_numpy()
            in_va_mask = (fold.inner_val_df["cluster"] == c_name).to_numpy()

            n_tr = int(tr_mask.sum())
            n_ev = int(ev_mask.sum())

            if n_ev == 0:
                continue

            logger.info("   -> Training Sector Cluster '%s' (Train: %d, Eval: %d)...", c_name, n_tr, n_ev)

            # Fit preprocessor strictly on cluster training data
            prep_c = StrictTrainPreprocessor(feature_cols)
            X_tr_c = prep_c.fit_transform(fold.outer_train_df[tr_mask])
            y_tr_c = y_tr[tr_mask]

            X_ev_c = prep_c.transform(eval_df[ev_mask])

            # In-fold calibration on cluster validation
            prep_c_in = StrictTrainPreprocessor(feature_cols)
            X_in_tr_c = prep_c_in.fit_transform(fold.inner_train_df[in_tr_mask])
            y_in_tr_c = y_in_tr[in_tr_mask]

            X_in_va_c = prep_c_in.transform(fold.inner_val_df[in_va_mask])
            y_in_va_c = y_in_va[in_va_mask]

            clf_c = get_multimodal_classifier(seed=cfg.RANDOM_SEED + yr)
            clf_c.fit(X_tr_c, y_tr_c)

            clf_c_in = get_multimodal_classifier(seed=cfg.RANDOM_SEED + yr)
            clf_c_in.fit(X_in_tr_c, y_in_tr_c)
            t_c = fit_temperature_scaler(clf_c_in.predict_proba(X_in_va_c), y_in_va_c)

            raw_c = clf_c.predict_proba(X_ev_c)
            cal_c = apply_temperature(raw_c, t_c)

            cluster_eval_probs[ev_mask] = cal_c
            acc_c = accuracy_score(y_ev[ev_mask], np.argmax(cal_c, axis=1))
            logger.info("      [%s - %d] Accuracy = %.4f (T=%.2f)", c_name, yr, acc_c, t_c)

        oof_probs_cluster_model.append(cluster_eval_probs)
        acc_year_cluster = accuracy_score(y_ev, np.argmax(cluster_eval_probs, axis=1))
        acc_year_global = accuracy_score(y_ev, np.argmax(cal_glob, axis=1))
        logger.info("   ==> Year %d Summary: Cluster Model = %.4f | Global Model = %.4f",
                    yr, acc_year_cluster, acc_year_global)

    # Concatenate Pooled Out-of-Sample Predictions
    pooled_y_true = np.concatenate(ground_truth)
    pooled_probs_cluster = np.concatenate(oof_probs_cluster_model)
    pooled_probs_global = np.concatenate(oof_probs_global_model)
    pooled_eval_df = pd.concat(eval_dfs, ignore_index=True)

    summary_cluster = compute_metrics(pooled_y_true, pooled_probs_cluster)
    summary_global = compute_metrics(pooled_y_true, pooled_probs_global)

    logger.info("=================================================================")
    logger.info("POOLED RESULTS (FULL TEST SET N = %d):", len(pooled_y_true))
    logger.info("Global Monolithic Model Accuracy: %.2f%% (Macro F1: %.4f)",
                summary_global["accuracy"] * 100.0, summary_global["macro_f1"])
    logger.info("Sector Cluster Model (Approach C) Accuracy: %.2f%% (Macro F1: %.4f)",
                summary_cluster["accuracy"] * 100.0, summary_cluster["macro_f1"])
    logger.info("=================================================================")

    # -------------------------------------------------------------
    # Approach A: Confidence Thresholding (Selective Classification)
    # -------------------------------------------------------------
    logger.info("Evaluating Confidence Thresholding (Approach A)...")

    threshold_grids = [0.334, 0.38, 0.40, 0.42, 0.45, 0.48, 0.50, 0.52, 0.55, 0.60]
    conviction_analysis = []

    # Run conviction thresholding on Sector-Cluster Model predictions
    max_conf_cluster = np.max(pooled_probs_cluster, axis=1)
    preds_cluster = np.argmax(pooled_probs_cluster, axis=1)

    for th in threshold_grids:
        mask = max_conf_cluster >= th
        n_selected = int(mask.sum())
        if n_selected < 100:
            continue
        cov_pct = round(n_selected / len(pooled_y_true) * 100.0, 2)
        y_sel = pooled_y_true[mask]
        pred_sel = preds_cluster[mask]
        acc_sel = round(float(accuracy_score(y_sel, pred_sel)) * 100.0, 2)
        bal_acc_sel = round(float(balanced_accuracy_score(y_sel, pred_sel)) * 100.0, 2)
        f1_sel = round(float(f1_score(y_sel, pred_sel, average="macro", zero_division=0)), 4)

        entry = {
            "min_confidence_threshold": th,
            "selected_samples": n_selected,
            "coverage_pct": cov_pct,
            "accuracy_pct": acc_sel,
            "balanced_accuracy_pct": bal_acc_sel,
            "macro_f1": f1_sel,
        }
        conviction_analysis.append(entry)
        logger.info("   -> [Threshold >= %.2f] Coverage = %5.1f%% (%5d obs) | Accuracy = %5.2f%% | Macro F1 = %.4f",
                    th, cov_pct, n_selected, acc_sel, f1_sel)

    # Compute 95% Bootstrap CI on the Sector Cluster Model
    boot_samples = precompute_date_block_bootstrap_samples(pooled_eval_df["trading_date"], block_sessions=20, n_boot=200, seed=42)
    summary_cluster["ci_95"] = compute_bootstrap_ci(boot_samples, pooled_y_true, pooled_probs_cluster)

    # Paired McNemar Test (Cluster Model vs Global Model)
    mcnemar_res = compute_paired_mcnemar_test(pooled_y_true, pooled_probs_global, pooled_probs_cluster)

    elapsed = round(time.time() - t0, 1)
    logger.info("Completed experiment in %.1f seconds.", elapsed)

    out_payload = {
        "experiment": "Approach C (Sector Clusters) + Approach A (Confidence Thresholding)",
        "cohort_samples": len(pooled_y_true),
        "cluster_model_summary": summary_cluster,
        "global_model_summary": summary_global,
        "mcnemar_test_cluster_vs_global": mcnemar_res,
        "conviction_analysis": conviction_analysis,
        "runtime_seconds": elapsed,
    }

    out_file = cfg.ARTIFACTS_DIR / "sector_cluster_and_conviction_results.json"
    out_file.write_text(json.dumps(out_payload, indent=2), encoding="utf-8")
    logger.info("Saved results to %s", out_file)
    return out_payload


if __name__ == "__main__":
    run_experiment()
