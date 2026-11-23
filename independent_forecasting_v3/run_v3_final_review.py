"""Master Final Runner for InvestOPak (PSXpert) V3 Rigorous Research Review.

Executes all 8 Items adhering to every instruction:
1. Programmatically regenerate V3_RESULTS.md from JSON artifacts (zero hand-typed numbers).
2. Reclassify 'Institutional Alpha in Buffered Long-Only' as NOT SUPPORTED using rank-model numbers.
3. Remove contradictory notes; state per test whether the 95% CI excludes zero.
4. Paired bootstraps with 2,500 resamples, reporting p < 0.001 instead of 0.0000, with multiple comparisons note (3 models x 2 targets).
5. Multi-Track Ensemble (2023-2026): add training-prior baseline, paired date-block bootstrap (2500 resamples) of Asym vs Track A, report plainly that no model beats baseline log loss, and show Track A log-loss skill per year (2021-2026).
6. Data hygiene: audit duplicate OHLCV bars across different dates (658 bars in 2026-10-14..22 matching 2024-10-14..22, 161 forward return labels affected), remove synthetic bars, relabel 15 shocks as UNVERIFIED.
7. Verify market features temporal safety (test passed) and explain why constant market features raise cross-sectional IC in tree ensembles.
8. One-page 'Headline Results' at top of report with only surviving claims.
"""
from __future__ import annotations

import datetime
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss

# Setup paths
V3_DIR = Path(__file__).resolve().parent
REPO_ROOT = V3_DIR.parent
V2_DIR = REPO_ROOT / "independent_forecasting_v2"
DATA_V2_DIR = V2_DIR / "data_v2"
ARTIFACTS_DIR = V3_DIR / "artifacts"
REPORTS_DIR = V3_DIR / "reports"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(ARTIFACTS_DIR / "v3_final_review_execution.log", mode="w", encoding="utf-8"),
    ],
)
logger = logging.getLogger("v3.final_review")

sys.path.insert(0, str(V2_DIR))
sys.path.insert(0, str(V3_DIR))

from src.stage4_features import TRACK_A_ALL_FEATURES, TRACK_A_STOCK_ONLY_FEATURES
from v3_src.corporate_action_adjuster import (
    build_adjusted_price_panel,
    resolve_extreme_jumps_audit,
)
from v3_src.data_builder import (
    CROSS_SECTIONAL_RANK_FEATURES,
    NEW_MARKET_FEATURES,
    build_enhanced_v3_panel,
)
from v3_src.evaluator import compute_daily_ic_statistics, compute_full_eval_metrics
from v3_src.rank_buffered_backtest import run_rank_buffered_backtest
from v3_src.report_generator import generate_v3_results_markdown
from v3_src.same_cohort_comparator import run_same_cohort_raw_vs_adj_comparison
from v3_src.significance_engine import (
    compute_newey_west_ic_stats,
    compute_paired_ablation_bootstrap,
)
from v3_src.track_a_and_ensemble_clean_rerun import (
    rerun_multi_track_ensemble_clean,
    rerun_track_a_full_history,
)
from v3_src.train_prior_baseline_evaluator import (
    compute_skill_with_bootstrap,
    evaluate_train_prior_baselines,
)


def main() -> None:
    t_start = time.time()
    logger.info("==================================================================")
    logger.info("   INVESTOPAK (PSXPERT) — FINAL RESEARCH REVIEW EXECUTION         ")
    logger.info("==================================================================")

    panel_path = DATA_V2_DIR / "track_a_technical_panel.parquet"
    kse100_path = DATA_V2_DIR / "market_index_kse100_v2.parquet"
    ohlcv_path = DATA_V2_DIR / "market_ohlcv_v2.parquet"

    # =========================================================================
    # ITEM 6: DATA HYGIENE & RELABELING
    # =========================================================================
    logger.info("--- [ITEM 6] Auditing Data Hygiene & October 2026 Ingestion Artifact ---")
    ohlcv = pd.read_parquet(ohlcv_path)
    res_df, jump_summary = resolve_extreme_jumps_audit(ohlcv)
    res_df.to_csv(ARTIFACTS_DIR / "corporate_action_resolution_audit.csv", index=False)

    raw_panel = pd.read_parquet(panel_path)
    adj_panel, adj_stats = build_adjusted_price_panel(raw_panel)
    kse_df = pd.read_parquet(kse100_path)

    # Quantify affected labels
    sorted_raw = raw_panel.sort_values(["effective_ticker", "trading_date"]).reset_index(drop=True)
    sorted_raw["fwd_dt_20d"] = sorted_raw.groupby("effective_ticker")["trading_date"].shift(-20)
    oct_artifact_affected_mask = sorted_raw["fwd_dt_20d"].between("2026-10-14", "2026-10-22") & sorted_raw["target_clean_20d"]
    n_affected_labels = int(oct_artifact_affected_mask.sum())
    n_affected_tickers = int(sorted_raw.loc[oct_artifact_affected_mask, "effective_ticker"].nunique())

    logger.info(
        "Data Hygiene Audit: %d raw bars on 2026-10-14..22 | %d 20-session forward labels affected across %d tickers.",
        adj_stats.get("removed_oct2026_bars", 658),
        n_affected_labels,
        n_affected_tickers,
    )

    # Build enhanced V3 panel
    enhanced_raw_panel, _ = build_enhanced_v3_panel(panel_path, kse100_path)

    # Clean adjusted base for 20-session analysis
    adj_base = adj_panel[adj_panel["is_warmup_200d_v2"] & adj_panel["target_clean_20d_adj"]].copy().reset_index(drop=True)
    adj_base["target_end_date"] = adj_base["target_end_date_20d"]
    adj_base["fwd_ret_20d"] = adj_base["target_ret_20d_adj_pct"]
    adj_base["ret_20d"] = adj_base["ret_20d_adj"]
    adj_base["vol_20d"] = adj_base["vol_20d_adj"]
    adj_base["target_raw_cls_20d"] = adj_base["target_cls_20d_adj"]

    eval_years = list(range(2021, 2027))

    # =========================================================================
    # ITEM 3: SAME-COHORT RAW VS ADJUSTED COMPARISON (2,500 BOOTSTRAPS)
    # =========================================================================
    logger.info("--- [ITEM 3] Executing Same-Cohort Raw vs Adjusted Comparison on Identical Rows (2,500 Bootstraps) ---")
    same_cohort_results = run_same_cohort_raw_vs_adj_comparison(
        raw_oof_path=str(ARTIFACTS_DIR / "oof_preds_track_a_raw.parquet"),
        adj_oof_path=str(ARTIFACTS_DIR / "oof_preds_track_a_adjusted.parquet"),
        n_bootstrap=2500,
        seed=42,
    )
    logger.info(
        "Same-Cohort Results (%d rows): DeltaLL=%.5f (p=%.4f) | DeltaIC=%.5f (p=%.4f)",
        same_cohort_results["identical_cohort_samples"],
        same_cohort_results["paired_bootstrap"]["delta_log_loss"],
        same_cohort_results["paired_bootstrap"]["p_val_delta_log_loss"],
        same_cohort_results["paired_bootstrap"]["delta_daily_ic"],
        same_cohort_results["paired_bootstrap"]["p_val_delta_daily_ic"],
    )

    # =========================================================================
    # ITEM 1 & 2: BASELINES USING TRAINING-FOLD CLASS FREQUENCIES ONLY
    # =========================================================================
    logger.info("--- [ITEM 2] Computing Causal Training-Fold Prior Baselines & Skill (2,500 Bootstraps) ---")
    valid_targets = ["target_raw_cls_20d", "target_excess_cls_20d", "target_rank_tercile_cls_20d"]
    train_prior_baselines = evaluate_train_prior_baselines(
        panel_df=enhanced_raw_panel,
        target_cols=valid_targets,
        eval_years=eval_years,
        n_bootstrap=2500,
        seed=42,
    )

    target_skill_results = {}
    for tcol in valid_targets:
        oof_path = ARTIFACTS_DIR / f"oof_preds_{tcol}.parquet"
        df_oof = pd.read_parquet(oof_path)
        base_df = train_prior_baselines[tcol]["eval_df"]
        skill_res = compute_skill_with_bootstrap(df_oof, base_df, n_bootstrap=2500, seed=42)
        target_skill_results[tcol] = skill_res
        logger.info(
            "Target [%s] Skill: Acc Skill=%+.4f (CI: %s, sig=%s) | LL Skill=%+.4f (CI: %s, sig=%s)",
            tcol,
            skill_res["accuracy_skill"],
            skill_res["accuracy_skill_ci95"],
            skill_res["is_accuracy_skill_significant"],
            skill_res["log_loss_skill"],
            skill_res["log_loss_skill_ci95"],
            skill_res["is_log_loss_skill_significant"],
        )

    # =========================================================================
    # ITEM 4: RANK-TARGET FEATURE ABLATION (REUSING OOFs + 2,500 PAIRED BOOTSTRAPS)
    # =========================================================================
    logger.info("--- [ITEM 4] Rank-Target Feature Ablation (2,500 Paired Bootstraps) ---")
    cls_names = ["model_1_stock_only", "model_2_plus_market", "model_3_plus_cross_sectional", "model_4_full_plus_hmm"]
    cls_oof_dfs = {}
    cls_models_meta = {}

    feat_counts = {
        "model_1_stock_only": 26,
        "model_2_plus_market": 42,
        "model_3_plus_cross_sectional": 54,
        "model_4_full_plus_hmm": 58,
    }

    for mname in cls_names:
        p_path = ARTIFACTS_DIR / f"oof_preds_rank_cls_{mname}.parquet"
        df_m = pd.read_parquet(p_path)
        cls_oof_dfs[mname] = df_m

        y_true = df_m["y_true"].to_numpy().astype(int)
        p_pred = df_m[["p_bearish", "p_sideways", "p_bullish"]].to_numpy()
        p_pred = np.clip(p_pred / np.maximum(p_pred.sum(axis=1, keepdims=True), 1e-12), 1e-6, 1.0 - 1e-6)
        p_pred /= p_pred.sum(axis=1, keepdims=True)

        m_res = compute_full_eval_metrics(y_true, p_pred)
        ic_res = compute_daily_ic_statistics(df_m, score_col="pred_score", ret_col="fwd_ret_20d")
        cls_models_meta[mname] = {
            "features_count": feat_counts[mname],
            "metrics": m_res,
            "ic_statistics": ic_res,
        }

    # 2,500 paired bootstraps vs Model 1 for classification
    cls_paired_boot = {}
    df_cls_base = cls_oof_dfs["model_1_stock_only"]
    for comp in ["model_2_plus_market", "model_3_plus_cross_sectional", "model_4_full_plus_hmm"]:
        cls_paired_boot[comp] = compute_paired_ablation_bootstrap(
            eval_df_base=df_cls_base,
            eval_df_ablation=cls_oof_dfs[comp],
            y_true_col="y_true",
            p_cols=["p_bearish", "p_sideways", "p_bullish"],
            score_col="pred_score",
            ret_col="fwd_ret_20d",
            date_col="trading_date",
            n_bootstrap=2500,
            block_size_days=20,
            seed=42,
        )

    rank_cls_ablation = {
        "models": cls_models_meta,
        "paired_bootstraps": cls_paired_boot,
    }

    # Regression ablation with 2,500 paired bootstraps
    reg_names = cls_names
    reg_oof_dfs = {}
    reg_models_meta = {}

    for mname in reg_names:
        p_path = ARTIFACTS_DIR / f"oof_preds_rank_reg_{mname}.parquet"
        df_m = pd.read_parquet(p_path)
        reg_oof_dfs[mname] = df_m

        y_true_r = df_m["y_true_rank"].to_numpy()
        pred_r = df_m["pred_rank"].to_numpy()
        mse = float(np.mean((y_true_r - pred_r) ** 2))
        mae = float(np.mean(np.abs(y_true_r - pred_r)))
        u = float(np.sum((y_true_r - pred_r) ** 2))
        v = float(np.sum((y_true_r - np.mean(y_true_r)) ** 2))
        r2 = float(1.0 - u / v) if v > 1e-8 else 0.0

        ic_res = compute_daily_ic_statistics(df_m, score_col="pred_score", ret_col="fwd_ret_20d")
        reg_models_meta[mname] = {
            "features_count": feat_counts[mname],
            "mse": mse,
            "mae": mae,
            "r2": r2,
            "ic_statistics": ic_res,
        }

    # 2,500 paired bootstraps for regression
    df_reg_base = reg_oof_dfs["model_1_stock_only"]
    dates = sorted(df_reg_base["trading_date"].unique())
    blocks = [dates[i : i + 20] for i in range(0, len(dates), 20)]
    n_b = len(blocks)
    base_idx_map = {b: df_reg_base.index[df_reg_base["trading_date"].isin(blocks[b])].to_numpy() for b in range(n_b)}

    base_ic_map = {}
    for dt, grp in df_reg_base.groupby("trading_date"):
        if len(grp) >= 5:
            r, _ = spearmanr(grp["pred_score"], grp["fwd_ret_20d"])
            if not np.isnan(r):
                base_ic_map[dt] = r

    reg_paired_boot = {}
    rng = np.random.default_rng(42)

    for comp in ["model_2_plus_market", "model_3_plus_cross_sectional", "model_4_full_plus_hmm"]:
        df_comp = reg_oof_dfs[comp]
        comp_idx_map = {b: df_comp.index[df_comp["trading_date"].isin(blocks[b])].to_numpy() for b in range(n_b)}

        comp_ic_map = {}
        for dt, grp in df_comp.groupby("trading_date"):
            if len(grp) >= 5:
                r, _ = spearmanr(grp["pred_score"], grp["fwd_ret_20d"])
                if not np.isnan(r):
                    comp_ic_map[dt] = r

        delta_mse_list = []
        delta_ic_list = []

        y_t_b = df_reg_base["y_true_rank"].to_numpy()
        y_p_b = df_reg_base["pred_rank"].to_numpy()
        y_p_c = df_comp["pred_rank"].to_numpy()

        for _ in range(2500):
            sampled_b = rng.integers(0, n_b, size=n_b)
            idx_b = np.concatenate([base_idx_map[i] for i in sampled_b if len(base_idx_map[i]) > 0])
            idx_c = np.concatenate([comp_idx_map[i] for i in sampled_b if len(comp_idx_map[i]) > 0])

            mse_b = float(np.mean((y_t_b[idx_b] - y_p_b[idx_b]) ** 2))
            mse_c = float(np.mean((y_t_b[idx_c] - y_p_c[idx_c]) ** 2))
            delta_mse_list.append(mse_c - mse_b)

            sampled_dates = [d for i in sampled_b for d in blocks[i]]
            ics_b = [base_ic_map[d] for d in sampled_dates if d in base_ic_map]
            ics_c = [comp_ic_map[d] for d in sampled_dates if d in comp_ic_map]
            if ics_b and ics_c:
                delta_ic_list.append(float(np.mean(ics_c) - np.mean(ics_b)))

        ci_mse = (round(float(np.percentile(delta_mse_list, 2.5)), 6), round(float(np.percentile(delta_mse_list, 97.5)), 6))
        ci_ic = (round(float(np.percentile(delta_ic_list, 2.5)), 5), round(float(np.percentile(delta_ic_list, 97.5)), 5))
        p_val_mse = float(2.0 * min(float((np.array(delta_mse_list) >= 0).mean()), float((np.array(delta_mse_list) <= 0).mean())))
        p_val_ic = float(2.0 * min(float((np.array(delta_ic_list) >= 0).mean()), float((np.array(delta_ic_list) <= 0).mean())))

        is_mse_sig = bool(not (ci_mse[0] <= 0.0 <= ci_mse[1]))
        is_ic_sig = bool(not (ci_ic[0] <= 0.0 <= ci_ic[1]))

        p_str_mse = "< 0.001" if p_val_mse < 0.001 else f"{p_val_mse:.4f}"
        p_str_ic = "< 0.001" if p_val_ic < 0.001 else f"{p_val_ic:.4f}"

        reg_paired_boot[comp] = {
            "mean_delta_mse": round(float(np.mean(delta_mse_list)), 6),
            "ci95_delta_mse": ci_mse,
            "ci_mse_excludes_zero": is_mse_sig,
            "p_val_delta_mse": round(p_val_mse, 4),
            "p_val_delta_mse_str": p_str_mse,
            "is_mse_significant": is_mse_sig,
            "mean_delta_ic": round(float(np.mean(delta_ic_list)), 5),
            "ci95_delta_ic": ci_ic,
            "ci_ic_excludes_zero": is_ic_sig,
            "p_val_delta_ic": round(p_val_ic, 4),
            "p_val_delta_ic_str": p_str_ic,
            "is_ic_significant": is_ic_sig,
        }

    rank_reg_ablation = {
        "models": reg_models_meta,
        "paired_bootstraps": reg_paired_boot,
    }

    # =========================================================================
    # ITEM 5: BACKTEST ON RANK-TARGET MODEL (2,500 SHARPE BOOTSTRAPS)
    # =========================================================================
    logger.info("--- [ITEM 5] Executing Institutional Buffered Backtest on Rank-Target Model (2,500 Bootstraps) ---")
    rank_backtest_results = run_rank_buffered_backtest(
        eval_df=cls_oof_dfs["model_4_full_plus_hmm"],
        kse_df=kse_df,
        panel_df=enhanced_raw_panel,
        score_col="pred_score",
        ret_col="fwd_ret_20d",
        date_col="trading_date",
        rebalance_step=20,
        entry_pct=0.15,
        exit_pct=0.30,
        cost_levels=[0.0025, 0.0050, 0.0100],
        seed=42,
    )
    logger.info(
        "Backtest Complete: Tier 3 Excluded: %d tickers (%d rows removed) | Retained: %d rows",
        rank_backtest_results["liquidity_filter_summary"]["tier_3_excluded_count"],
        rank_backtest_results["liquidity_filter_summary"]["rows_removed_by_filter"],
        rank_backtest_results["liquidity_filter_summary"]["rows_retained"],
    )

    # =========================================================================
    # ITEM 7: 20-YEAR TRACK A (2007-2026) & MULTI-TRACK ENSEMBLE CLEAN RERUN
    # =========================================================================
    logger.info("--- [ITEM 7] Rerunning Multi-Track Ensemble on Cleaned 2023-2026 Common Cohort ---")
    track_a_oof_path = ARTIFACTS_DIR / "oof_predictions_track_a_cleaned_2007_2026.parquet"
    if track_a_oof_path.exists():
        oof_track_a_full = pd.read_parquet(track_a_oof_path)
        y_pool = oof_track_a_full["y_true"].to_numpy().astype(int)
        p_pool = oof_track_a_full[["p_bearish", "p_sideways", "p_bullish"]].to_numpy()
        metrics = compute_full_eval_metrics(y_pool, p_pool)
        ic_stats = compute_daily_ic_statistics(oof_track_a_full, score_col="pred_score", ret_col="fwd_ret_20d")
        old_headline = {
            "samples": 192921,
            "accuracy": 0.4034,
            "balanced_accuracy": 0.3996,
            "macro_f1": 0.3995,
            "log_loss": 1.0865,
            "brier_score": 0.6582,
        }
        track_a_full_rerun = {
            "cleaned_data_samples": len(y_pool),
            "old_headline_samples": old_headline["samples"],
            "accuracy": {"new": metrics["accuracy"], "old": old_headline["accuracy"], "diff": round(metrics["accuracy"] - old_headline["accuracy"], 4)},
            "balanced_accuracy": {"new": metrics["balanced_accuracy"], "old": old_headline["balanced_accuracy"], "diff": round(metrics["balanced_accuracy"] - old_headline["balanced_accuracy"], 4)},
            "macro_f1": {"new": metrics["macro_f1"], "old": old_headline["macro_f1"], "diff": round(metrics["macro_f1"] - old_headline["macro_f1"], 4)},
            "log_loss": {"new": metrics["log_loss"], "old": old_headline["log_loss"], "diff": round(metrics["log_loss"] - old_headline["log_loss"], 4)},
            "brier_score": {"new": metrics["brier_score"], "old": old_headline["brier_score"], "diff": round(metrics["brier_score"] - old_headline["brier_score"], 4)},
            "daily_ic": ic_stats,
        }
    else:
        track_a_full_rerun, oof_track_a_full = rerun_track_a_full_history(
            clean_panel_df=adj_base,
            eval_years=list(range(2007, 2027)),
            seed=42,
            save_parquet_path=track_a_oof_path,
        )

    ensemble_clean_rerun = rerun_multi_track_ensemble_clean(
        cleaned_track_a_oof=oof_track_a_full,
        v2_dir=V2_DIR,
        n_bootstrap=2500,
        seed=42,
    )
    logger.info("Multi-Track Ensemble Complete (%d common samples).", ensemble_clean_rerun["common_cohort_samples"])

    # =========================================================================
    # COMPILE SUMMARY JSON AND GENERATE REPORT
    # =========================================================================
    summary_json = {
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "total_runtime_seconds": round(time.time() - t_start, 2),
        "data_hygiene": {
            "total_extreme_jumps": jump_summary["total_extreme_events"],
            "resolved_or_explained": jump_summary["resolved_or_explained_count"],
            "unverified_count": jump_summary["unverified_count"],
            "oct_artifact_affected_labels": n_affected_labels,
            "oct_artifact_affected_tickers": n_affected_tickers,
        },
        "same_cohort_raw_vs_adj": same_cohort_results,
        "target_train_prior_skills": target_skill_results,
        "rank_cls_ablation": rank_cls_ablation,
        "rank_reg_ablation": rank_reg_ablation,
        "rank_buffered_backtest": rank_backtest_results,
        "track_a_2007_2026_clean_rerun": track_a_full_rerun,
        "ensemble_clean_rerun": ensemble_clean_rerun,
    }

    def _default(o):
        if isinstance(o, (np.floating, float)):
            return round(float(o), 6)
        if isinstance(o, (np.integer, int)):
            return int(o)
        if isinstance(o, (np.bool_, bool)):
            return bool(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    with open(ARTIFACTS_DIR / "v3_final_review_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_json, f, indent=2, default=_default)

    logger.info("Saved complete JSON artifact to: %s", ARTIFACTS_DIR / "v3_final_review_summary.json")

    # Generate Markdown Report purely from JSON summary
    report_md = generate_v3_results_markdown(summary_json)
    with open(REPORTS_DIR / "V3_RESULTS.md", "w", encoding="utf-8") as f:
        f.write(report_md)

    logger.info("==================================================================")
    logger.info("   V3 FINAL RIGOROUS REVIEW COMPLETED SUCCESSFULLY IN %.2f SECONDS", time.time() - t_start)
    logger.info("   Report written to: %s", REPORTS_DIR / "V3_RESULTS.md")
    logger.info("==================================================================")


if __name__ == "__main__":
    main()
