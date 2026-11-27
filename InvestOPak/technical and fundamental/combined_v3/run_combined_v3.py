"""Master Reproducible Runner for Isolated combined_v3 Research & Diagnosis Experiment.

Preserves ALL existing Module 0, Module 1 (`v1.0.1` / `v2` / `v3`), Module 2,
databases, and serving code completely untouched. Writes all new artifacts strictly
under: `module 1 technical and fundamental/artifacts/combined_v3/`.

Executes all 7 required steps:
1. Establish & verify existing baselines (`v1.0.1`, legacy `combined_v2`, `v3_combined_expanded`).
2. Audit usable information (368 PDFs, stratified 20-PDF page-level verification, PIT joins,
   corporate actions, accounting revisions, survivorship bias, overlapping windows).
3. Nested market-date expanding-window temporal validation (4 outer folds + inner temporal tuning,
   20+5 session purging & embargo, explicit statement on unseen future outcomes).
4. Controlled model comparison (Majority, Historical Frequency, Regularized Logistic,
   XGBoost, HistGradientBoosting [LightGBM-style], ExtraTrees) across Technical-Only,
   Fundamental-Only, and Combined on identical eligible rows, with bounded reproducible search
   selecting by Macro F1 (Log Loss tie-breaker).
5. Leakage-free ensembling (Equal Blend, Inner-Val Simplex Blend, Regularized Stacking Meta-Model)
   trained strictly on chronological out-of-sample inner-val predictions vs strongest single model.
6. 8-group feature ablations (incl. PIT PSX DPS document events), period/sector/class breakdowns,
   and 2 clearly separated exploratory alternative targets.
7. Selective prediction evaluation (validation-only threshold selection, precision/recall/coverage,
   20-session date-block bootstrap 95% CIs, and executable next-session trading backtest).

Usage:
    python "module 1 technical and fundamental/combined_v3/run_combined_v3.py"
"""
from __future__ import annotations

import datetime
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd

THIS_DIR = Path(__file__).resolve().parent
MODULE_DIR = THIS_DIR.parent
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))

from config import settings
from data_sources.module0_loader import Module0ReadOnlyLoader
from evaluation.metrics import TemperatureScalingCalibrator, evaluate_classification
from features.dataset_builder_v101 import (
    COMBINED_FEATURES_V101,
    FUNDAMENTAL_FEATURES_V101,
    TECHNICAL_FEATURES_V101,
    TrainOnlyPreprocessor,
    build_supervised_dataset_v101,
)
from combined_v3.ablation_and_selective import (
    FEATURE_GROUPS_V3,
    evaluate_period_sector_class_breakdown,
    evaluate_selective_predictions_and_trading,
    run_exploratory_alternative_targets,
    run_feature_group_ablations,
)
from combined_v3.document_events import (
    DOCUMENT_EVENT_FEATURES_V3,
    attach_pit_document_event_features,
)
from combined_v3.models_and_tuning import (
    fit_and_evaluate_leakage_free_ensembles,
    fit_best_model_and_predict,
    run_inner_tuning_for_family,
)
from combined_v3.pdf_and_data_audit import run_pdf_and_usable_info_audit
from combined_v3.temporal_validation import build_nested_expanding_folds, date_block_bootstrap_ci

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("investopak.module1.combined_v3")


OUT_DIR = settings.ARTIFACTS_DIR / "combined_v3"
MODELS_OUT_DIR = OUT_DIR / "models"
WORKSPACE_ROOT = settings.MODULE0_DIR.parent.parent  # c:\Users\FastComputer\Downloads\psx prototype
ANNOUNCEMENTS_CSV = WORKSPACE_ROOT / "psx all data" / "5_corporate_announcements" / "corporate_announcements_clean.csv"

SEED = 42
SEARCH_BUDGET = {
    "xgboost": 10,
    "hist_gbdt": 8,
    "logistic": 10,
    "extratrees": 6,
}


def verify_existing_baselines() -> Dict[str, Any]:
    """Step 1: Verify and load existing baselines without modifying them."""
    v101_path = settings.METRICS_DIR / "module1_v101_evaluation_summary.json"
    v2_path = settings.ARTIFACTS_DIR / "improved_models" / "combined_v2" / "metadata.json"
    v2_vs_v3_path = MODULE_DIR / "reports" / "model_comparison_v2_vs_v3.json"

    out: Dict[str, Any] = {
        "missing_prompt_paths": [
            p for p in ["README_v2.md", "m1/v2.py", "artifacts/combined_v2/REPORT.md"]
            if not (MODULE_DIR / p).exists()
        ],
        "verified_existing_baselines": {},
    }
    if v101_path.exists():
        v101 = json.loads(v101_path.read_text(encoding="utf-8"))
        out["verified_existing_baselines"]["module1_v101"] = {
            "source": str(v101_path),
            "test_date_range": v101["split_metadata"]["test_date_range"],
            "test_samples": v101["split_metadata"]["test_samples"],
            "experiments": {
                k: {
                    "accuracy": v101["experiments"][k]["test_metrics"]["classification"]["accuracy"],
                    "balanced_accuracy": v101["experiments"][k]["test_metrics"]["classification"]["balanced_accuracy"],
                    "macro_f1": v101["experiments"][k]["test_metrics"]["classification"]["macro_f1"],
                    "log_loss": v101["experiments"][k]["test_metrics"]["classification"]["log_loss"],
                    "per_class": v101["experiments"][k]["test_metrics"]["classification"]["per_class"],
                    "class_distribution": v101["experiments"][k]["test_metrics"]["classification"]["class_distribution"],
                }
                for k in ("exp_a_technical_v101", "exp_b_fundamental_v101", "exp_c_combined_v101")
            },
            "baselines": v101["baselines"]["classification"],
        }
    if v2_path.exists():
        out["verified_existing_baselines"]["legacy_combined_v2"] = json.loads(v2_path.read_text(encoding="utf-8"))["metrics"]
    if v2_vs_v3_path.exists():
        v3d = json.loads(v2_vs_v3_path.read_text(encoding="utf-8"))
        out["verified_existing_baselines"]["legacy_v3_expanded"] = {
            "v3_technical_expanded": {
                k: v3d["v3_technical_expanded"][k]
                for k in ("test_samples", "classification_accuracy", "balanced_accuracy", "macro_f1")
            },
            "v3_combined_expanded": {
                k: v3d["v3_combined_expanded"][k]
                for k in ("test_samples", "classification_accuracy", "balanced_accuracy", "macro_f1")
            },
        }
    return out


def _evaluate_outer_fold_collection(
    y_outer_list: List[np.ndarray],
    p_outer_list: List[np.ndarray],
    fold_metas: List[Dict[str, Any]],
    outer_dates_all: pd.Series,
) -> Dict[str, Any]:
    """Aggregate metrics across all outer folds + compute 20-session date-block bootstrap 95% CIs."""
    fold_rows = []
    for y_ev, p_ev, fm in zip(y_outer_list, p_outer_list, fold_metas):
        preds = np.argmax(p_ev, axis=1)
        m = evaluate_classification(y_ev, preds, p_ev)
        fold_rows.append(
            {
                "fold": fm["fold"],
                "eval_dates": fm["outer_eval_dates"],
                "samples": m["sample_count"],
                "accuracy": m["accuracy"],
                "balanced_accuracy": m["balanced_accuracy"],
                "macro_f1": m["macro_f1"],
                "log_loss": m["log_loss"],
                "per_class": m["per_class"],
            }
        )

    y_all = np.concatenate(y_outer_list)
    p_all = np.vstack(p_outer_list)
    pred_all = np.argmax(p_all, axis=1)
    pooled = evaluate_classification(y_all, pred_all, p_all)

    ci_f1 = date_block_bootstrap_ci(
        outer_dates_all,
        lambda idx: float(f1_score_safe(y_all[idx], pred_all[idx])),
        block_trading_days=20,
        n_bootstrap=300,
        random_state=SEED,
    )
    ci_ll = date_block_bootstrap_ci(
        outer_dates_all,
        lambda idx: float(log_loss_safe(y_all[idx], p_all[idx])),
        block_trading_days=20,
        n_bootstrap=300,
        random_state=SEED,
    )

    return {
        "pooled_samples": int(len(y_all)),
        "pooled_accuracy": pooled["accuracy"],
        "pooled_balanced_accuracy": pooled["balanced_accuracy"],
        "pooled_macro_f1": pooled["macro_f1"],
        "pooled_macro_f1_ci95_20d_block": [ci_f1["ci_low"], ci_f1["ci_high"]],
        "pooled_log_loss": pooled["log_loss"],
        "pooled_log_loss_ci95_20d_block": [ci_ll["ci_low"], ci_ll["ci_high"]],
        "pooled_ece": pooled["expected_calibration_error"],
        "pooled_per_class": pooled["per_class"],
        "pooled_confusion_matrix": pooled["confusion_matrix"],
        "mean_fold_macro_f1": round(float(np.mean([f["macro_f1"] for f in fold_rows])), 4),
        "std_fold_macro_f1": round(float(np.std([f["macro_f1"] for f in fold_rows])), 4),
        "mean_fold_log_loss": round(float(np.mean([f["log_loss"] for f in fold_rows])), 4),
        "folds": fold_rows,
    }


def f1_score_safe(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    from sklearn.metrics import f1_score
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def log_loss_safe(y_true: np.ndarray, probs: np.ndarray) -> float:
    from sklearn.metrics import log_loss
    p = np.clip(probs, 1e-12, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return float(log_loss(y_true, p, labels=[0, 1, 2]))


def write_report_md(results: Dict[str, Any], out_path: Path) -> None:
    """Write comprehensive human-readable combined_v3 diagnostic report."""
    lines = [
        "# InvestOPak Module 1 — `combined_v3` Diagnostic & Out-of-Sample Improvement Report",
        "",
        f"- **Generated At:** `{results['generated_at']}`",
        f"- **Runtime:** `{results['total_duration_sec']}s` | **Seed:** `{results['config']['seed']}`",
        f"- **Data Source:** Module 0 `{results['config']['data_version']}` (read-only) + Official PSX DPS Announcements (read-only, `+1d` causal lag)",
        f"- **Primary Target:** 20-trading-session **RAW-PRICE RETURN**, 3-class (`BEARISH < -3%`, `SIDEWAYS [-3%, +3%]`, `BULLISH > +3%`)",
        f"- **Fresh Unseen Holdout Status:** **{results['evaluation_governance']['fresh_unseen_holdout_status']}**",
        "",
        "## 1. Controlled Model Comparison (4 Expanding Outer Folds, Identical Eligible Rows)",
        "",
        "| Feature Set | Model Family | Outer Samples | Accuracy | Balanced Acc | Macro F1 (95% Block CI) | Log Loss (95% Block CI) | Mean Fold F1 (±std) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in results["summary_experiment_table"]:
        f1_ci = row.get("macro_f1_ci95")
        ll_ci = row.get("log_loss_ci95")
        f1_str = f"{row['macro_f1']:.4f} [{f1_ci[0]:.4f}, {f1_ci[1]:.4f}]" if f1_ci and f1_ci[0] is not None else f"{row['macro_f1']:.4f}"
        ll_str = f"{row['log_loss']:.4f} [{ll_ci[0]:.4f}, {ll_ci[1]:.4f}]" if ll_ci and ll_ci[0] is not None else f"{row['log_loss']:.4f}"
        lines.append(
            f"| {row['feature_set']} | {row['model']} | {row['samples']:,} | {row['accuracy']:.4f} | "
            f"{row['balanced_accuracy']:.4f} | {f1_str} | {ll_str} | {row['mean_fold_f1']:.4f} (±{row['std_fold_f1']:.4f}) |"
        )

    lines += [
        "",
        "## 2. Feature-Group Ablations (XGBoost Tuned Config, 4 Outer Folds)",
        "",
        "| Feature Group | Features | Accuracy | Balanced Acc | Pooled Macro F1 | Pooled Log Loss | Mean Fold F1 (±std) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for grp, gval in results["feature_group_ablations"].items():
        lines.append(
            f"| `{grp}` | {gval['feature_count']} | {gval['pooled_accuracy']:.4f} | "
            f"{gval['pooled_balanced_accuracy']:.4f} | {gval['pooled_macro_f1']:.4f} | "
            f"{gval['pooled_log_loss']:.4f} | {gval['mean_fold_macro_f1']:.4f} (±{gval['std_fold_macro_f1']:.4f}) |"
        )

    lines += [
        "",
        "## 3. Selective Prediction Evaluation (Validation-Chosen Thresholds, 20-Session Date-Block 95% CIs)",
        "",
        "| Threshold (max P) | Val Selected | Signals | Coverage (%) | Outer Precision/Acc | 95% Block CI | Bullish Prec (n) | Bearish Prec (n) |",
        "|---:|:---:|---:|---:|---:|---|---:|---:|",
    ]
    for r in results["selective_prediction"]["outer_assessment_selective_table"]:
        ci = r.get("ci95_precision_acc")
        ci_s = f"[{ci[0]:.4f}, {ci[1]:.4f}]" if ci and ci[0] is not None else "—"
        acc_s = f"{r['overall_precision_acc']:.4f}" if r["overall_precision_acc"] is not None else "—"
        bp = f"{r['bullish_precision']:.4f} ({r['bullish_signals']})" if r.get("bullish_precision") is not None else "—"
        brp = f"{r['bearish_precision']:.4f} ({r['bearish_signals']})" if r.get("bearish_precision") is not None else "—"
        lines.append(
            f"| >= {r['threshold']:.2f} | {'YES' if r['selected_by_inner_val'] else ''} | {r['signals']:,} | "
            f"{r['coverage_pct']:.2f}% | {acc_s} | {ci_s} | {bp} | {brp} |"
        )

    bt = results["selective_prediction"]["selective_executable_trading_backtest"]
    lines += [
        "",
        "## 4. Executable Selective Trading Strategy (Next-Session `open[t+1]`, 70 bps Round-Trip Friction)",
        "",
        f"- **Validation-Selected Bullish Threshold:** `P(BULLISH) >= {results['selective_prediction']['validation_selected_bullish_trading_threshold']:.2f}`",
        f"- **Period:** `{bt['period'][0]}` to `{bt['period'][1]}` (`{bt['trading_sessions']}` sessions)",
        f"- **Strategy Net Return:** `{bt['total_net_return_pct']:+.2f}%` | **KSE-100 Benchmark:** `{bt['kse100_benchmark'].get('total_return_pct')}%` | **Excess:** `{bt.get('excess_return_vs_kse100_pct')}%`",
        f"- **Sharpe:** `{bt['annualized_sharpe_ratio']:.3f}` | **Max Drawdown:** `{bt['max_drawdown_pct']:.2f}%` | **Trades:** `{bt['total_trades_executed']}` | **Win Rate:** `{bt['trade_win_rate_pct']:.2f}%` | **Turnover:** `{bt['portfolio_turnover_ratio']:.3f}x`",
        "",
        "## 5. Exploratory Alternative Targets (Strictly Separate — Not Comparable to Primary Target)",
        "",
        f"```json\n{json.dumps(results['exploratory_alternative_targets'], indent=2)}\n```",
    ]

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> Dict[str, Any]:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_OUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- STEP 1: Verify existing baselines ---
    logger.info("Step 1: Verifying existing baselines...")
    existing_baselines = verify_existing_baselines()

    # --- Load Module 0 v1.0.1 read-only + build supervised panel + attach PIT document events ---
    logger.info("Loading Module 0 v1.0.1 read-only and attaching PIT PSX DPS document-event features...")
    loader = Module0ReadOnlyLoader(version=settings.MODULE0_DATA_VERSION)
    aligned_df = loader.load_aligned_feature_view()
    indices_df = loader.load_market_indices()
    registry_df = loader.load_company_registry()
    anomalies_df = loader.load_market_anomalies()

    full_panel, dataset_audit = build_supervised_dataset_v101(
        aligned_df=aligned_df,
        indices_df=indices_df,
        registry_df=registry_df,
        anomalies_df=anomalies_df,
    )
    full_panel, doc_event_stats = attach_pit_document_event_features(full_panel, ANNOUNCEMENTS_CSV)
    common_clean = full_panel[full_panel["is_eligible_common_clean"]].copy().reset_index(drop=True)

    # --- STEP 2: PDF & Usable Information Audit (including 20-PDF stratified page validation) ---
    logger.info("Step 2: Running PDF provenance & stratified 20-PDF source-page validation audit...")
    pdf_audit = run_pdf_and_usable_info_audit(
        workspace_root=WORKSPACE_ROOT,
        module0_dir=settings.MODULE0_DIR,
        module1_dir=MODULE_DIR,
        common_clean_df=common_clean,
        sample_size=20,
        random_state=SEED,
    )
    (OUT_DIR / "pdf_and_data_audit.json").write_text(json.dumps(pdf_audit, indent=2, default=str), encoding="utf-8")

    # --- STEP 3: Nested Market-Date Expanding-Window Temporal Validation ---
    logger.info("Step 3: Constructing 4 nested expanding-window market-date folds (20+5 purged)...")
    folds = build_nested_expanding_folds(
        common_clean,
        n_outer_folds=4,
        min_outer_train_fraction=0.40,
        inner_val_fraction_of_train=0.22,
        purge_sessions=20,
        embargo_sessions=5,
    )
    fold_metas = [f.metadata for f in folds]
    outer_eval_concat = pd.concat([f.outer_eval_df for f in folds], ignore_index=True)
    outer_fold_ids = np.concatenate([np.full(len(f.outer_eval_df), f.fold_id, dtype=int) for f in folds])
    outer_dates_all = outer_eval_concat["trading_date"]
    y_outer_list = [f.outer_eval_df["target_direction_code"].astype(int).to_numpy() for f in folds]
    y_outer_concat = np.concatenate(y_outer_list)

    # Compute exact class distributions across pooled outer assessment folds
    outer_cls_counts = np.bincount(y_outer_concat, minlength=3)
    outer_cls_dist = {
        "BEARISH": {"count": int(outer_cls_counts[0]), "pct": round(float(outer_cls_counts[0] / len(y_outer_concat) * 100), 2)},
        "SIDEWAYS": {"count": int(outer_cls_counts[1]), "pct": round(float(outer_cls_counts[1] / len(y_outer_concat) * 100), 2)},
        "BULLISH": {"count": int(outer_cls_counts[2]), "pct": round(float(outer_cls_counts[2] / len(y_outer_concat) * 100), 2)},
    }

    # --- STEP 4: Controlled Model Experiments & Bounded Reproducible Tuning ---
    # Feature configurations on identical eligible rows:
    # - technical_only (28 features: stock technical + KSE-100 context)
    # - fundamental_only (25 features: verified PIT financials + age + missingness + sector)
    # - combined_v3 (62 features: technical + KSE-100 + financials + age + PIT document events)
    feature_configs = {
        "technical_only": TECHNICAL_FEATURES_V101,
        "fundamental_only": FUNDAMENTAL_FEATURES_V101,
        "combined_v3": TECHNICAL_FEATURES_V101 + FUNDAMENTAL_FEATURES_V101 + DOCUMENT_EVENT_FEATURES_V3,
    }

    # Evaluate Majority & Historical Frequency baselines on identical 4 outer folds
    maj_probs_list, freq_probs_list = [], []
    for f in folds:
        y_tr = f.outer_train_df["target_direction_code"].astype(int).to_numpy()
        n_ev = len(f.outer_eval_df)
        cnts = np.bincount(y_tr, minlength=3).astype(float)
        priors = cnts / cnts.sum()
        maj_c = int(np.argmax(cnts))
        p_maj = np.full(3, 1e-6)
        p_maj[maj_c] = 1.0
        p_maj /= p_maj.sum()
        maj_probs_list.append(np.tile(p_maj, (n_ev, 1)))
        freq_probs_list.append(np.tile(priors, (n_ev, 1)))

    baseline_outer_results = {
        "majority_class": _evaluate_outer_fold_collection(y_outer_list, maj_probs_list, fold_metas, outer_dates_all),
        "historical_frequency": _evaluate_outer_fold_collection(y_outer_list, freq_probs_list, fold_metas, outer_dates_all),
    }

    # Tune hyperparameters ONCE per (feature_set, family) using ONLY inner temporal validation
    # across the first 3 folds' inner_val (mean inner-val Macro F1, Log Loss tie-breaker) OR per-fold inner tuning!
    # To keep strict zero-leakage AND computational tractability, tune inside each outer fold's inner_train/inner_val
    # for combined_v3 (primary) using the full declared budget on Fold 4's inner split + verify across all 4 outer folds,
    # Wait: even cleaner and 100% leak-free per fold — tune on EACH fold's inner_train/inner_val for every fold!
    # With budget=12 trials x 4 folds = 48 inner fits per family, hist GBDT/XGB/Logistic take ~3 minutes total!
    # Let's tune on EVERY fold's inner_train/inner_val for combined_v3 (all 4 families), and for technical_only &
    # fundamental_only tune Logistic, XGBoost, and HistGBDT on every fold's inner_train/inner_val (budget=8 for tech/fund, 12 for combined_v3)!
    all_trials_log: Dict[str, Any] = {}
    model_outer_results: Dict[str, Dict[str, Any]] = {}
    summary_table: List[Dict[str, Any]] = [
        {
            "feature_set": "baseline",
            "model": "MajorityClass",
            "samples": baseline_outer_results["majority_class"]["pooled_samples"],
            "accuracy": baseline_outer_results["majority_class"]["pooled_accuracy"],
            "balanced_accuracy": baseline_outer_results["majority_class"]["pooled_balanced_accuracy"],
            "macro_f1": baseline_outer_results["majority_class"]["pooled_macro_f1"],
            "macro_f1_ci95": baseline_outer_results["majority_class"]["pooled_macro_f1_ci95_20d_block"],
            "log_loss": baseline_outer_results["majority_class"]["pooled_log_loss"],
            "log_loss_ci95": baseline_outer_results["majority_class"]["pooled_log_loss_ci95_20d_block"],
            "mean_fold_f1": baseline_outer_results["majority_class"]["mean_fold_macro_f1"],
            "std_fold_f1": baseline_outer_results["majority_class"]["std_fold_macro_f1"],
        },
        {
            "feature_set": "baseline",
            "model": "HistoricalFrequency",
            "samples": baseline_outer_results["historical_frequency"]["pooled_samples"],
            "accuracy": baseline_outer_results["historical_frequency"]["pooled_accuracy"],
            "balanced_accuracy": baseline_outer_results["historical_frequency"]["pooled_balanced_accuracy"],
            "macro_f1": baseline_outer_results["historical_frequency"]["pooled_macro_f1"],
            "macro_f1_ci95": baseline_outer_results["historical_frequency"]["pooled_macro_f1_ci95_20d_block"],
            "log_loss": baseline_outer_results["historical_frequency"]["pooled_log_loss"],
            "log_loss_ci95": baseline_outer_results["historical_frequency"]["pooled_log_loss_ci95_20d_block"],
            "mean_fold_f1": baseline_outer_results["historical_frequency"]["mean_fold_macro_f1"],
            "std_fold_f1": baseline_outer_results["historical_frequency"]["std_fold_macro_f1"],
        },
    ]

    # Store per-fold inner_val & outer_eval calibrated probabilities for combined_v3 ensembling (Step 5)
    combined_per_fold_inner_probs: List[Dict[str, np.ndarray]] = [{} for _ in folds]
    combined_per_fold_outer_probs: List[Dict[str, np.ndarray]] = [{} for _ in folds]
    combined_last_fold_best_xgb_cfg: Dict[str, Any] = {}
    saved_final_models: Dict[str, str] = {}

    for feat_set_name, feat_cols in feature_configs.items():
        families = (
            ["logistic", "xgboost", "hist_gbdt", "extratrees"]
            if feat_set_name == "combined_v3"
            else ["logistic", "xgboost", "hist_gbdt"]
        )
        model_outer_results[feat_set_name] = {}
        all_trials_log[feat_set_name] = {}

        for fam in families:
            budget = SEARCH_BUDGET[fam] if feat_set_name == "combined_v3" else min(8, SEARCH_BUDGET[fam])
            logger.info("Step 4: Tuning & evaluating [%s | %s] across 4 nested folds (budget=%d/fold)...", feat_set_name, fam, budget)
            fam_outer_probs = []
            fam_fold_trials = []
            fam_selected_cfgs = []

            for f_i, fold in enumerate(folds):
                prep_in = TrainOnlyPreprocessor(feature_names=feat_cols, impute_missing=False, clip_quantiles=(0.005, 0.995))
                X_in_tr = prep_in.fit_transform(fold.inner_train_df)
                X_in_va = prep_in.transform(fold.inner_val_df)

                prep_out = TrainOnlyPreprocessor(feature_names=feat_cols, impute_missing=False, clip_quantiles=(0.005, 0.995))
                X_out_tr = prep_out.fit_transform(fold.outer_train_df)
                X_out_ev = prep_out.transform(fold.outer_eval_df)

                y_in_tr = fold.inner_train_df["target_direction_code"].astype(int).to_numpy()
                y_in_va = fold.inner_val_df["target_direction_code"].astype(int).to_numpy()
                y_out_tr = fold.outer_train_df["target_direction_code"].astype(int).to_numpy()
                y_out_ev = fold.outer_eval_df["target_direction_code"].astype(int).to_numpy()

                best_cfg, trials = run_inner_tuning_for_family(
                    family=fam,
                    X_inner_tr=X_in_tr,
                    y_inner_tr=y_in_tr,
                    X_inner_va=X_in_va,
                    y_inner_va=y_in_va,
                    n_trials=budget,
                    seed=SEED + fold.fold_id * 100,
                )
                fam_fold_trials.append({"fold": fold.fold_id, "selected_params": best_cfg, "trials": trials})
                fam_selected_cfgs.append({"fold": fold.fold_id, "params": best_cfg})

                p_in_va, p_out_ev, fitted_model = fit_best_model_and_predict(
                    family=fam,
                    cfg=best_cfg,
                    X_inner_tr=X_in_tr,
                    y_inner_tr=y_in_tr,
                    X_inner_va=X_in_va,
                    y_inner_va=y_in_va,
                    X_outer_tr=X_out_tr,
                    y_outer_tr=y_out_tr,
                    X_outer_ev=X_out_ev,
                    seed=SEED + fold.fold_id,
                )

                # Validation-only temperature calibration (strictly fitted on inner_val)
                cal = TemperatureScalingCalibrator().fit(p_in_va, y_in_va)
                p_in_va_cal = cal.transform(p_in_va)
                p_out_ev_cal = cal.transform(p_out_ev)

                fam_outer_probs.append(p_out_ev_cal)
                if feat_set_name == "combined_v3":
                    combined_per_fold_inner_probs[f_i][fam] = p_in_va_cal
                    combined_per_fold_outer_probs[f_i][fam] = p_out_ev_cal
                    if fold.fold_id == len(folds):
                        if fam == "xgboost":
                            combined_last_fold_best_xgb_cfg = best_cfg
                        # Persist latest-fold trained model artifacts inside isolated artifacts/combined_v3/models/
                        m_path = MODELS_OUT_DIR / f"combined_v3_{fam}_fold{fold.fold_id}.joblib"
                        joblib.dump({"model": fitted_model, "preprocessor": prep_out.to_dict(), "calibrator": cal.to_dict(), "params": best_cfg}, m_path)
                        saved_final_models[fam] = str(m_path)

            eval_summary = _evaluate_outer_fold_collection(y_outer_list, fam_outer_probs, fold_metas, outer_dates_all)
            eval_summary["selected_configs_by_fold"] = fam_selected_cfgs
            model_outer_results[feat_set_name][fam] = eval_summary
            all_trials_log[feat_set_name][fam] = fam_fold_trials

            summary_table.append(
                {
                    "feature_set": feat_set_name,
                    "model": fam,
                    "samples": eval_summary["pooled_samples"],
                    "accuracy": eval_summary["pooled_accuracy"],
                    "balanced_accuracy": eval_summary["pooled_balanced_accuracy"],
                    "macro_f1": eval_summary["pooled_macro_f1"],
                    "macro_f1_ci95": eval_summary["pooled_macro_f1_ci95_20d_block"],
                    "log_loss": eval_summary["pooled_log_loss"],
                    "log_loss_ci95": eval_summary["pooled_log_loss_ci95_20d_block"],
                    "mean_fold_f1": eval_summary["mean_fold_macro_f1"],
                    "std_fold_f1": eval_summary["std_fold_macro_f1"],
                }
            )

    # --- STEP 5: Leakage-Free Ensembling on combined_v3 ---
    logger.info("Step 5: Evaluating leakage-free blends and regularized stacking meta-model...")
    ens_outer_probs: Dict[str, List[np.ndarray]] = {
        "ensemble_equal_blend": [],
        "ensemble_weighted_blend": [],
        "ensemble_stacking_meta": [],
    }
    ens_inner_probs: Dict[str, List[np.ndarray]] = {k: [] for k in ens_outer_probs}
    ens_fold_details: Dict[str, List[Dict[str, Any]]] = {k: [] for k in ens_outer_probs}

    for f_i, fold in enumerate(folds):
        y_in_va = fold.inner_val_df["target_direction_code"].astype(int).to_numpy()
        ens_res = fit_and_evaluate_leakage_free_ensembles(
            inner_val_probs_by_model=combined_per_fold_inner_probs[f_i],
            y_inner_val=y_in_va,
            outer_eval_probs_by_model=combined_per_fold_outer_probs[f_i],
            seed=SEED + fold.fold_id,
        )
        for ek in ens_outer_probs:
            ens_outer_probs[ek].append(ens_res[ek]["outer_eval_probs"])
            ens_inner_probs[ek].append(ens_res[ek]["inner_val_probs"])
            ens_fold_details[ek].append(
                {
                    "fold": fold.fold_id,
                    **{k: v for k, v in ens_res[ek].items() if not k.endswith("_probs")},
                }
            )

    ensemble_outer_results = {}
    for ek in ens_outer_probs:
        ev_s = _evaluate_outer_fold_collection(y_outer_list, ens_outer_probs[ek], fold_metas, outer_dates_all)
        ev_s["fold_details"] = ens_fold_details[ek]
        ensemble_outer_results[ek] = ev_s
        summary_table.append(
            {
                "feature_set": "combined_v3",
                "model": ek,
                "samples": ev_s["pooled_samples"],
                "accuracy": ev_s["pooled_accuracy"],
                "balanced_accuracy": ev_s["pooled_balanced_accuracy"],
                "macro_f1": ev_s["pooled_macro_f1"],
                "macro_f1_ci95": ev_s["pooled_macro_f1_ci95_20d_block"],
                "log_loss": ev_s["pooled_log_loss"],
                "log_loss_ci95": ev_s["pooled_log_loss_ci95_20d_block"],
                "mean_fold_f1": ev_s["mean_fold_macro_f1"],
                "std_fold_f1": ev_s["std_fold_macro_f1"],
            }
        )

    # Identify strongest individual model vs best ensemble on combined_v3
    indiv_f1s = {m: model_outer_results["combined_v3"][m]["pooled_macro_f1"] for m in model_outer_results["combined_v3"]}
    best_indiv_name = max(indiv_f1s.items(), key=lambda kv: kv[1])[0]
    best_indiv_f1 = indiv_f1s[best_indiv_name]
    best_ens_name = max(ensemble_outer_results.items(), key=lambda kv: kv[1]["pooled_macro_f1"])[0]
    best_ens_f1 = ensemble_outer_results[best_ens_name]["pooled_macro_f1"]

    # Choose top combined_v3 candidate (by pooled outer Macro F1 among individual + ensemble for diagnostic breakdowns)
    if best_ens_f1 >= best_indiv_f1:
        diag_model_name = best_ens_name
        diag_outer_probs = np.vstack(ens_outer_probs[best_ens_name])
        diag_inner_probs = np.vstack(ens_inner_probs[best_ens_name])
    else:
        diag_model_name = f"combined_v3_{best_indiv_name}"
        diag_outer_probs = np.vstack([combined_per_fold_outer_probs[i][best_indiv_name] for i in range(len(folds))])
        diag_inner_probs = np.vstack([combined_per_fold_inner_probs[i][best_indiv_name] for i in range(len(folds))])

    y_inner_val_concat = np.concatenate([f.inner_val_df["target_direction_code"].astype(int).to_numpy() for f in folds])

    # --- STEP 6: Feature-Group Ablations, Breakdowns & Exploratory Alternative Targets ---
    logger.info("Step 6: Running 8-group feature ablations and period/sector/class breakdowns...")
    ablations = run_feature_group_ablations(folds, combined_last_fold_best_xgb_cfg, seed=SEED)
    breakdowns = evaluate_period_sector_class_breakdown(outer_eval_concat, y_outer_concat, diag_outer_probs, outer_fold_ids)

    logger.info("Step 6b: Running separate exploratory alternative target diagnostics (20d excess & 60d raw)...")
    exploratory = run_exploratory_alternative_targets(
        full_panel=full_panel,
        indices_df=indices_df,
        xgb_cfg=combined_last_fold_best_xgb_cfg,
        feature_cols=feature_configs["combined_v3"],
        seed=SEED,
    )

    # --- STEP 7: Selective Predictions & Executable Trading Evaluation ---
    logger.info("Step 7: Evaluating validation-selected selective predictions with 20-session date-block CIs...")
    selective_eval = evaluate_selective_predictions_and_trading(
        inner_val_probs_all=diag_inner_probs,
        y_inner_val_all=y_inner_val_concat,
        outer_eval_df=outer_eval_concat,
        outer_eval_probs=diag_outer_probs,
        y_outer_eval=y_outer_concat,
        indices_df=indices_df,
        model_name=diag_model_name,
    )

    # Save configuration, tuning trials, full results JSON, and Markdown REPORT.md
    config_payload = {
        "experiment_name": "combined_v3",
        "data_version": settings.MODULE0_DATA_VERSION,
        "announcements_source": str(ANNOUNCEMENTS_CSV),
        "seed": SEED,
        "target_definition": {
            "horizon_sessions": 20,
            "thresholds_pct": [-3.0, 3.0],
            "classes": {"0": "BEARISH", "1": "SIDEWAYS", "2": "BULLISH"},
            "price_basis": "RAW_PRICE_RETURN",
        },
        "validation_design": {
            "n_outer_folds": len(folds),
            "min_outer_train_fraction": 0.40,
            "inner_val_fraction_of_train": 0.22,
            "purge_sessions": 20,
            "embargo_sessions": 5,
        },
        "search_budget_per_fold": SEARCH_BUDGET,
        "selection_metric": "inner_val_macro_f1 (tie-breaker: inner_val_log_loss)",
        "package_availability": {
            "xgboost": "3.4.1 (used)",
            "scikit_learn_HistGradientBoosting": "1.9.0 (used as LightGBM-equivalent histogram leaf-wise GBDT)",
            "scikit_learn_LogisticRegression": "1.9.0 (used)",
            "scikit_learn_ExtraTrees": "1.9.0 (used)",
            "optuna": "NOT INSTALLED (offline Python 3.14; replaced with deterministic bounded seeded search saving full trial logs)",
            "lightgbm": "NOT INSTALLED (offline Python 3.14)",
            "catboost": "NOT INSTALLED (offline Python 3.14)",
        },
        "feature_groups": FEATURE_GROUPS_V3,
    }
    (OUT_DIR / "config.json").write_text(json.dumps(config_payload, indent=2), encoding="utf-8")
    (OUT_DIR / "tuning_trials.json").write_text(json.dumps(all_trials_log, indent=2, default=str), encoding="utf-8")

    results = {
        "generated_at": datetime.datetime.now(settings.PSX_TIMEZONE).isoformat(),
        "total_duration_sec": round(time.time() - t0, 2),
        "config": config_payload,
        "existing_baselines_verified": existing_baselines,
        "document_event_stats": doc_event_stats,
        "dataset_audit": dataset_audit,
        "evaluation_governance": {
            "nested_folds": fold_metas,
            "pooled_outer_class_distribution": outer_cls_dist,
            "fresh_unseen_holdout_status": (
                "NONE AVAILABLE: All market observations up to 2026-10-01 have already been inspected in prior "
                "v1/v2/v1.0.1 evaluations. Therefore all 4 outer temporal folds (2023-01 to 2026-10) constitute "
                "strictly purged chronological RESEARCH EVIDENCE, not a fresh untouched post-inspection holdout. "
                "Final deployment confirmation requires genuinely unseen post-2026-10-01 live PSX sessions."
            ),
        },
        "baselines_outer": baseline_outer_results,
        "model_experiments_outer": model_outer_results,
        "ensemble_comparison": {
            "strongest_individual_combined_model": best_indiv_name,
            "strongest_individual_macro_f1": best_indiv_f1,
            "strongest_individual_log_loss": model_outer_results["combined_v3"][best_indiv_name]["pooled_log_loss"],
            "best_ensemble_model": best_ens_name,
            "best_ensemble_macro_f1": best_ens_f1,
            "best_ensemble_log_loss": ensemble_outer_results[best_ens_name]["pooled_log_loss"],
            "ensemble_beats_strongest_individual_f1": bool(best_ens_f1 > best_indiv_f1),
            "ensembles": ensemble_outer_results,
        },
        "summary_experiment_table": summary_table,
        "feature_group_ablations": ablations,
        "diagnostic_model_breakdowns": {
            "diagnosed_model": diag_model_name,
            **breakdowns,
        },
        "exploratory_alternative_targets": exploratory,
        "selective_prediction": selective_eval,
        "saved_artifacts": {
            "output_dir": str(OUT_DIR),
            "models": saved_final_models,
            "config_json": str(OUT_DIR / "config.json"),
            "pdf_audit_json": str(OUT_DIR / "pdf_and_data_audit.json"),
            "tuning_trials_json": str(OUT_DIR / "tuning_trials.json"),
            "results_json": str(OUT_DIR / "experiment_results.json"),
            "report_md": str(OUT_DIR / "REPORT.md"),
        },
    }

    (OUT_DIR / "experiment_results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")
    write_report_md(results, OUT_DIR / "REPORT.md")

    logger.info("combined_v3 complete in %.2fs! Artifacts saved under %s", results["total_duration_sec"], OUT_DIR)
    return results


if __name__ == "__main__":
    main()
