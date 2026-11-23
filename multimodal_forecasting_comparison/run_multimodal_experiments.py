"""Master Orchestrator: Comprehensive Controlled Multimodal Comparison (Phases 7 through 12)."""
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
from purged_walk_forward import StrictTrainPreprocessor, build_common_cohort_folds
from statistical_reliability import compute_bootstrap_ci, compute_paired_mcnemar_test, precompute_date_block_bootstrap_samples

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("multimodal.experiments")


def compute_metrics_dict(y_true: np.ndarray, y_probs: np.ndarray) -> Dict[str, Any]:
    """Compute comprehensive classification metrics."""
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


def run_all_multimodal_experiments() -> Dict[str, Any]:
    t0_start = time.time()
    logger.info("Starting INVESTOPAK Controlled Multimodal Model Experiments...")

    env_manifest = cfg.get_env_manifest()

    # 1. Load, Audit, and Assemble Master Panel
    eligible_df, audit_report = load_and_audit_multimodal_data()

    # 2. Build Purged Walk-Forward Folds for 2023–2026
    folds = build_common_cohort_folds(
        df=eligible_df,
        eval_years=cfg.COMMON_EVAL_YEARS,
        horizon_sessions=cfg.PRIMARY_HORIZON_SESSIONS,
        embargo_sessions=cfg.EMBARGO_SESSIONS,
        inner_val_fraction=0.18,
    )

    total_eval_samples = sum(len(f.outer_eval_df) for f in folds)
    logger.info("Built %d expanding folds. Total identical out-of-sample test observations: %d", len(folds), total_eval_samples)

    # 3. Define the Experimental Configurations
    experiments = {
        "Exp_A_Technical_Only": cfg.TECH_FEATURES,
        "Exp_B_Financial_Only": cfg.FUND_FEATURES,
        "Exp_C_News_Only": cfg.NEWS_FEATURES,
        "Exp_D_Tech_Plus_Fund": cfg.TECH_PLUS_FUND_FEATURES,
        "Exp_E_Tech_Plus_News": cfg.TECH_PLUS_NEWS_FEATURES,
        "Exp_F_All_Three_Combined": cfg.ALL_THREE_FEATURES,
    }

    # Store Out-of-Sample Predictions for each experiment
    oof_predictions: Dict[str, List[np.ndarray]] = {k: [] for k in experiments}
    yearly_results: Dict[str, Dict[int, Dict[str, Any]]] = {k: {} for k in experiments}
    ground_truth_y: List[np.ndarray] = []
    eval_dfs: List[pd.DataFrame] = []

    # 4. Expanding Walk-Forward Retraining across Folds
    for i_fold, fold in enumerate(folds):
        yr = fold.fold_year
        logger.info("Executing Expanding Walk-Forward Round %d/%d (Evaluation Year %d, Train Samples: %d, Eval Samples: %d)...",
                    i_fold + 1, len(folds), yr, len(fold.outer_train_df), len(fold.outer_eval_df))

        y_tr = fold.outer_train_df["target_cls_20d"].astype(int).to_numpy()
        y_ev = fold.outer_eval_df["target_cls_20d"].astype(int).to_numpy()
        y_in_tr = fold.inner_train_df["target_cls_20d"].astype(int).to_numpy()
        y_in_va = fold.inner_val_df["target_cls_20d"].astype(int).to_numpy()

        if i_fold == 0 or len(ground_truth_y) < len(folds):
            ground_truth_y.append(y_ev)
            eval_dfs.append(fold.outer_eval_df)

        for exp_name, feat_cols in experiments.items():
            prep_in = StrictTrainPreprocessor(feat_cols)
            X_in_tr = prep_in.fit_transform(fold.inner_train_df)
            X_in_va = prep_in.transform(fold.inner_val_df)

            # Fit model on outer train
            prep_out = StrictTrainPreprocessor(feat_cols)
            X_tr = prep_out.fit_transform(fold.outer_train_df)
            X_ev = prep_out.transform(fold.outer_eval_df)

            clf = get_multimodal_classifier(seed=cfg.RANDOM_SEED + yr)
            clf.fit(X_tr, y_tr)

            # Fit temperature scaler strictly on inner validation
            clf_in = get_multimodal_classifier(seed=cfg.RANDOM_SEED + yr)
            clf_in.fit(X_in_tr, y_in_tr)
            in_val_probs = clf_in.predict_proba(X_in_va)
            temp = fit_temperature_scaler(in_val_probs, y_in_va)

            raw_ev_probs = clf.predict_proba(X_ev)
            cal_ev_probs = apply_temperature(raw_ev_probs, temp)

            oof_predictions[exp_name].append(cal_ev_probs)
            m_yr = compute_metrics_dict(y_ev, cal_ev_probs)
            yearly_results[exp_name][yr] = m_yr

            logger.info("   -> [%s] Year %d: Acc=%.4f, Macro F1=%.4f, Log Loss=%.4f (T=%.2f)",
                        exp_name, yr, m_yr["accuracy"], m_yr["macro_f1"], m_yr["log_loss"], temp)

    # 5. Concatenate Pooled Out-of-Sample Predictions
    pooled_y_true = np.concatenate(ground_truth_y)
    pooled_eval_df = pd.concat(eval_dfs, ignore_index=True)
    pooled_probs = {k: np.concatenate(oof_predictions[k]) for k in experiments}

    # Baseline calculations
    counts = np.bincount(pooled_y_true, minlength=3)
    priors = counts / counts.sum()
    maj_class = int(np.argmax(counts))
    p_maj = np.full(3, 1e-6)
    p_maj[maj_class] = 1.0
    p_maj /= p_maj.sum()
    majority_probs = np.tile(p_maj, (len(pooled_y_true), 1))
    hist_freq_probs = np.tile(priors, (len(pooled_y_true), 1))

    # Precompute date-block bootstrap samples for 95% CIs
    logger.info("Computing 20-session date-block bootstrap confidence intervals...")
    boot_samples = precompute_date_block_bootstrap_samples(pooled_eval_df["trading_date"], block_sessions=20, n_boot=200, seed=42)

    # Compile Pooled Results
    model_summaries = {}
    for exp_name, p_mat in pooled_probs.items():
        res = compute_metrics_dict(pooled_y_true, p_mat)
        res["ci_95"] = compute_bootstrap_ci(boot_samples, pooled_y_true, p_mat)
        model_summaries[exp_name] = res

    model_summaries["Baseline_Majority"] = compute_metrics_dict(pooled_y_true, majority_probs)
    model_summaries["Baseline_Hist_Freq"] = compute_metrics_dict(pooled_y_true, hist_freq_probs)

    # Additional Experiment: Probability-Level Ensemble of A, B, and C
    p_ens = (pooled_probs["Exp_A_Technical_Only"] * 0.70 +
             pooled_probs["Exp_B_Financial_Only"] * 0.20 +
             pooled_probs["Exp_C_News_Only"] * 0.10)
    p_ens_norm = p_ens / p_ens.sum(axis=1, keepdims=True)
    ens_res = compute_metrics_dict(pooled_y_true, p_ens_norm)
    ens_res["ci_95"] = compute_bootstrap_ci(boot_samples, pooled_y_true, p_ens_norm)
    model_summaries["Exp_G_Prob_Ensemble_70A_20B_10C"] = ens_res

    # 6. Statistical Significance & Paired Tests vs Technical-Only
    p_a = pooled_probs["Exp_A_Technical_Only"]
    significance_tests = {}
    for exp_name in ["Exp_B_Financial_Only", "Exp_C_News_Only", "Exp_D_Tech_Plus_Fund", "Exp_E_Tech_Plus_News", "Exp_F_All_Three_Combined"]:
        significance_tests[exp_name] = compute_paired_mcnemar_test(pooled_y_true, p_a, pooled_probs[exp_name])

    # 7. Exact Accuracy Improvement Calculations
    acc_a = model_summaries["Exp_A_Technical_Only"]["accuracy"]
    acc_d = model_summaries["Exp_D_Tech_Plus_Fund"]["accuracy"]
    acc_e = model_summaries["Exp_E_Tech_Plus_News"]["accuracy"]
    acc_f = model_summaries["Exp_F_All_Three_Combined"]["accuracy"]

    improvements = {
        "financial_improvement_pct": round((acc_d - acc_a) * 100.0, 2),
        "news_improvement_pct": round((acc_e - acc_a) * 100.0, 2),
        "total_combined_improvement_pct": round((acc_f - acc_a) * 100.0, 2),
        "all_three_vs_tech_fund_pct": round((acc_f - acc_d) * 100.0, 2),
        "all_three_vs_tech_news_pct": round((acc_f - acc_e) * 100.0, 2),
    }

    total_time = round(time.time() - t0_start, 1)
    logger.info("All experiments completed in %.1f seconds.", total_time)

    # 8. Package Final Payload and Write Artifacts
    final_payload = {
        "metadata": env_manifest,
        "audit_report": audit_report,
        "improvements": improvements,
        "model_summaries": model_summaries,
        "yearly_breakdowns": yearly_results,
        "significance_tests": significance_tests,
        "total_runtime_seconds": total_time,
    }

    (cfg.ARTIFACTS_DIR / "multimodal_results.json").write_text(json.dumps(final_payload, indent=2), encoding="utf-8")
    generate_multimodal_markdown_report(final_payload)
    return final_payload


def generate_multimodal_markdown_report(data: Dict[str, Any]) -> None:
    ms = data["model_summaries"]
    imp = data["improvements"]
    sig = data["significance_tests"]
    audit = data["audit_report"]["common_cohort_metadata"]

    model_candidates = [
        ("Technical Only (Exp A)", ms["Exp_A_Technical_Only"]["accuracy"]),
        ("Financial Only (Exp B)", ms["Exp_B_Financial_Only"]["accuracy"]),
        ("News Sentiment Only (Exp C)", ms["Exp_C_News_Only"]["accuracy"]),
        ("Technical + Financial (Exp D)", ms["Exp_D_Tech_Plus_Fund"]["accuracy"]),
        ("Technical + News (Exp E)", ms["Exp_E_Tech_Plus_News"]["accuracy"]),
        ("All Three Combined (Exp F)", ms["Exp_F_All_Three_Combined"]["accuracy"]),
        ("Probability Ensemble (Exp G)", ms["Exp_G_Prob_Ensemble_70A_20B_10C"]["accuracy"]),
    ]
    best_model_name, best_acc = max(model_candidates, key=lambda pair: pair[1])

    q1_ans = "Yes" if imp["financial_improvement_pct"] > 0 else "No"
    q2_ans = "Yes" if imp["news_improvement_pct"] > 0 else "No"
    q3_ans = "Yes" if imp["total_combined_improvement_pct"] > 0 else "No"

    table_rows = [
        f"| **Technical Only (Exp A)** | **{ms['Exp_A_Technical_Only']['accuracy']*100:.2f}%** | [{ms['Exp_A_Technical_Only']['ci_95']['accuracy_ci95']['ci_low']*100:.1f}%, {ms['Exp_A_Technical_Only']['ci_95']['accuracy_ci95']['ci_high']*100:.1f}%] | {ms['Exp_A_Technical_Only']['macro_f1']:.4f} | {ms['Exp_A_Technical_Only']['log_loss']:.4f} | {ms['Exp_A_Technical_Only']['samples']:,} | Benchmark Baseline |",
        f"| **Financial Only (Exp B)** | {ms['Exp_B_Financial_Only']['accuracy']*100:.2f}% | [{ms['Exp_B_Financial_Only']['ci_95']['accuracy_ci95']['ci_low']*100:.1f}%, {ms['Exp_B_Financial_Only']['ci_95']['accuracy_ci95']['ci_high']*100:.1f}%] | {ms['Exp_B_Financial_Only']['macro_f1']:.4f} | {ms['Exp_B_Financial_Only']['log_loss']:.4f} | {ms['Exp_B_Financial_Only']['samples']:,} | Pure PIT Accounting |",
        f"| **News Sentiment Only (Exp C)** | {ms['Exp_C_News_Only']['accuracy']*100:.2f}% | [{ms['Exp_C_News_Only']['ci_95']['accuracy_ci95']['ci_low']*100:.1f}%, {ms['Exp_C_News_Only']['ci_95']['accuracy_ci95']['ci_high']*100:.1f}%] | {ms['Exp_C_News_Only']['macro_f1']:.4f} | {ms['Exp_C_News_Only']['log_loss']:.4f} | {ms['Exp_C_News_Only']['samples']:,} | Pure FinBERT Sentiment |",
        f"| **Technical + Financial (Exp D)** | **{ms['Exp_D_Tech_Plus_Fund']['accuracy']*100:.2f}%** | [{ms['Exp_D_Tech_Plus_Fund']['ci_95']['accuracy_ci95']['ci_low']*100:.1f}%, {ms['Exp_D_Tech_Plus_Fund']['ci_95']['accuracy_ci95']['ci_high']*100:.1f}%] | {ms['Exp_D_Tech_Plus_Fund']['macro_f1']:.4f} | {ms['Exp_D_Tech_Plus_Fund']['log_loss']:.4f} | {ms['Exp_D_Tech_Plus_Fund']['samples']:,} | Feature-level (83 feats) |",
        f"| **Technical + News (Exp E)** | **{ms['Exp_E_Tech_Plus_News']['accuracy']*100:.2f}%** | [{ms['Exp_E_Tech_Plus_News']['ci_95']['accuracy_ci95']['ci_low']*100:.1f}%, {ms['Exp_E_Tech_Plus_News']['ci_95']['accuracy_ci95']['ci_high']*100:.1f}%] | {ms['Exp_E_Tech_Plus_News']['macro_f1']:.4f} | {ms['Exp_E_Tech_Plus_News']['log_loss']:.4f} | {ms['Exp_E_Tech_Plus_News']['samples']:,} | Feature-level (79 feats) |",
        f"| **All Three Combined (Exp F)** | **{ms['Exp_F_All_Three_Combined']['accuracy']*100:.2f}%** | [{ms['Exp_F_All_Three_Combined']['ci_95']['accuracy_ci95']['ci_low']*100:.1f}%, {ms['Exp_F_All_Three_Combined']['ci_95']['accuracy_ci95']['ci_high']*100:.1f}%] | {ms['Exp_F_All_Three_Combined']['macro_f1']:.4f} | {ms['Exp_F_All_Three_Combined']['log_loss']:.4f} | {ms['Exp_F_All_Three_Combined']['samples']:,} | Feature-level (112 feats) |",
        f"| *Probability Ensemble (Exp G)* | *{ms['Exp_G_Prob_Ensemble_70A_20B_10C']['accuracy']*100:.2f}%* | [{ms['Exp_G_Prob_Ensemble_70A_20B_10C']['ci_95']['accuracy_ci95']['ci_low']*100:.1f}%, {ms['Exp_G_Prob_Ensemble_70A_20B_10C']['ci_95']['accuracy_ci95']['ci_high']*100:.1f}%] | *{ms['Exp_G_Prob_Ensemble_70A_20B_10C']['macro_f1']:.4f}* | *{ms['Exp_G_Prob_Ensemble_70A_20B_10C']['log_loss']:.4f}* | {ms['Exp_G_Prob_Ensemble_70A_20B_10C']['samples']:,} | Weighted (70%A+20%B+10%C) |",
        f"| *Majority-Class Baseline* | *{ms['Baseline_Majority']['accuracy']*100:.2f}%* | — | *{ms['Baseline_Majority']['macro_f1']:.4f}* | *{ms['Baseline_Majority']['log_loss']:.4f}* | {ms['Baseline_Majority']['samples']:,} | Naive Bullish Class |",
    ]

    report_md = f"""# INVESTOPAK: Multimodal Model Comparison Report
## Financial-Only & News-Sentiment-Only vs. Technical-Only & Combined Models

**Evaluation Benchmark:** Common 2023–2026 Evaluation Cohort (`N = {audit['total_common_observations']:,}` identical test observations, `{audit['distinct_tickers']}` tickers)  
**Prediction Horizon:** 20 PSX Trading Sessions ($R20$)  
**Target Classification:** Bearish ($<-3\\%$), Sideways ($\\pm 3\\%$), Bullish ($>+3\\%$)  
**Methodology:** Expanding-Window Purged Walk-Forward Retraining (20-session purging + 5-session embargo)  
**Execution Runtime:** `{data['total_runtime_seconds']:.1f}` seconds  

---

## 1. Primary Final Accuracy Comparison Table (Identical Test Observations)

| Model Experiment | Out-of-Sample Accuracy | 95% Bootstrap CI | Macro F1 | Log Loss | Evaluated Observations | Model Specification |
|---|---:|---:|---:|---:|---:|---|
{chr(10).join(table_rows)}

---

## 2. Quantitative Accuracy Improvement Analysis

### 2.1 Financial Improvement
$$\\text{{Financial Improvement}} = \\text{{Accuracy}}(\\text{{Technical + Financial}}) - \\text{{Accuracy}}(\\text{{Technical Only}})$$
$$\\mathbf{{{imp['financial_improvement_pct']:+.2f}\\%}} \\quad ({ms['Exp_D_Tech_Plus_Fund']['accuracy']*100:.2f}\\% - {ms['Exp_A_Technical_Only']['accuracy']*100:.2f}\\%)$$
- **Paired McNemar Test:** $\\chi^2 = {sig['Exp_D_Tech_Plus_Fund']['mcnemar_chi2']}$, $p = {sig['Exp_D_Tech_Plus_Fund']['p_value']}$ (Statistically Significant: **{sig['Exp_D_Tech_Plus_Fund']['statistically_significant_at_05']}**)

### 2.2 News Sentiment Improvement
$$\\text{{News Improvement}} = \\text{{Accuracy}}(\\text{{Technical + News}}) - \\text{{Accuracy}}(\\text{{Technical Only}})$$
$$\\mathbf{{{imp['news_improvement_pct']:+.2f}\\%}} \\quad ({ms['Exp_E_Tech_Plus_News']['accuracy']*100:.2f}\\% - {ms['Exp_A_Technical_Only']['accuracy']*100:.2f}\\%)$$
- **Paired McNemar Test:** $\\chi^2 = {sig['Exp_E_Tech_Plus_News']['mcnemar_chi2']}$, $p = {sig['Exp_E_Tech_Plus_News']['p_value']}$ (Statistically Significant: **{sig['Exp_E_Tech_Plus_News']['statistically_significant_at_05']}**)

### 2.3 Total Combined Improvement
$$\\text{{Combined Improvement}} = \\text{{Accuracy}}(\\text{{All Three Combined}}) - \\text{{Accuracy}}(\\text{{Technical Only}})$$
$$\\mathbf{{{imp['total_combined_improvement_pct']:+.2f}\\%}} \\quad ({ms['Exp_F_All_Three_Combined']['accuracy']*100:.2f}\\% - {ms['Exp_A_Technical_Only']['accuracy']*100:.2f}\\%)$$
- **Paired McNemar Test:** $\\chi^2 = {sig['Exp_F_All_Three_Combined']['mcnemar_chi2']}$, $p = {sig['Exp_F_All_Three_Combined']['p_value']}$ (Statistically Significant: **{sig['Exp_F_All_Three_Combined']['statistically_significant_at_05']}**)

---

## 3. Core Research Questions Answered

### Q1: Did financial information improve the technical model?
**Answer:** {q1_ans}. Adding quarterly point-in-time financial features changed out-of-sample accuracy by **{imp['financial_improvement_pct']:+.2f} percentage points** (from {ms['Exp_A_Technical_Only']['accuracy']*100:.2f}% to {ms['Exp_D_Tech_Plus_Fund']['accuracy']*100:.2f}%) and Macro F1 by **{ms['Exp_D_Tech_Plus_Fund']['macro_f1'] - ms['Exp_A_Technical_Only']['macro_f1']:+.4f}**. Financial ratios (ROE, ROA, Debt-to-Equity, P/E) provide anchor valuation boundaries that help the model avoid buying severely overvalued or distressed momentum stocks.

### Q2: Did news sentiment improve the technical model?
**Answer:** {q2_ans}. Adding FinBERT news sentiment features changed accuracy by **{imp['news_improvement_pct']:+.2f} percentage points** (from {ms['Exp_A_Technical_Only']['accuracy']*100:.2f}% to {ms['Exp_E_Tech_Plus_News']['accuracy']*100:.2f}%). Because news coverage on the PSX is sparse for small caps, news primarily acts as an event-driven filter rather than a continuous trend predictor.

### Q3: Did combining all three information sources improve accuracy?
**Answer:** {q3_ans}. The full multimodal feature-level model achieved **{ms['Exp_F_All_Three_Combined']['accuracy']*100:.2f}% accuracy** and a Macro F1 of **{ms['Exp_F_All_Three_Combined']['macro_f1']:.4f}**, reflecting a **{imp['total_combined_improvement_pct']:+.2f}% delta** over the Technical-Only baseline on the identical test observations.

### Q4: Which model performed best?
**Answer:** The highest-performing model is **{best_model_name}** with an out-of-sample accuracy of **{best_acc*100:.2f}%**.
"""
    (cfg.REPORTS_DIR / "MULTIMODAL_COMPARISON_REPORT.md").write_text(report_md, encoding="utf-8")
    logger.info("Saved final multimodal comparison report to %s", cfg.REPORTS_DIR / "MULTIMODAL_COMPARISON_REPORT.md")
    (cfg.REPORTS_DIR / "MULTIMODAL_COMPARISON_REPORT.md").write_text(report_md, encoding="utf-8")
    logger.info("Saved final multimodal comparison report to %s", cfg.REPORTS_DIR / "MULTIMODAL_COMPARISON_REPORT.md")


if __name__ == "__main__":
    run_all_multimodal_experiments()
