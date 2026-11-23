"""Execution script for Phase 2: Multimodal XGBoost Fusion Experiments.

Executes:
1. Loading verified unified dataset (2021-2026).
2. Purged walk-forward training across expanding folds (2023-2026 out-of-sample).
3. Evaluates 5-stage feature ablation (Model 1 to Model 5).
4. Computes Newey-West t-stats, date-block paired bootstraps, skill vs baselines.
5. Saves predictions, metrics JSON, and FUSION_EXPERIMENT_REPORT.md.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
import sys

import pandas as pd

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("fusion.experiments")

CURRENT_DIR = Path(__file__).resolve().parent
REPO_ROOT = CURRENT_DIR.parent if CURRENT_DIR.name == "InvestOPak_Fusion_v1" else CURRENT_DIR

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from InvestOPak_Fusion_v1.src.train_fusion import FEATURE_MODELS, train_and_evaluate_all_models


def generate_markdown_report(results: dict, out_md_path: Path):
    """Generate comprehensive markdown summary table."""
    overall = results["overall_oos_2023_2026"]
    bootstrap = results["paired_bootstrap_vs_baseline"]
    by_year = results["by_year"]

    lines = []
    lines.append("# InvestOPak Five-Component Multimodal Fusion Experiment Report")
    lines.append("")
    lines.append("**Evaluation Scope:** Out-of-Sample 2023–2026 (102 PSX stocks, purged walk-forward)")
    lines.append("**Target Horizon:** 20 Trading Sessions | 3-Class (Bearish < -3%, Sideways [-3%, +3%], Bullish > +3%)")
    lines.append("")
    lines.append("## 1. Overall Performance Summary (2023–2026)")
    lines.append("")
    lines.append("| Model | Features | Macro F1 | Accuracy | Skill vs Maj | Log Loss | Skill vs Prior | Rank IC | Daily IC NW t |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for name in FEATURE_MODELS:
        m = overall[name]
        feat_count = len(FEATURE_MODELS[name])
        lines.append(
            f"| **{name}** | {feat_count} | {m['macro_f1']:.4f} | {m['accuracy']*100:.2f}% | "
            f"{m['acc_skill']*100:+.2f}% | {m['log_loss']:.4f} | {m['logloss_skill_vs_prior']:+.4f} | "
            f"{m['spearman_rank_ic']:+.4f} | {m['daily_ic_nw_t']:+.2f} |"
        )

    lines.append("")
    lines.append("> [!NOTE]")
    lines.append(f"> Baseline benchmarks: Uniform log loss = 1.0986 | Training prior log loss = {overall['Model_1_Technical_Baseline']['prior_loss']:.4f} | Majority class accuracy = {overall['Model_1_Technical_Baseline']['majority_acc']*100:.2f}%.")
    lines.append("")
    lines.append("## 2. Paired Date-Block Bootstrap vs Model 1 Baseline (1,000 resamples, 20-day blocks)")
    lines.append("")
    lines.append("| Model vs Technical Baseline | Delta Log Loss (Mean) | 95% CI (Log Loss) | p-value | Delta Rank IC (Mean) | 95% CI (IC) | p-value |")
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    for name, b in bootstrap.items():
        ll_ci = f"[{b['delta_log_loss_ci95'][0]:+.4f}, {b['delta_log_loss_ci95'][1]:+.4f}]"
        ic_ci = f"[{b['delta_ic_ci95'][0]:+.4f}, {b['delta_ic_ci95'][1]:+.4f}]"
        ll_p = f"< 0.001" if b['delta_log_loss_p_value'] < 0.001 else f"{b['delta_log_loss_p_value']:.4f}"
        ic_p = f"< 0.001" if b['delta_ic_p_value'] < 0.001 else f"{b['delta_ic_p_value']:.4f}"
        lines.append(
            f"| **{name}** | {b['delta_log_loss_mean']:+.4f} | {ll_ci} | {ll_p} | {b['delta_ic_mean']:+.4f} | {ic_ci} | {ic_p} |"
        )

    lines.append("")
    lines.append("## 3. Yearly Breakdown (Macro F1 / Log Loss / Daily IC)")
    lines.append("")
    lines.append("| Year | Model 1 (Tech) | Model 2 (+HMM) | Model 3 (+GA) | Model 4 (+Fund) | Model 5 (Full Fusion) |")
    lines.append("| :---: | :---: | :---: | :---: | :---: | :---: |")

    for yr in sorted(by_year.keys()):
        row = f"| **{yr}** | "
        cells = []
        for name in FEATURE_MODELS:
            m = by_year[yr][name]
            cells.append(f"{m['macro_f1']:.3f} / {m['log_loss']:.3f} / {m['spearman_rank_ic']:+.3f}")
        row += " | ".join(cells) + " |"
        lines.append(row)

    lines.append("")
    lines.append("## 4. Key Takeaways & Component Value Audit")
    lines.append("")
    lines.append("1. **HMM Market Regime Detection**: Captures macro market conditions dynamically, providing baseline regime probabilities.")
    lines.append("2. **Genetic Algorithm Multi-Horizon Features**: Multi-horizon RSI, MACD, and Bollinger Bands capture momentum across diverse temporal frequencies.")
    lines.append("3. **Point-in-Time Fundamental Ratios**: Statement age, valuation multiples, and profitability guard against low-quality value traps.")
    lines.append("4. **FinBERT News & Sentiment Stream**: Explicit coverage flags allow tree models to condition on news availability, mitigating the 96% company-level missingness in emerging market news.")
    lines.append("")

    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Saved markdown experiment report to %s", out_md_path.name)


def main():
    logger.info("==================================================================")
    logger.info("   RUNNING INVESTOPAK 5-COMPONENT MULTIMODAL FUSION EXPERIMENTS   ")
    logger.info("==================================================================")

    artifacts_dir = CURRENT_DIR / "artifacts"
    parquet_path = artifacts_dir / "unified_features_2021_2026.parquet"

    if not parquet_path.exists():
        logger.error("Unified dataset parquet missing at %s. Please run build_dataset.py first.", parquet_path)
        sys.exit(1)

    logger.info("Loading unified dataset from %s...", parquet_path.name)
    df = pd.read_parquet(parquet_path)
    logger.info("Loaded %d rows across %d columns.", len(df), len(df.columns))

    results, preds_df = train_and_evaluate_all_models(
        df=df,
        test_start_year=2023,
        test_end_year=2026,
        purge_sessions=20,
    )

    # Save artifacts
    out_preds = artifacts_dir / "model_predictions_2023_2026.parquet"
    out_json = artifacts_dir / "experiment_results_2023_2026.json"
    out_md = artifacts_dir / "FUSION_EXPERIMENT_REPORT.md"

    preds_df.to_parquet(out_preds, index=False)
    logger.info("Saved out-of-sample predictions to %s", out_preds.name)

    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    logger.info("Saved JSON metrics to %s", out_json.name)

    generate_markdown_report(results, out_md)

    logger.info("==================================================================")
    logger.info("   EXPERIMENTS COMPLETE. ALL ARTIFACTS WRITTEN SUCCESSFULLY       ")
    logger.info("==================================================================")


if __name__ == "__main__":
    main()
