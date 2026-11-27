"""Comparative Evaluation for InvestOPak Module 1.

Runs and benchmarks Experiment A (Technical Only), Experiment B (Fundamental Only),
and Experiment C (Combined Technical + Fundamental) on identical chronological walk-forward splits.
Generates structured JSON comparison artifacts and human-readable comparative summary tables.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import pandas as pd

try:
    from ..config import settings
    from ..experiments.combined_model import run_combined_experiment
    from ..experiments.fundamental_only import run_fundamental_only_experiment
    from ..experiments.technical_only import run_technical_only_experiment
except (ImportError, ValueError):
    from config import settings
    from experiments.combined_model import run_combined_experiment
    from experiments.fundamental_only import run_fundamental_only_experiment
    from experiments.technical_only import run_technical_only_experiment

logger = logging.getLogger("investopak.module1.compare_models")


def compare_all_experiments(
    df: pd.DataFrame,
    technical_features: List[str],
    fundamental_features: List[str],
    combined_features: List[str],
    output_dir: Optional[Path] = None
) -> Dict[str, Any]:
    """Execute Experiments A, B, and C, and produce a unified comparison report."""
    if output_dir is None:
        output_dir = settings.METRICS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Running Experiment A (Technical Baseline)...")
    res_a = run_technical_only_experiment(df, technical_features, save_bundle=True)

    logger.info("Running Experiment B (Fundamental Baseline)...")
    res_b = run_fundamental_only_experiment(df, fundamental_features, save_bundle=True)

    logger.info("Running Experiment C (Combined Model)...")
    res_c = run_combined_experiment(df, combined_features, save_bundle=True)

    comparison_report = {
        "title": "InvestOPak Module 1 - Multi-Paradigm Experimental Comparison",
        "description": "Empirical comparison of Technical-only, Fundamental-only, and Combined models under 20-day horizon with walk-forward purging.",
        "experiments": {
            "experiment_a_technical": res_a,
            "experiment_b_fundamental": res_b,
            "experiment_c_combined": res_c,
        },
        "summary_table": {
            "classification": {
                "metric": ["Accuracy", "Balanced Accuracy", "Macro F1", "Macro Precision", "Macro Recall"],
                "Technical_Only": [
                    res_a["classification_metrics"]["accuracy"],
                    res_a["classification_metrics"]["balanced_accuracy"],
                    res_a["classification_metrics"]["macro_f1"],
                    res_a["classification_metrics"]["macro_precision"],
                    res_a["classification_metrics"]["macro_recall"]
                ],
                "Fundamental_Only": [
                    res_b["classification_metrics"]["accuracy"],
                    res_b["classification_metrics"]["balanced_accuracy"],
                    res_b["classification_metrics"]["macro_f1"],
                    res_b["classification_metrics"]["macro_precision"],
                    res_b["classification_metrics"]["macro_recall"]
                ],
                "Combined": [
                    res_c["classification_metrics"]["accuracy"],
                    res_c["classification_metrics"]["balanced_accuracy"],
                    res_c["classification_metrics"]["macro_f1"],
                    res_c["classification_metrics"]["macro_precision"],
                    res_c["classification_metrics"]["macro_recall"]
                ]
            },
            "regression": {
                "metric": ["MAE (%)", "RMSE (%)", "R2 Score", "Directional Hit Rate (%)"],
                "Technical_Only": [
                    res_a["regression_metrics"]["mae"],
                    res_a["regression_metrics"]["rmse"],
                    res_a["regression_metrics"]["r2"],
                    res_a["regression_metrics"]["directional_hit_rate_pct"]
                ],
                "Fundamental_Only": [
                    res_b["regression_metrics"]["mae"],
                    res_b["regression_metrics"]["rmse"],
                    res_b["regression_metrics"]["r2"],
                    res_b["regression_metrics"]["directional_hit_rate_pct"]
                ],
                "Combined": [
                    res_c["regression_metrics"]["mae"],
                    res_c["regression_metrics"]["rmse"],
                    res_c["regression_metrics"]["r2"],
                    res_c["regression_metrics"]["directional_hit_rate_pct"]
                ]
            },
            "backtest": {
                "metric": ["Total Return (%)", "Sharpe Ratio", "Max Drawdown (%)", "Win Rate (%)", "Trades Count"],
                "Technical_Only": [
                    res_a["backtest_metrics"]["total_return_pct"],
                    res_a["backtest_metrics"]["sharpe_ratio"],
                    res_a["backtest_metrics"]["max_drawdown_pct"],
                    res_a["backtest_metrics"]["win_rate_pct"],
                    res_a["backtest_metrics"]["num_trades"]
                ],
                "Fundamental_Only": [
                    res_b["backtest_metrics"]["total_return_pct"],
                    res_b["backtest_metrics"]["sharpe_ratio"],
                    res_b["backtest_metrics"]["max_drawdown_pct"],
                    res_b["backtest_metrics"]["win_rate_pct"],
                    res_b["backtest_metrics"]["num_trades"]
                ],
                "Combined": [
                    res_c["backtest_metrics"]["total_return_pct"],
                    res_c["backtest_metrics"]["sharpe_ratio"],
                    res_c["backtest_metrics"]["max_drawdown_pct"],
                    res_c["backtest_metrics"]["win_rate_pct"],
                    res_c["backtest_metrics"]["num_trades"]
                ]
            }
        }
    }

    # Save JSON report
    json_path = output_dir / "model_comparison_report.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(comparison_report, f, indent=2)
    logger.info("Saved comparison report to %s", json_path)

    # Generate human readable text table
    txt_path = output_dir / "model_comparison_summary.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("========================================================================================\n")
        f.write("                  INVESTOPAK MODULE 1 - MODEL BENCHMARK COMPARISON                      \n")
        f.write("========================================================================================\n\n")

        f.write("1. CLASSIFICATION METRICS (20-DAY DIRECTION: BULLISH / SIDEWAYS / BEARISH)\n")
        f.write(f"{'Metric':<25} | {'Technical Only':<16} | {'Fundamental Only':<16} | {'Combined Model':<16}\n")
        f.write("-" * 80 + "\n")
        for i, m in enumerate(comparison_report["summary_table"]["classification"]["metric"]):
            t_val = comparison_report["summary_table"]["classification"]["Technical_Only"][i]
            f_val = comparison_report["summary_table"]["classification"]["Fundamental_Only"][i]
            c_val = comparison_report["summary_table"]["classification"]["Combined"][i]
            f.write(f"{m:<25} | {t_val:<16.4f} | {f_val:<16.4f} | {c_val:<16.4f}\n")

        f.write("\n2. REGRESSION METRICS (20-DAY CONTINUOUS RETURN PREDICTION)\n")
        f.write(f"{'Metric':<25} | {'Technical Only':<16} | {'Fundamental Only':<16} | {'Combined Model':<16}\n")
        f.write("-" * 80 + "\n")
        for i, m in enumerate(comparison_report["summary_table"]["regression"]["metric"]):
            t_val = comparison_report["summary_table"]["regression"]["Technical_Only"][i]
            f_val = comparison_report["summary_table"]["regression"]["Fundamental_Only"][i]
            c_val = comparison_report["summary_table"]["regression"]["Combined"][i]
            f.write(f"{m:<25} | {t_val:<16.4f} | {f_val:<16.4f} | {c_val:<16.4f}\n")

        f.write("\n3. FINANCIAL BACKTESTING METRICS (1-DAY LAG, 25 BPS COSTS, 10 BPS SLIPPAGE)\n")
        f.write(f"{'Metric':<25} | {'Technical Only':<16} | {'Fundamental Only':<16} | {'Combined Model':<16}\n")
        f.write("-" * 80 + "\n")
        for i, m in enumerate(comparison_report["summary_table"]["backtest"]["metric"]):
            t_val = comparison_report["summary_table"]["backtest"]["Technical_Only"][i]
            f_val = comparison_report["summary_table"]["backtest"]["Fundamental_Only"][i]
            c_val = comparison_report["summary_table"]["backtest"]["Combined"][i]
            f.write(f"{m:<25} | {t_val:<16.4f} | {f_val:<16.4f} | {c_val:<16.4f}\n")

        f.write("\n========================================================================================\n")

    return comparison_report
