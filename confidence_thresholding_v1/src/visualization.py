"""Visualization Engine: Accuracy vs Coverage Curve & Calibration Reliability Diagram.

Implements Phase C and Phase F visual artifacts:
- accuracy_coverage_curve.png: Selective accuracy vs coverage curve with 95% bootstrap CI band,
  horizontal baselines, 50% target, and 55% target markers.
- reliability_diagram.png: Dual-panel reliability diagram (predicted confidence vs empirical accuracy)
  with confidence distribution sample counts and overconfidence zone highlighting.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

logger = logging.getLogger("confidence.visualization")


def plot_accuracy_coverage_curve(
    curve_df: pd.DataFrame,
    threshold_results_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Generate high-resolution accuracy vs coverage curve."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, ax = plt.subplots(figsize=(10, 6), dpi=300)

    # Sort by coverage ascending (threshold descending)
    c_df = curve_df.sort_values("coverage_pct").reset_index(drop=True)

    # Plot continuous curve
    ax.plot(
        c_df["coverage_pct"],
        c_df["selective_accuracy"] * 100.0,
        color="#1f77b4",
        lw=2.5,
        label="Selective Accuracy Curve",
    )

    # Plot discrete evaluated thresholds with bootstrap CIs
    th_eval = threshold_results_df[threshold_results_df["status"] != "EMPTY_ACCEPTED_SET"].copy()
    th_eval = th_eval.sort_values("coverage_pct").reset_index(drop=True)

    # Error bars for bootstrap CI
    cov_vals = th_eval["coverage_pct"].to_numpy()
    acc_vals = th_eval["selective_accuracy"].to_numpy() * 100.0
    err_low = acc_vals - (th_eval["acc_ci_lower"].to_numpy() * 100.0)
    err_high = (th_eval["acc_ci_upper"].to_numpy() * 100.0) - acc_vals
    yerr = np.vstack([np.maximum(err_low, 0.0), np.maximum(err_high, 0.0)])

    ax.errorbar(
        cov_vals,
        acc_vals,
        yerr=yerr,
        fmt="o",
        color="#d62728",
        ecolor="#d62728",
        elinewidth=1.5,
        capsize=4,
        markersize=6,
        label="Evaluated Thresholds (95% Block Bootstrap CI)",
    )

    # Label key thresholds
    for _, row in th_eval.iterrows():
        th = row["threshold"]
        if th in [0.0, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
            cov = row["coverage_pct"]
            acc = row["selective_accuracy"] * 100.0
            label_text = f"th={th:.2f}\n({acc:.1f}%)" if th > 0 else f"Full (39.9%)"
            y_offset = 1.0 if th <= 0.45 else -2.2
            ax.annotate(
                label_text,
                (cov, acc),
                textcoords="offset points",
                xytext=(0, y_offset * 10),
                ha="center",
                fontsize=8,
                weight="bold",
                bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8, edgecolor="#999"),
            )

    # Reference Lines
    unfilt_acc = float(th_eval.loc[th_eval["threshold"] == 0.0, "selective_accuracy"].iloc[0]) * 100.0
    ax.axhline(unfilt_acc, color="#555555", linestyle="--", lw=1.5, label=f"Unfiltered Baseline ({unfilt_acc:.2f}%)")
    ax.axhline(50.0, color="#ff7f0e", linestyle=":", lw=1.8, label="50.0% Accuracy Target (NOT REACHED)")
    ax.axhline(55.0, color="#9467bd", linestyle=":", lw=1.8, label="55.0% Accuracy Target (NOT REACHED)")

    # Highlight maximum selective accuracy achieved
    max_acc_row = th_eval.loc[th_eval["selective_accuracy"].idxmax()]
    ax.scatter(
        [max_acc_row["coverage_pct"]],
        [max_acc_row["selective_accuracy"] * 100.0],
        s=120,
        facecolors="none",
        edgecolors="#2ca02c",
        linewidths=2.5,
        zorder=5,
    )
    ax.annotate(
        f"Peak 3-Class Accuracy: {max_acc_row['selective_accuracy']*100.0:.2f}%\nCoverage: {max_acc_row['coverage_pct']:.1f}% (N={max_acc_row['n_accepted']:,})",
        (max_acc_row["coverage_pct"], max_acc_row["selective_accuracy"] * 100.0),
        textcoords="offset points",
        xytext=(45, 15),
        ha="left",
        fontsize=9,
        weight="bold",
        color="#2ca02c",
        arrowprops=dict(arrowstyle="->", color="#2ca02c", lw=1.5),
    )

    ax.set_title(
        "InvestOPak — Selective Accuracy vs. Coverage Curve (Track A 2007–2026, N=195,893)\nEmpirical Evaluation of Confidence Thresholding Abstention",
        fontsize=12,
        weight="bold",
        pad=15,
    )
    ax.set_xlabel("Prediction Coverage (% of Full Evaluation Population)", fontsize=11, weight="bold")
    ax.set_ylabel("Selective Classification Accuracy (%)", fontsize=11, weight="bold")
    ax.set_xlim(0, 105)
    ax.set_ylim(30, 60)
    ax.legend(loc="lower right", frameon=True, fontsize=9)
    plt.tight_layout()

    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    logger.info("Saved accuracy vs coverage curve to %s", output_path.name)


def plot_reliability_diagram(
    binned_df: pd.DataFrame,
    summary_metrics: Dict[str, Any],
    output_path: Path,
) -> None:
    """Generate dual-panel probability calibration reliability diagram."""
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 8), dpi=300, gridspec_kw={"height_ratios": [2.5, 1]})

    valid_bins = binned_df.dropna(subset=["actual_accuracy", "mean_confidence"]).copy()

    # Panel 1: Reliability Curve
    x_conf = valid_bins["mean_confidence"].to_numpy() * 100.0
    y_acc = valid_bins["actual_accuracy"].to_numpy() * 100.0

    # Perfect calibration diagonal
    ax1.plot([30, 85], [30, 85], color="#888888", linestyle="--", lw=1.5, label="Perfect Calibration (y = x)")

    # Plot empirical points and connecting line
    ax1.plot(x_conf, y_acc, marker="s", markersize=7, color="#1f77b4", lw=2.0, label="Empirical Calibration Curve")

    # Shaded overconfidence gap
    ax1.fill_between(
        x_conf,
        y_acc,
        x_conf,
        where=(x_conf >= y_acc),
        color="#d62728",
        alpha=0.18,
        label="Overconfidence Zone (Gap > 0)",
    )

    for _, row in valid_bins.iterrows():
        lbl = row["bin_label"]
        mc = row["mean_confidence"] * 100.0
        acc = row["actual_accuracy"] * 100.0
        gap = row["calibration_gap"] * 100.0
        ax1.annotate(
            f"{lbl}\nAcc: {acc:.1f}%\nGap: {gap:+.1f}%",
            (mc, acc),
            textcoords="offset points",
            xytext=(0, -22 if gap > 5 else 12),
            ha="center",
            fontsize=8,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.85, edgecolor="#ccc"),
        )

    ece = summary_metrics.get("expected_calibration_error", 0.0)
    ll = summary_metrics.get("multiclass_log_loss", 0.0)
    brier = summary_metrics.get("multiclass_brier_score", 0.0)

    stats_text = f"Expected Calibration Error (ECE): {ece:.4f}\nMulticlass Log Loss: {ll:.4f}\nMulticlass Brier Score: {brier:.4f}"
    ax1.text(
        0.03,
        0.80,
        stats_text,
        transform=ax1.transAxes,
        fontsize=9,
        weight="bold",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#f0f0f0", edgecolor="#999"),
    )

    ax1.set_title(
        "InvestOPak — Probability Calibration Reliability Diagram (Track A 2007–2026)\nPredicted Confidence vs. Empirical Classification Accuracy",
        fontsize=11,
        weight="bold",
        pad=12,
    )
    ax1.set_ylabel("Empirical Accuracy (%)", fontsize=10, weight="bold")
    ax1.set_xlim(30, 85)
    ax1.set_ylim(20, 85)
    ax1.legend(loc="lower right", frameon=True, fontsize=9)

    # Panel 2: Sample Count Distribution Histogram
    bin_labels = valid_bins["bin_label"].tolist()
    counts = valid_bins["count"].tolist()
    shares = valid_bins["sample_share_pct"].tolist()

    x_pos = np.arange(len(bin_labels))
    bars = ax2.bar(x_pos, counts, color="#4a7ebb", edgecolor="#2d5282", width=0.6)

    for i, (b, cnt, sh) in enumerate(zip(bars, counts, shares)):
        ax2.text(
            b.get_x() + b.get_width() / 2.0,
            b.get_height() + (max(counts) * 0.02),
            f"{cnt:,}\n({sh:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=7.5,
        )

    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(bin_labels, fontsize=9)
    ax2.set_xlabel("Predicted Confidence Interval Bin", fontsize=10, weight="bold")
    ax2.set_ylabel("Observations", fontsize=10, weight="bold")
    ax2.set_ylim(0, max(counts) * 1.25)

    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=300)
    plt.close()
    logger.info("Saved reliability diagram to %s", output_path.name)
