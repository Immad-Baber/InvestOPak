"""Probability Calibration Engine & Reliability Analysis.

Implements Phase F:
- Evaluates calibration across standard confidence bins:
  33-40%, 40-45%, 45-50%, 50-55%, 55-60%, 60-70%, 70-80%, 80-100%.
- Calculates Expected Calibration Error (ECE), Multiclass Log Loss, and Brier Score.
- Compares predicted confidence vs empirical accuracy to diagnose overconfidence.
- Tests temperature scaling calibration on historical OOF data.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss

logger = logging.getLogger("confidence.calibration")

CONFIDENCE_BINS = [
    (0.33, 0.40, "33-40%"),
    (0.40, 0.45, "40-45%"),
    (0.45, 0.50, "45-50%"),
    (0.50, 0.55, "50-55%"),
    (0.55, 0.60, "55-60%"),
    (0.60, 0.70, "60-70%"),
    (0.70, 0.80, "70-80%"),
    (0.80, 1.00, "80-100%"),
]


def evaluate_confidence_calibration(
    df: pd.DataFrame,
    bins: Optional[List[Tuple[float, float, str]]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Compute binned reliability metrics, ECE, log loss, and Brier score.
    
    Returns:
    - binned_df: Table of bin ranges, counts, mean confidence, actual accuracy, and gaps.
    - summary_metrics: Dict containing overall ECE, log loss, Brier score, and overconfidence diagnostics.
    """
    if bins is None:
        bins = CONFIDENCE_BINS

    y_true = df["y_true"].to_numpy().astype(int)
    y_pred = df["y_pred"].to_numpy().astype(int)
    conf = df["conf"].to_numpy()
    probs = df[["p_bearish", "p_sideways", "p_bullish"]].to_numpy()
    oh_y = np.eye(3)[y_true]
    n_total = len(df)

    correct = (y_pred == y_true).astype(float)
    records = []
    weighted_ece = 0.0

    for i, (low, high, label) in enumerate(bins):
        if i == len(bins) - 1:
            mask = (conf >= low) & (conf <= high)
        else:
            mask = (conf >= low) & (conf < high)

        count = int(mask.sum())
        bin_weight = count / n_total if n_total > 0 else 0.0

        if count == 0:
            records.append({
                "bin_label": label,
                "bin_low": low,
                "bin_high": high,
                "count": 0,
                "sample_share_pct": 0.0,
                "mean_confidence": np.nan,
                "actual_accuracy": np.nan,
                "calibration_gap": np.nan,
                "ece_contribution": 0.0,
                "status": "EMPTY",
            })
            continue

        mean_conf = float(conf[mask].mean())
        acc = float(correct[mask].mean())
        gap = mean_conf - acc  # Positive = Overconfident, Negative = Underconfident
        ece_contrib = bin_weight * abs(gap)
        weighted_ece += ece_contrib

        status = "OVERCONFIDENT" if gap > 0.005 else ("UNDERCONFIDENT" if gap < -0.005 else "WELL_CALIBRATED")

        records.append({
            "bin_label": label,
            "bin_low": low,
            "bin_high": high,
            "count": count,
            "sample_share_pct": round(bin_weight * 100.0, 2),
            "mean_confidence": round(mean_conf, 4),
            "actual_accuracy": round(acc, 4),
            "calibration_gap": round(gap, 4),
            "ece_contribution": round(ece_contrib, 6),
            "status": status,
        })

    binned_df = pd.DataFrame(records)

    # Multiclass metrics
    eps = 1e-15
    clipped_probs = np.clip(probs, eps, 1.0 - eps)
    clipped_probs /= clipped_probs.sum(axis=1, keepdims=True)
    ll = float(log_loss(y_true, clipped_probs, labels=[0, 1, 2]))
    brier = float(np.mean(np.sum((probs - oh_y) ** 2, axis=1)))

    # Diagnosis of peak accuracy and high-confidence decay
    peak_row = binned_df.dropna(subset=["actual_accuracy"]).sort_values("actual_accuracy", ascending=False).iloc[0]
    high_conf_rows = binned_df[binned_df["bin_low"] >= 0.60].dropna(subset=["actual_accuracy"])
    high_conf_acc = (
        float(np.average(high_conf_rows["actual_accuracy"], weights=high_conf_rows["count"]))
        if not high_conf_rows.empty
        else np.nan
    )

    summary_metrics = {
        "expected_calibration_error": round(float(weighted_ece), 4),
        "multiclass_log_loss": round(ll, 4),
        "multiclass_brier_score": round(brier, 4),
        "total_observations": n_total,
        "peak_accuracy_bin": peak_row["bin_label"],
        "peak_accuracy_val": peak_row["actual_accuracy"],
        "high_confidence_acc_above_60pct": round(high_conf_acc, 4) if not np.isnan(high_conf_acc) else np.nan,
        "is_monotonically_improving": bool(binned_df.dropna(subset=["actual_accuracy"])["actual_accuracy"].is_monotonic_increasing),
    }

    logger.info(
        "Calibration evaluated: ECE=%.4f, LogLoss=%.4f, Brier=%.4f, PeakBin=%s (%.2f%%)",
        weighted_ece,
        ll,
        brier,
        peak_row["bin_label"],
        peak_row["actual_accuracy"] * 100.0,
    )
    return binned_df, summary_metrics


def test_temperature_scaling_on_oof(
    df: pd.DataFrame,
) -> Dict[str, Any]:
    """Test secondary post-hoc temperature scaling on OOF probabilities."""
    probs = df[["p_bearish", "p_sideways", "p_bullish"]].to_numpy()
    y_true = df["y_true"].to_numpy().astype(int)

    # Convert probs to logits via log(p)
    eps = 1e-12
    clipped = np.clip(probs, eps, 1.0 - eps)
    logits = np.log(clipped)

    def nll_func(temp: float) -> float:
        t = temp[0]
        if t <= 0.01:
            return 1e6
        scaled = logits / t
        # Log-sum-exp
        max_s = np.max(scaled, axis=1, keepdims=True)
        exp_s = np.exp(scaled - max_s)
        p_scaled = exp_s / exp_s.sum(axis=1, keepdims=True)
        return float(log_loss(y_true, p_scaled, labels=[0, 1, 2]))

    res = minimize(nll_func, x0=[1.0], bounds=[(0.1, 5.0)], method="L-BFGS-B")
    opt_temp = float(res.x[0])

    scaled_logits = logits / opt_temp
    max_s = np.max(scaled_logits, axis=1, keepdims=True)
    exp_s = np.exp(scaled_logits - max_s)
    p_opt = exp_s / exp_s.sum(axis=1, keepdims=True)

    orig_ll = float(log_loss(y_true, clipped, labels=[0, 1, 2]))
    new_ll = float(log_loss(y_true, p_opt, labels=[0, 1, 2]))

    return {
        "optimal_temperature": round(opt_temp, 4),
        "original_log_loss": round(orig_ll, 4),
        "temperature_scaled_log_loss": round(new_ll, 4),
        "log_loss_improvement": round(orig_ll - new_ll, 6),
        "note": "Temperature scaling rescales confidence without changing predicted class (argmax is invariant).",
    }
