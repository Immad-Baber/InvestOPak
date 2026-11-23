"""Comprehensive Statistical, Calibration & Information Coefficient Evaluator for V3.

Computes:
1. Standard classification & scoring rule metrics:
   - Accuracy, Balanced Accuracy, Macro F1, Log Loss, Multiclass Brier Score, Expected Calibration Error (ECE).
2. Investor metrics:
   - Daily cross-sectional Information Coefficient (Spearman IC), t-stat, ICIR, % positive days.
3. Date-block bootstrap 95% confidence intervals (20-session date blocks).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
)


def compute_expected_calibration_error(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    """Compute multiclass Expected Calibration Error (ECE) across confidence bins."""
    confidences = np.max(p_pred, axis=1)
    predictions = np.argmax(p_pred, axis=1)
    accuracies = (predictions == y_true).astype(float)

    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)

    for i in range(n_bins):
        bin_mask = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        bin_size = np.sum(bin_mask)
        if bin_size > 0:
            bin_acc = np.mean(accuracies[bin_mask])
            bin_conf = np.mean(confidences[bin_mask])
            ece += (bin_size / n) * np.abs(bin_acc - bin_conf)

    return float(round(ece, 4))


def compute_multiclass_brier_score(y_true: np.ndarray, p_pred: np.ndarray) -> float:
    """Mean squared distance between probability vector and one-hot ground truth."""
    n = len(y_true)
    one_hot = np.zeros_like(p_pred)
    one_hot[np.arange(n), y_true] = 1.0
    brier = np.mean(np.sum((p_pred - one_hot) ** 2, axis=1))
    return float(round(brier, 4))


def compute_full_eval_metrics(y_true: np.ndarray, p_pred: np.ndarray) -> Dict[str, Any]:
    """Compute complete classification and probability calibration metrics."""
    # Ensure simplex
    p_norm = p_pred / np.maximum(p_pred.sum(axis=1, keepdims=True), 1e-12)
    p_clipped = np.clip(p_norm, 1e-6, 1.0 - 1e-6)
    p_clipped /= p_clipped.sum(axis=1, keepdims=True)

    y_pred = np.argmax(p_norm, axis=1)

    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    ll = log_loss(y_true, p_clipped, labels=[0, 1, 2])
    brier = compute_multiclass_brier_score(y_true, p_norm)
    ece = compute_expected_calibration_error(y_true, p_norm)

    return {
        "samples": len(y_true),
        "accuracy": round(float(acc), 4),
        "balanced_accuracy": round(float(bal_acc), 4),
        "macro_f1": round(float(macro_f1), 4),
        "log_loss": round(float(ll), 4),
        "brier_score": round(float(brier), 4),
        "ece": round(float(ece), 4),
    }


def compute_daily_ic_statistics(
    eval_df: pd.DataFrame,
    score_col: str = "pred_score",
    ret_col: str = "fwd_ret_20d",
    date_col: str = "trading_date",
    min_stocks: int = 5,
    max_nw_lag: int = 20,
) -> Dict[str, Any]:
    """Calculate cross-sectional daily Spearman Rank Correlation (IC) with Newey-West and non-overlapping stats."""
    from v3_src.significance_engine import (
        compute_newey_west_ic_stats,
        compute_non_overlapping_ic_stats,
        compute_ic_date_block_bootstrap_ci,
    )

    daily_ics = []
    for dt, grp in eval_df.groupby(date_col):
        sub = grp.dropna(subset=[score_col, ret_col])
        if len(sub) >= min_stocks:
            sc = sub[score_col].to_numpy()
            rt = sub[ret_col].to_numpy()
            if np.std(sc) > 1e-8 and np.std(rt) > 1e-8:
                rho, _ = spearmanr(sc, rt)
                if not np.isnan(rho):
                    daily_ics.append(rho)

    if not daily_ics:
        return {"mean_ic": 0.0, "std_ic": 0.0, "ic_t_stat": 0.0, "icir": 0.0, "pct_positive_ic_days": 0.0}

    arr = np.array(daily_ics)
    mean_ic = float(np.mean(arr))
    std_ic = float(np.std(arr, ddof=1)) if len(arr) > 1 else 1e-4
    t_stat_naive = float(mean_ic / (std_ic / math.sqrt(len(arr)))) if std_ic > 1e-6 else 0.0
    icir = float(mean_ic / std_ic) if std_ic > 1e-6 else 0.0
    pct_pos = float((arr > 0).mean())

    # Newey-West HAC with lag >= 20
    nw_stats = compute_newey_west_ic_stats(arr, max_lag=max_nw_lag)

    # Non-overlapping 20-session IC stats
    no_stats = compute_non_overlapping_ic_stats(
        eval_df=eval_df, score_col=score_col, ret_col=ret_col, date_col=date_col, step=20, min_stocks=min_stocks
    )

    # Date-block bootstrap 95% CI for IC
    ic_ci95 = compute_ic_date_block_bootstrap_ci(
        eval_df=eval_df, score_col=score_col, ret_col=ret_col, date_col=date_col, n_bootstrap=200, min_stocks=min_stocks
    )

    return {
        "trading_dates_count": len(arr),
        "mean_daily_ic": round(mean_ic, 4),
        "std_daily_ic": round(std_ic, 4),
        "ic_t_stat": round(t_stat_naive, 2),
        "ic_t_stat_naive": round(t_stat_naive, 2),
        "ic_t_stat_newey_west": nw_stats["t_nw"],
        "newey_west_se": nw_stats["se_nw"],
        "ic_t_stat_non_overlapping": no_stats["t_stat_non_overlap"],
        "non_overlapping_count": no_stats["non_overlap_count"],
        "mean_ic_non_overlapping": no_stats["mean_ic_non_overlap"],
        "ic_bootstrap_ci95": ic_ci95,
        "icir": round(icir, 4),
        "pct_positive_ic_days": round(pct_pos * 100.0, 1),
    }


def compute_date_block_bootstrap_ci(
    eval_df: pd.DataFrame,
    y_true_col: str = "y_true",
    p_cols: List[str] = ["p_bearish", "p_sideways", "p_bullish"],
    date_col: str = "trading_date",
    n_bootstrap: int = 200,
    block_size_days: int = 20,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    """Compute 95% date-block bootstrap confidence intervals for Macro F1 and Log Loss."""
    dates = sorted(eval_df[date_col].unique())
    # Partition dates into non-overlapping blocks of 20 days
    blocks = [dates[i : i + block_size_days] for i in range(0, len(dates), block_size_days)]

    # Pre-map blocks to dataframe indices
    block_to_indices = []
    for blk in blocks:
        idxs = eval_df.index[eval_df[date_col].isin(blk)].to_numpy()
        if len(idxs) > 0:
            block_to_indices.append(idxs)

    rng = np.random.default_rng(seed)
    y_all = eval_df[y_true_col].to_numpy().astype(int)
    p_all = eval_df[p_cols].to_numpy()
    p_all = np.clip(p_all / np.maximum(p_all.sum(axis=1, keepdims=True), 1e-12), 1e-6, 1.0 - 1e-6)
    p_all /= p_all.sum(axis=1, keepdims=True)

    n_all = len(y_all)
    one_hot = np.zeros((n_all, 3), dtype=float)
    one_hot[np.arange(n_all), y_all] = 1.0

    boot_f1 = []
    boot_ll = []
    n_b = len(block_to_indices)

    for _ in range(n_bootstrap):
        sampled_block_ids = rng.integers(0, n_b, size=n_b)
        sample_indices = np.concatenate([block_to_indices[b] for b in sampled_block_ids])

        y_boot = y_all[sample_indices]
        p_boot = p_all[sample_indices]
        oh_boot = one_hot[sample_indices]

        # Fast log loss
        ll = float(-np.mean(np.sum(oh_boot * np.log(p_boot), axis=1)))

        # Fast Macro F1 via confusion matrix
        yp_boot = np.argmax(p_boot, axis=1)
        cm = np.bincount(3 * y_boot + yp_boot, minlength=9).reshape(3, 3)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp
        denom = 2 * tp + fp + fn
        f1_classes = np.where(denom > 0, 2.0 * tp / denom, 0.0)
        f1 = float(np.mean(f1_classes))

        boot_f1.append(f1)
        boot_ll.append(ll)

    return {
        "macro_f1_ci95": (round(float(np.percentile(boot_f1, 2.5)), 4), round(float(np.percentile(boot_f1, 97.5)), 4)),
        "log_loss_ci95": (round(float(np.percentile(boot_ll, 2.5)), 4), round(float(np.percentile(boot_ll, 97.5)), 4)),
    }
