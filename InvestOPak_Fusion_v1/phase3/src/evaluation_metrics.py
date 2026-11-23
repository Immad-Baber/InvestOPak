"""Comprehensive Evaluation Metrics Engine for Phase 3 Stacking Experiments.

Implements:
1. Multi-class accuracy, Macro-F1, Balanced Accuracy.
2. Multi-class Log Loss and Multi-class Brier Score.
3. Per-class Recall and 3x3 Confusion Matrices.
4. Expected Calibration Error (ECE) for selective confidence analysis.
5. Pooled and Daily Cross-Sectional Spearman Rank IC + Newey-West t-stats (lag=20).
6. Rigorous baselines (Training-Prior, Test-Marginal, Uniform).
7. Fast paired date-block bootstrap for model comparisons.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, log_loss

logger = logging.getLogger("phase3.eval")


def compute_multiclass_brier_score(y_true: np.ndarray, probs: np.ndarray, n_classes: int = 3) -> float:
    """Compute multi-class Brier score: mean squared difference between predicted probs and one-hot labels."""
    N = len(y_true)
    if N == 0:
        return 0.0
    y_onehot = np.zeros((N, n_classes), dtype=float)
    y_onehot[np.arange(N), y_true] = 1.0
    return float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))


def compute_ece(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) using max predicted probability."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == y_true).astype(float)

    bin_boundaries = np.linspace(0.33, 1.0, n_bins + 1)
    ece = 0.0
    total_samples = len(y_true)

    for i in range(n_bins):
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]
        in_bin = (confidences > bin_lower) & (confidences <= bin_upper) if i > 0 else (confidences >= bin_lower) & (confidences <= bin_upper)
        prop_in_bin = np.mean(in_bin)

        if np.sum(in_bin) > 0:
            accuracy_in_bin = np.mean(accuracies[in_bin])
            avg_confidence_in_bin = np.mean(confidences[in_bin])
            ece += np.abs(avg_confidence_in_bin - accuracy_in_bin) * prop_in_bin

    return float(ece)


def compute_newey_west_t(series: np.ndarray, max_lag: int = 20) -> float:
    """Compute Newey-West HAC t-statistic for a 1D time series."""
    clean = series[~np.isnan(series)]
    T = len(clean)
    if T < max_lag + 2:
        return 0.0

    mean_val = np.mean(clean)
    demeaned = clean - mean_val
    gamma0 = np.mean(demeaned**2)

    var_hac = gamma0
    for lag in range(1, max_lag + 1):
        weight = 1.0 - (lag / (max_lag + 1.0))
        gamma_l = np.sum(demeaned[lag:] * demeaned[:-lag]) / T
        var_hac += 2.0 * weight * gamma_l

    if var_hac <= 1e-12:
        return 0.0

    se = np.sqrt(var_hac / T)
    return float(mean_val / se)


def evaluate_model_comprehensive(
    y_true: np.ndarray,
    probs: np.ndarray,
    fwd_ret: np.ndarray,
    dates: np.ndarray,
    train_prior: np.ndarray,
) -> Dict[str, Any]:
    """Compute full suite of classification, calibration, financial, and baseline metrics."""
    preds = np.argmax(probs, axis=1)
    N = len(y_true)

    # 1. Standard Classification Metrics
    acc = float(accuracy_score(y_true, preds))
    macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, preds))
    loss = float(log_loss(y_true, probs, labels=[0, 1, 2]))
    brier = compute_multiclass_brier_score(y_true, probs, n_classes=3)
    ece = compute_ece(y_true, probs, n_bins=10)

    # 2. Confusion Matrix & Per-Class Recalls
    cm = confusion_matrix(y_true, preds, labels=[0, 1, 2])
    recalls = []
    for k in range(3):
        denom = cm[k].sum()
        recalls.append(float(cm[k, k] / denom) if denom > 0 else 0.0)

    # 3. Baselines
    # Training-prior majority baseline
    train_maj_class = int(np.argmax(train_prior))
    train_maj_preds = np.full(N, train_maj_class)
    train_maj_acc = float(accuracy_score(y_true, train_maj_preds))
    acc_skill_vs_train_prior = acc - train_maj_acc

    # Test marginal majority baseline (ex-post)
    test_counts = np.bincount(y_true, minlength=3)
    test_maj_class = int(np.argmax(test_counts))
    test_maj_acc = float(test_counts[test_maj_class] / N)

    # Uniform baseline
    uniform_acc = 1.0 / 3.0
    uniform_loss = float(np.log(3.0))  # ~ 1.09861

    # Training-prior log loss baseline
    prior_probs = np.tile(train_prior, (N, 1))
    prior_loss = float(log_loss(y_true, prior_probs, labels=[0, 1, 2]))

    logloss_skill_vs_prior = prior_loss - loss
    logloss_skill_vs_uniform = uniform_loss - loss

    # 4. Correlation & IC Metrics
    score = probs[:, 2] - probs[:, 0]
    p_ic = float(np.corrcoef(score, fwd_ret)[0, 1]) if np.std(score) > 0 and np.std(fwd_ret) > 0 else 0.0
    s_ic, _ = stats.spearmanr(score, fwd_ret)
    spearman_ic = float(s_ic) if not np.isnan(s_ic) else 0.0

    # Daily cross-sectional IC
    df_temp = pd.DataFrame({"date": dates, "score": score, "ret": fwd_ret})
    daily_ics = []
    for _, grp in df_temp.groupby("date"):
        if len(grp) >= 10 and grp["score"].std() > 1e-6 and grp["ret"].std() > 1e-6:
            r, _ = stats.spearmanr(grp["score"], grp["ret"])
            if not np.isnan(r):
                daily_ics.append(r)

    daily_ic_arr = np.array(daily_ics)
    daily_ic_mean = float(np.mean(daily_ic_arr)) if len(daily_ic_arr) > 0 else 0.0
    daily_ic_nw_t = compute_newey_west_t(daily_ic_arr, max_lag=20) if len(daily_ic_arr) > 20 else 0.0

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "log_loss": round(loss, 4),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "per_class_recall": {
            "Bearish_0": round(recalls[0], 4),
            "Sideways_1": round(recalls[1], 4),
            "Bullish_2": round(recalls[2], 4),
        },
        "confusion_matrix": cm.tolist(),
        "train_majority_acc": round(train_maj_acc, 4),
        "acc_skill_vs_train_prior": round(acc_skill_vs_train_prior, 4),
        "test_majority_acc": round(test_maj_acc, 4),
        "uniform_acc": round(uniform_acc, 4),
        "prior_loss": round(prior_loss, 4),
        "uniform_loss": round(uniform_loss, 4),
        "logloss_skill_vs_prior": round(logloss_skill_vs_prior, 4),
        "logloss_skill_vs_uniform": round(logloss_skill_vs_uniform, 4),
        "pearson_ic": round(p_ic, 4),
        "spearman_rank_ic": round(spearman_ic, 4),
        "daily_ic_mean": round(daily_ic_mean, 4),
        "daily_ic_nw_t": round(daily_ic_nw_t, 2),
        "n_samples": N,
    }


def paired_date_block_bootstrap_comparison(
    dates: np.ndarray,
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    fwd_ret: np.ndarray,
    n_resamples: int = 1000,
    block_size: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired date-block bootstrap comparing Model B against Model A (Base)."""
    eps = 1e-15
    p_a_clip = np.clip(probs_a, eps, 1.0 - eps)
    p_b_clip = np.clip(probs_b, eps, 1.0 - eps)
    loss_a = -np.log(p_a_clip[np.arange(len(y_true)), y_true])
    loss_b = -np.log(p_b_clip[np.arange(len(y_true)), y_true])

    preds_a = np.argmax(probs_a, axis=1)
    preds_b = np.argmax(probs_b, axis=1)
    acc_a = (preds_a == y_true).astype(float)
    acc_b = (preds_b == y_true).astype(float)

    score_a = probs_a[:, 2] - probs_a[:, 0]
    score_b = probs_b[:, 2] - probs_b[:, 0]

    unique_dates = np.unique(dates)
    n_dates = len(unique_dates)
    n_blocks = max(1, n_dates // block_size)
    date_blocks = [unique_dates[i * block_size : min((i + 1) * block_size, n_dates)] for i in range(n_blocks)]
    block_row_indices = [np.where(np.isin(dates, block))[0] for block in date_blocks]

    rng = np.random.default_rng(seed)
    delta_loss_list = []
    delta_acc_list = []
    delta_ic_list = []

    for _ in range(n_resamples):
        sampled_b = rng.choice(len(block_row_indices), size=len(block_row_indices), replace=True)
        idx = np.concatenate([block_row_indices[b] for b in sampled_b])
        if len(idx) < 100:
            continue

        # Delta loss: loss_a - loss_b (positive = B has lower loss = better)
        d_loss = float(np.mean(loss_a[idx]) - np.mean(loss_b[idx]))
        # Delta acc: acc_b - acc_a (positive = B has higher acc = better)
        d_acc = float(np.mean(acc_b[idx]) - np.mean(acc_a[idx]))
        # Delta IC
        r_a, _ = stats.spearmanr(score_a[idx], fwd_ret[idx])
        r_b, _ = stats.spearmanr(score_b[idx], fwd_ret[idx])
        d_ic = float(r_b - r_a)

        delta_loss_list.append(d_loss)
        delta_acc_list.append(d_acc)
        delta_ic_list.append(d_ic)

    loss_arr = np.array(delta_loss_list)
    acc_arr = np.array(delta_acc_list)
    ic_arr = np.array(delta_ic_list)

    loss_p = float(np.mean(loss_arr <= 0)) if np.mean(loss_arr) > 0 else float(np.mean(loss_arr >= 0))
    acc_p = float(np.mean(acc_arr <= 0)) if np.mean(acc_arr) > 0 else float(np.mean(acc_arr >= 0))
    ic_p = float(np.mean(ic_arr <= 0)) if np.mean(ic_arr) > 0 else float(np.mean(ic_arr >= 0))

    return {
        "delta_log_loss": {
            "mean": round(float(np.mean(loss_arr)), 5),
            "ci95": [round(float(np.percentile(loss_arr, 2.5)), 5), round(float(np.percentile(loss_arr, 97.5)), 5)],
            "p_value": max(round(loss_p * 2, 4), 0.0001),
        },
        "delta_accuracy": {
            "mean": round(float(np.mean(acc_arr)), 5),
            "ci95": [round(float(np.percentile(acc_arr, 2.5)), 5), round(float(np.percentile(acc_arr, 97.5)), 5)],
            "p_value": max(round(acc_p * 2, 4), 0.0001),
        },
        "delta_ic": {
            "mean": round(float(np.mean(ic_arr)), 5),
            "ci95": [round(float(np.percentile(ic_arr, 2.5)), 5), round(float(np.percentile(ic_arr, 97.5)), 5)],
            "p_value": max(round(ic_p * 2, 4), 0.0001),
        },
    }
