"""Evaluation Suite for Multi-Horizon and Multi-Target Experiments in Phase 5.

Implements:
1. Classification suite (Accuracy, Macro-F1, Balanced Accuracy, Log Loss, Brier Score, ECE, Daily IC).
2. Continuous regression suite (RMSE, MAE, Pearson IC, Spearman Rank IC, Daily Cross-Sectional IC + NW t).
3. Paired date-block bootstrap with verified, unambiguous signs:
   Delta = Candidate - Baseline.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, mean_absolute_error, mean_squared_error

logger = logging.getLogger("phase5.evaluation")


def evaluate_classification_target(
    y_true: np.ndarray,
    probs: np.ndarray,
    fwd_ret: np.ndarray,
    dates: np.ndarray,
    train_prior: np.ndarray,
) -> Dict[str, Any]:
    """Compute full classification metrics for a 3-class target."""
    preds = np.argmax(probs, axis=1)
    N = len(y_true)

    acc = float(accuracy_score(y_true, preds))
    macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, preds))
    loss = float(log_loss(y_true, probs, labels=[0, 1, 2]))

    # Multi-class Brier score
    y_onehot = np.zeros((N, 3), dtype=float)
    y_onehot[np.arange(N), y_true] = 1.0
    brier = float(np.mean(np.sum((probs - y_onehot) ** 2, axis=1)))

    # ECE
    confidences = np.max(probs, axis=1)
    accuracies = (preds == y_true).astype(float)
    bin_boundaries = np.linspace(0.33, 1.0, 11)
    ece = 0.0
    for i in range(10):
        in_bin = (confidences > bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1]) if i > 0 else (confidences >= bin_boundaries[i]) & (confidences <= bin_boundaries[i + 1])
        if np.sum(in_bin) > 0:
            ece += np.abs(np.mean(confidences[in_bin]) - np.mean(accuracies[in_bin])) * np.mean(in_bin)

    # Baselines
    train_maj = int(np.argmax(train_prior))
    maj_acc = float(np.mean(y_true == train_maj))
    uniform_loss = float(np.log(3.0))

    prior_probs = np.tile(train_prior, (N, 1))
    prior_loss = float(log_loss(y_true, prior_probs, labels=[0, 1, 2]))

    # Probability spread directional score = P(Bull) - P(Bear)
    score = probs[:, 2] - probs[:, 0]
    p_ic = float(np.corrcoef(score, fwd_ret)[0, 1]) if np.std(score) > 0 and np.std(fwd_ret) > 0 else 0.0
    s_ic, _ = stats.spearmanr(score, fwd_ret)
    spearman_ic = float(s_ic) if not np.isnan(s_ic) else 0.0

    # Daily cross-sectional IC
    df_eval = pd.DataFrame({"date": dates, "score": score, "ret": fwd_ret})
    daily_ics = []
    for _, grp in df_eval.groupby("date"):
        if len(grp) >= 10 and grp["score"].std() > 1e-6 and grp["ret"].std() > 1e-6:
            r, _ = stats.spearmanr(grp["score"], grp["ret"])
            if not np.isnan(r):
                daily_ics.append(r)

    daily_ic_arr = np.array(daily_ics)
    daily_ic_mean = float(np.mean(daily_ic_arr)) if len(daily_ic_arr) > 0 else 0.0

    # Newey-West t
    nw_t = 0.0
    if len(daily_ic_arr) > 22:
        clean = daily_ic_arr[~np.isnan(daily_ic_arr)]
        T = len(clean)
        mean_val = np.mean(clean)
        demeaned = clean - mean_val
        gamma0 = np.mean(demeaned**2)
        var_hac = gamma0
        for lag in range(1, 21):
            weight = 1.0 - (lag / 21.0)
            gamma_l = np.sum(demeaned[lag:] * demeaned[:-lag]) / T
            var_hac += 2.0 * weight * gamma_l
        if var_hac > 1e-12:
            nw_t = float(mean_val / np.sqrt(var_hac / T))

    class_counts = np.bincount(y_true, minlength=3).tolist()

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "log_loss": round(loss, 4),
        "brier_score": round(brier, 4),
        "ece": round(float(ece), 4),
        "train_majority_acc": round(maj_acc, 4),
        "prior_loss": round(prior_loss, 4),
        "uniform_loss": round(uniform_loss, 4),
        "logloss_skill_vs_prior": round(prior_loss - loss, 4),
        "pearson_ic": round(p_ic, 4),
        "spearman_rank_ic": round(spearman_ic, 4),
        "daily_ic_mean": round(daily_ic_mean, 4),
        "daily_ic_nw_t": round(nw_t, 2),
        "class_distribution": {
            "Bearish_0": class_counts[0],
            "Sideways_1": class_counts[1],
            "Bullish_2": class_counts[2],
        },
        "n_samples": N,
    }


def evaluate_continuous_target(
    y_true_ret: np.ndarray,
    y_pred_ret: np.ndarray,
    dates: np.ndarray,
) -> Dict[str, Any]:
    """Compute financial and regression metrics for continuous return prediction."""
    N = len(y_true_ret)
    mse = float(mean_squared_error(y_true_ret, y_pred_ret))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_true_ret, y_pred_ret))

    p_corr = float(np.corrcoef(y_pred_ret, y_true_ret)[0, 1]) if np.std(y_pred_ret) > 0 and np.std(y_true_ret) > 0 else 0.0
    s_corr, _ = stats.spearmanr(y_pred_ret, y_true_ret)
    spearman_ic = float(s_corr) if not np.isnan(s_corr) else 0.0

    # Daily cross-sectional IC
    df_eval = pd.DataFrame({"date": dates, "pred": y_pred_ret, "true": y_true_ret})
    daily_ics = []
    for _, grp in df_eval.groupby("date"):
        if len(grp) >= 10 and grp["pred"].std() > 1e-6 and grp["true"].std() > 1e-6:
            r, _ = stats.spearmanr(grp["pred"], grp["true"])
            if not np.isnan(r):
                daily_ics.append(r)

    daily_ic_arr = np.array(daily_ics)
    daily_ic_mean = float(np.mean(daily_ic_arr)) if len(daily_ic_arr) > 0 else 0.0

    nw_t = 0.0
    if len(daily_ic_arr) > 22:
        clean = daily_ic_arr[~np.isnan(daily_ic_arr)]
        T = len(clean)
        mean_val = np.mean(clean)
        demeaned = clean - mean_val
        gamma0 = np.mean(demeaned**2)
        var_hac = gamma0
        for lag in range(1, 21):
            weight = 1.0 - (lag / 21.0)
            gamma_l = np.sum(demeaned[lag:] * demeaned[:-lag]) / T
            var_hac += 2.0 * weight * gamma_l
        if var_hac > 1e-12:
            nw_t = float(mean_val / np.sqrt(var_hac / T))

    return {
        "rmse": round(rmse, 4),
        "mae": round(mae, 4),
        "pearson_ic": round(p_corr, 4),
        "spearman_rank_ic": round(spearman_ic, 4),
        "daily_ic_mean": round(daily_ic_mean, 4),
        "daily_ic_nw_t": round(nw_t, 2),
        "n_samples": N,
    }


def paired_date_block_bootstrap_comparison(
    dates: np.ndarray,
    y_true: np.ndarray,
    probs_cand: np.ndarray,
    probs_base: np.ndarray,
    fwd_ret: np.ndarray,
    n_resamples: int = 1000,
    block_size: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired date-block bootstrap comparison with unambiguous sign convention: Delta = Candidate - Baseline."""
    eps = 1e-15
    loss_cand = -np.log(np.clip(probs_cand, eps, 1.0 - eps)[np.arange(len(y_true)), y_true])
    loss_base = -np.log(np.clip(probs_base, eps, 1.0 - eps)[np.arange(len(y_true)), y_true])

    acc_cand = (np.argmax(probs_cand, axis=1) == y_true).astype(float)
    acc_base = (np.argmax(probs_base, axis=1) == y_true).astype(float)

    score_cand = probs_cand[:, 2] - probs_cand[:, 0]
    score_base = probs_base[:, 2] - probs_base[:, 0]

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

        d_loss = float(np.mean(loss_cand[idx]) - np.mean(loss_base[idx]))
        d_acc = float(np.mean(acc_cand[idx]) - np.mean(acc_base[idx]))
        r_c, _ = stats.spearmanr(score_cand[idx], fwd_ret[idx])
        r_b, _ = stats.spearmanr(score_base[idx], fwd_ret[idx])
        d_ic = float(r_c - r_b)

        delta_loss_list.append(d_loss)
        delta_acc_list.append(d_acc)
        delta_ic_list.append(d_ic)

    loss_arr = np.array(delta_loss_list)
    acc_arr = np.array(delta_acc_list)
    ic_arr = np.array(delta_ic_list)

    p_loss = float(np.mean(loss_arr >= 0)) if np.mean(loss_arr) < 0 else float(np.mean(loss_arr <= 0))
    p_acc = float(np.mean(acc_arr <= 0)) if np.mean(acc_arr) > 0 else float(np.mean(acc_arr >= 0))
    p_ic = float(np.mean(ic_arr <= 0)) if np.mean(ic_arr) > 0 else float(np.mean(ic_arr >= 0))

    return {
        "delta_log_loss": {
            "mean": round(float(np.mean(loss_arr)), 5),
            "ci95": [round(float(np.percentile(loss_arr, 2.5)), 5), round(float(np.percentile(loss_arr, 97.5)), 5)],
            "p_value": max(round(p_loss * 2, 4), 0.0001),
        },
        "delta_accuracy": {
            "mean": round(float(np.mean(acc_arr)), 5),
            "ci95": [round(float(np.percentile(acc_arr, 2.5)), 5), round(float(np.percentile(acc_arr, 97.5)), 5)],
            "p_value": max(round(p_acc * 2, 4), 0.0001),
        },
        "delta_rank_ic": {
            "mean": round(float(np.mean(ic_arr)), 5),
            "ci95": [round(float(np.percentile(ic_arr, 2.5)), 5), round(float(np.percentile(ic_arr, 97.5)), 5)],
            "p_value": max(round(p_ic * 2, 4), 0.0001),
        },
    }
