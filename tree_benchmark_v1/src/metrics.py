"""Statistical and Evaluation Metrics for Tree Ensemble Benchmark.

Implements:
1. Multi-Class Evaluation (Accuracy, Balanced Accuracy, Macro F1, Log Loss, OvR ROC-AUC, Rank IC, Pearson IC).
2. Binary Evaluation (Accuracy, Balanced Accuracy, Precision, Recall, F1, Log Loss, ROC-AUC, Rank IC).
3. Newey-West HAC t-statistics (lag=20).
4. Paired Date-Block Bootstrap (1,000 resamples, 20-session blocks) for deltas, 95% CIs, and p-values.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_newey_west_t_stat(series: np.ndarray, max_lag: int = 20) -> float:
    """Compute Newey-West HAC t-statistic for a 1D time-series mean."""
    s = series[~np.isnan(series)]
    T = len(s)
    if T < max_lag + 2:
        return 0.0

    mean_val = np.mean(s)
    demeaned = s - mean_val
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


def evaluate_three_class_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    fwd_ret: np.ndarray,
    dates: np.ndarray,
    train_prior: np.ndarray,
) -> Dict[str, Any]:
    """Calculate multi-class and financial metrics against baselines."""
    preds = np.argmax(probs, axis=1)

    # Classification metrics
    acc = float(accuracy_score(y_true, preds))
    bacc = float(balanced_accuracy_score(y_true, preds))
    f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    loss = float(log_loss(y_true, probs, labels=[0, 1, 2]))

    # Multi-class OvR ROC-AUC
    try:
        auc_macro = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
        auc_weighted = float(roc_auc_score(y_true, probs, multi_class="ovr", average="weighted"))
    except Exception:
        auc_macro = float("nan")
        auc_weighted = float("nan")

    # Baselines
    majority_class = int(np.argmax(train_prior))
    majority_preds = np.full_like(y_true, majority_class)
    majority_acc = float(accuracy_score(y_true, majority_preds))
    acc_skill = acc - majority_acc

    uniform_loss = float(np.log(3.0))
    prior_probs = np.tile(train_prior, (len(y_true), 1))
    prior_loss = float(log_loss(y_true, prior_probs, labels=[0, 1, 2]))

    logloss_skill_vs_prior = prior_loss - loss
    logloss_skill_vs_uniform = uniform_loss - loss

    # Continuous score = P(Bullish) - P(Bearish)
    score = probs[:, 2] - probs[:, 0]
    pearson_ic = float(np.corrcoef(score, fwd_ret)[0, 1]) if np.std(score) > 0 and np.std(fwd_ret) > 0 else 0.0

    rank_corr, _ = stats.spearmanr(score, fwd_ret)
    spearman_ic = float(rank_corr) if not np.isnan(rank_corr) else 0.0

    # Daily cross-sectional ICs
    df_eval = pd.DataFrame({"date": dates, "score": score, "ret": fwd_ret})
    daily_ics = []
    for dt, grp in df_eval.groupby("date"):
        if len(grp) >= 10 and grp["score"].std() > 1e-6 and grp["ret"].std() > 1e-6:
            r, _ = stats.spearmanr(grp["score"], grp["ret"])
            if not np.isnan(r):
                daily_ics.append(r)

    daily_ics_arr = np.array(daily_ics)
    mean_daily_ic = float(np.mean(daily_ics_arr)) if len(daily_ics_arr) > 0 else 0.0
    nw_t = compute_newey_west_t_stat(daily_ics_arr, max_lag=20) if len(daily_ics_arr) > 20 else 0.0

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bacc, 4),
        "macro_f1": round(f1, 4),
        "log_loss": round(loss, 4),
        "roc_auc_ovr_macro": round(auc_macro, 4) if not np.isnan(auc_macro) else None,
        "roc_auc_ovr_weighted": round(auc_weighted, 4) if not np.isnan(auc_weighted) else None,
        "majority_acc": round(majority_acc, 4),
        "acc_skill": round(acc_skill, 4),
        "uniform_loss": round(uniform_loss, 4),
        "prior_loss": round(prior_loss, 4),
        "logloss_skill_vs_prior": round(logloss_skill_vs_prior, 4),
        "logloss_skill_vs_uniform": round(logloss_skill_vs_uniform, 4),
        "pearson_ic": round(pearson_ic, 4),
        "spearman_rank_ic": round(spearman_ic, 4),
        "daily_ic_mean": round(mean_daily_ic, 4),
        "daily_ic_nw_t": round(nw_t, 2),
        "test_n": len(y_true),
    }


def evaluate_binary_predictions(
    y_true: np.ndarray,
    probs_pos: np.ndarray,
    fwd_ret: np.ndarray,
    dates: np.ndarray,
    train_prior_pos: float,
) -> Dict[str, Any]:
    """Calculate binary classification and financial metrics."""
    preds = (probs_pos > 0.5).astype(int)

    acc = float(accuracy_score(y_true, preds))
    bacc = float(balanced_accuracy_score(y_true, preds))
    prec = float(precision_score(y_true, preds, zero_division=0))
    rec = float(recall_score(y_true, preds, zero_division=0))
    f1 = float(f1_score(y_true, preds, zero_division=0))

    probs_2d = np.column_stack([1.0 - probs_pos, probs_pos])
    loss = float(log_loss(y_true, probs_2d, labels=[0, 1]))

    try:
        auc = float(roc_auc_score(y_true, probs_pos))
    except Exception:
        auc = float("nan")

    majority_label = int(train_prior_pos >= 0.5)
    majority_preds = np.full_like(y_true, majority_label)
    majority_acc = float(accuracy_score(y_true, majority_preds))
    acc_skill = acc - majority_acc

    uniform_loss = float(np.log(2.0))
    prior_probs_2d = np.tile([1.0 - train_prior_pos, train_prior_pos], (len(y_true), 1))
    prior_loss = float(log_loss(y_true, prior_probs_2d, labels=[0, 1]))

    logloss_skill_vs_prior = prior_loss - loss
    logloss_skill_vs_uniform = uniform_loss - loss

    score = probs_pos
    rank_corr, _ = stats.spearmanr(score, fwd_ret)
    spearman_ic = float(rank_corr) if not np.isnan(rank_corr) else 0.0

    df_eval = pd.DataFrame({"date": dates, "score": score, "ret": fwd_ret})
    daily_ics = []
    for dt, grp in df_eval.groupby("date"):
        if len(grp) >= 10 and grp["score"].std() > 1e-6 and grp["ret"].std() > 1e-6:
            r, _ = stats.spearmanr(grp["score"], grp["ret"])
            if not np.isnan(r):
                daily_ics.append(r)

    daily_ics_arr = np.array(daily_ics)
    mean_daily_ic = float(np.mean(daily_ics_arr)) if len(daily_ics_arr) > 0 else 0.0
    nw_t = compute_newey_west_t_stat(daily_ics_arr, max_lag=20) if len(daily_ics_arr) > 20 else 0.0

    return {
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bacc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "log_loss": round(loss, 4),
        "roc_auc": round(auc, 4) if not np.isnan(auc) else None,
        "majority_acc": round(majority_acc, 4),
        "acc_skill": round(acc_skill, 4),
        "uniform_loss": round(uniform_loss, 4),
        "prior_loss": round(prior_loss, 4),
        "logloss_skill_vs_prior": round(logloss_skill_vs_prior, 4),
        "logloss_skill_vs_uniform": round(logloss_skill_vs_uniform, 4),
        "spearman_rank_ic": round(spearman_ic, 4),
        "daily_ic_mean": round(mean_daily_ic, 4),
        "daily_ic_nw_t": round(nw_t, 2),
        "test_n": len(y_true),
    }


def paired_date_block_bootstrap(
    dates: np.ndarray,
    y_true: np.ndarray,
    loss_base: np.ndarray,
    loss_model: np.ndarray,
    score_base: np.ndarray,
    score_model: np.ndarray,
    fwd_ret: np.ndarray,
    acc_base: np.ndarray,
    acc_model: np.ndarray,
    n_resamples: int = 1000,
    block_size: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired date-block bootstrap on difference in log loss, rank IC, and accuracy."""
    unique_dates = np.unique(dates)
    n_dates = len(unique_dates)
    n_blocks = max(1, n_dates // block_size)

    date_blocks = [unique_dates[i * block_size : min((i + 1) * block_size, n_dates)] for i in range(n_blocks)]
    block_row_indices = [np.where(np.isin(dates, block))[0] for block in date_blocks]

    rng = np.random.default_rng(seed)
    delta_loss_samples = []
    delta_ic_samples = []
    delta_acc_samples = []

    for _ in range(n_resamples):
        sampled_block_indices = rng.choice(len(block_row_indices), size=len(block_row_indices), replace=True)
        sampled_idx = np.concatenate([block_row_indices[b] for b in sampled_block_indices])

        if len(sampled_idx) < 100:
            continue

        d_loss = float(np.mean(loss_base[sampled_idx]) - np.mean(loss_model[sampled_idx]))
        d_acc = float(np.mean(acc_model[sampled_idx]) - np.mean(acc_base[sampled_idx]))

        r_base, _ = stats.spearmanr(score_base[sampled_idx], fwd_ret[sampled_idx])
        r_mod, _ = stats.spearmanr(score_model[sampled_idx], fwd_ret[sampled_idx])
        d_ic = float(r_mod - r_base)

        delta_loss_samples.append(d_loss)
        delta_acc_samples.append(d_acc)
        delta_ic_samples.append(d_ic)

    loss_arr = np.array(delta_loss_samples)
    acc_arr = np.array(delta_acc_samples)
    ic_arr = np.array(delta_ic_samples)

    loss_p = float(np.mean(loss_arr <= 0)) if np.mean(loss_arr) > 0 else float(np.mean(loss_arr >= 0))
    acc_p = float(np.mean(acc_arr <= 0)) if np.mean(acc_arr) > 0 else float(np.mean(acc_arr >= 0))
    ic_p = float(np.mean(ic_arr <= 0)) if np.mean(ic_arr) > 0 else float(np.mean(ic_arr >= 0))

    return {
        "delta_log_loss_mean": round(float(np.mean(loss_arr)), 5),
        "delta_log_loss_ci95": [round(float(np.percentile(loss_arr, 2.5)), 5), round(float(np.percentile(loss_arr, 97.5)), 5)],
        "delta_log_loss_p_value": max(round(loss_p * 2, 4), 0.0001),
        "delta_accuracy_mean": round(float(np.mean(acc_arr)), 5),
        "delta_accuracy_ci95": [round(float(np.percentile(acc_arr, 2.5)), 5), round(float(np.percentile(acc_arr, 97.5)), 5)],
        "delta_accuracy_p_value": max(round(acc_p * 2, 4), 0.0001),
        "delta_ic_mean": round(float(np.mean(ic_arr)), 5),
        "delta_ic_ci95": [round(float(np.percentile(ic_arr, 2.5)), 5), round(float(np.percentile(ic_arr, 97.5)), 5)],
        "delta_ic_p_value": max(round(ic_p * 2, 4), 0.0001),
    }
