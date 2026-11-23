"""Phase 10: Statistical Reliability, 95% Block Bootstrap Confidence Intervals & Paired Significance Tests."""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import accuracy_score, f1_score, log_loss

logger = logging.getLogger("multimodal.stats")


def precompute_date_block_bootstrap_samples(
    trading_dates: pd.Series,
    block_sessions: int = 20,
    n_boot: int = 200,
    seed: int = 42,
) -> List[np.ndarray]:
    """Precompute 20-session date-block bootstrap sample indices for valid time-series CI."""
    rng = np.random.default_rng(seed)
    unique_dates = sorted(trading_dates.unique())
    date_to_block = {d: (i // block_sessions) for i, d in enumerate(unique_dates)}
    block_ids = trading_dates.map(date_to_block).to_numpy()
    n_blocks = int(block_ids.max()) + 1

    block_indices = [np.where(block_ids == b)[0] for b in range(n_blocks)]

    boot_samples = []
    for _ in range(n_boot):
        chosen_blocks = rng.choice(n_blocks, size=n_blocks, replace=True)
        boot_samples.append(np.concatenate([block_indices[b] for b in chosen_blocks]))

    return boot_samples


def compute_bootstrap_ci(
    boot_samples: List[np.ndarray],
    y_true: np.ndarray,
    y_probs: np.ndarray
) -> Dict[str, Dict[str, float]]:
    """Compute 95% bootstrap confidence intervals for Accuracy, Macro F1, and Log Loss."""
    acc_vals = []
    f1_vals = []
    ll_vals = []

    y_pred = np.argmax(y_probs, axis=1)

    for idx in boot_samples:
        yt = y_true[idx]
        yp = y_pred[idx]
        ypr = y_probs[idx]

        acc_vals.append(float(accuracy_score(yt, yp)))
        f1_vals.append(float(f1_score(yt, yp, average="macro", zero_division=0)))
        ll_vals.append(float(log_loss(yt, ypr, labels=[0, 1, 2])))

    return {
        "accuracy_ci95": {
            "ci_low": round(float(np.percentile(acc_vals, 2.5)), 4),
            "ci_high": round(float(np.percentile(acc_vals, 97.5)), 4),
            "mean": round(float(np.mean(acc_vals)), 4),
        },
        "macro_f1_ci95": {
            "ci_low": round(float(np.percentile(f1_vals, 2.5)), 4),
            "ci_high": round(float(np.percentile(f1_vals, 97.5)), 4),
            "mean": round(float(np.mean(f1_vals)), 4),
        },
        "log_loss_ci95": {
            "ci_low": round(float(np.percentile(ll_vals, 2.5)), 4),
            "ci_high": round(float(np.percentile(ll_vals, 97.5)), 4),
            "mean": round(float(np.mean(ll_vals)), 4),
        },
    }


def compute_paired_mcnemar_test(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray
) -> Dict[str, Any]:
    """Compute McNemar contingency table and test statistic between Model A and Model B."""
    pred_a = np.argmax(probs_a, axis=1)
    pred_b = np.argmax(probs_b, axis=1)

    correct_a = (pred_a == y_true)
    correct_b = (pred_b == y_true)

    # Contingency cells:
    # n00: both wrong, n01: A wrong B right, n10: A right B wrong, n11: both right
    n01 = int(np.sum((~correct_a) & correct_b))
    n10 = int(np.sum(correct_a & (~correct_b)))

    # McNemar chi2 with continuity correction
    if (n01 + n10) > 0:
        chi2 = float(((abs(n01 - n10) - 1.0) ** 2) / (n01 + n10))
        # p-value from chi2 with 1 df
        from scipy.stats import chi2 as chi2_dist
        p_val = float(1.0 - chi2_dist.cdf(chi2, df=1))
    else:
        chi2 = 0.0
        p_val = 1.0

    return {
        "n_model_a_correct_only": n10,
        "n_model_b_correct_only": n01,
        "mcnemar_chi2": round(chi2, 4),
        "p_value": round(p_val, 6),
        "statistically_significant_at_05": bool(p_val < 0.05),
    }
