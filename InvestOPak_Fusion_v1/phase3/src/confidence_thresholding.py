"""Confidence Thresholding & Selective Prediction Module for Phase 3.

Evaluates selective prediction with abstention across confidence thresholds:
- Abstains when max predicted probability is below threshold tau.
- Reports coverage (%), accepted N, accuracy, macro-F1, accepted class distribution, and ECE.
- Explicitly flags coverage trade-off.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from .evaluation_metrics import compute_ece

logger = logging.getLogger("phase3.confidence")


def evaluate_confidence_thresholds(
    y_true: np.ndarray,
    probs: np.ndarray,
    thresholds: List[float] = [0.35, 0.38, 0.40, 0.42, 0.45, 0.48, 0.50, 0.55],
) -> List[Dict[str, Any]]:
    """Evaluate performance across confidence thresholds."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    total_n = len(y_true)

    results = []

    # Full coverage baseline
    full_acc = float(accuracy_score(y_true, predictions))
    full_f1 = float(f1_score(y_true, predictions, average="macro", zero_division=0))
    full_ece = compute_ece(y_true, probs)
    full_counts = np.bincount(predictions, minlength=3).tolist()

    results.append({
        "threshold": 0.0,
        "coverage_pct": 100.0,
        "n_accepted": total_n,
        "n_abstained": 0,
        "accuracy": round(full_acc, 4),
        "macro_f1": round(full_f1, 4),
        "accepted_class_dist": {
            "Bearish_0": full_counts[0],
            "Sideways_1": full_counts[1],
            "Bullish_2": full_counts[2],
        },
        "ece": round(full_ece, 4),
        "note": "Full coverage baseline (no abstention)",
    })

    for tau in thresholds:
        accepted_mask = confidences >= tau
        n_acc = int(np.sum(accepted_mask))
        cov_pct = (n_acc / total_n) * 100.0

        if n_acc < 30:
            results.append({
                "threshold": tau,
                "coverage_pct": round(cov_pct, 2),
                "n_accepted": n_acc,
                "n_abstained": total_n - n_acc,
                "accuracy": None,
                "macro_f1": None,
                "accepted_class_dist": {},
                "ece": None,
                "note": "Insufficient sample size (N < 30)",
            })
            continue

        y_acc = y_true[accepted_mask]
        p_acc = predictions[accepted_mask]
        probs_acc = probs[accepted_mask]

        acc = float(accuracy_score(y_acc, p_acc))
        f1 = float(f1_score(y_acc, p_acc, average="macro", zero_division=0))
        ece = compute_ece(y_acc, probs_acc)
        counts = np.bincount(p_acc, minlength=3).tolist()

        results.append({
            "threshold": tau,
            "coverage_pct": round(cov_pct, 2),
            "n_accepted": n_acc,
            "n_abstained": total_n - n_acc,
            "accuracy": round(acc, 4),
            "macro_f1": round(f1, 4),
            "accepted_class_dist": {
                "Bearish_0": counts[0],
                "Sideways_1": counts[1],
                "Bullish_2": counts[2],
            },
            "ece": round(ece, 4),
            "note": f"Accepted at tau={tau:.2f} ({cov_pct:.1f}% coverage)",
        })

    return results
