"""Rigorous sentiment evaluation metrics with mandatory dataset provenance tagging.

Never reports accuracy without explicitly recording `dataset_name` and whether
ground-truth labels are human-verified.
"""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)

from sentiment.calibration import CLASSES, compute_brier_score, compute_ece


def evaluate_sentiment_predictions(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    probs_list: Optional[Sequence[Dict[str, float]]] = None,
    dataset_name: str = "UNSPECIFIED",
    is_human_verified: bool = False,
) -> Dict[str, Any]:
    """Compute complete classification & probabilistic metrics for 3-class sentiment."""
    if not dataset_name or dataset_name == "UNSPECIFIED":
        raise ValueError("dataset_name must be explicitly provided whenever reporting evaluation metrics.")
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have equal length.")
    if len(y_true) == 0:
        return {
            "dataset_name": dataset_name,
            "is_human_verified": is_human_verified,
            "sample_size": 0,
            "error": "Empty evaluation set.",
        }

    yt = [str(x).upper() for x in y_true]
    yp = [str(x).upper() for x in y_pred]

    acc = float(accuracy_score(yt, yp))
    macro_f1 = float(f1_score(yt, yp, labels=list(CLASSES), average="macro", zero_division=0))
    weighted_f1 = float(f1_score(yt, yp, labels=list(CLASSES), average="weighted", zero_division=0))

    prec, rec, f1, supp = precision_recall_fscore_support(
        yt, yp, labels=list(CLASSES), zero_division=0
    )
    per_class = {
        cls: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1[i]), 4),
            "support": int(supp[i]),
        }
        for i, cls in enumerate(CLASSES)
    }

    cm = confusion_matrix(yt, yp, labels=list(CLASSES)).tolist()

    ll_val: Optional[float] = None
    ece_val: Optional[float] = None
    brier_val: Optional[float] = None

    if probs_list is not None and len(probs_list) == len(yt):
        # sklearn.metrics.log_loss requires labels in lexicographical order matching prob_mat columns
        ll_labels = sorted(CLASSES)  # ['NEGATIVE', 'NEUTRAL', 'POSITIVE']
        prob_mat = np.array(
            [[max(1e-7, float(p.get(c, 0.0))) for c in ll_labels] for p in probs_list],
            dtype=float,
        )
        prob_mat = prob_mat / prob_mat.sum(axis=1, keepdims=True)
        try:
            ll_val = round(float(log_loss(yt, prob_mat, labels=ll_labels)), 6)
        except Exception:
            ll_val = None
        ece_val = compute_ece(yt, probs_list)
        brier_val = compute_brier_score(yt, probs_list)

    return {
        "dataset_name": dataset_name,
        "is_human_verified": is_human_verified,
        "sample_size": len(yt),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "log_loss": ll_val,
        "brier_score": brier_val,
        "expected_calibration_error": ece_val,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": list(CLASSES),
            "matrix": cm,
        },
    }


def evaluate_stratified(
    records: Sequence[Dict[str, Any]],
    group_key: str,
    dataset_name: str,
    is_human_verified: bool = False,
    min_group_size: int = 5,
) -> Dict[str, Any]:
    """Evaluate predictions broken down by language, source, year, text_coverage, etc."""
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        g = str(rec.get(group_key) or "UNKNOWN")
        grouped.setdefault(g, []).append(rec)

    out: Dict[str, Any] = {}
    for g_val, items in sorted(grouped.items()):
        if len(items) < min_group_size:
            out[g_val] = {"sample_size": len(items), "skipped": f"sample_size < {min_group_size}"}
            continue
        out[g_val] = evaluate_sentiment_predictions(
            y_true=[x["gold_label"] for x in items],
            y_pred=[x["pred_label"] for x in items],
            probs_list=[x["probabilities"] for x in items if "probabilities" in x] or None,
            dataset_name=f"{dataset_name}[{group_key}={g_val}]",
            is_human_verified=is_human_verified,
        )
    return out


def compute_cross_model_agreement(
    preds_a: Sequence[str],
    preds_b: Sequence[str],
    model_a_name: str,
    model_b_name: str,
    dataset_name: str,
) -> Dict[str, Any]:
    """Unlabelled diagnostic comparison between two models (explicitly NOT ground-truth accuracy)."""
    if len(preds_a) != len(preds_b) or not preds_a:
        return {"sample_size": 0, "agreement_rate": None, "cohen_kappa": None}
    a = [str(x).upper() for x in preds_a]
    b = [str(x).upper() for x in preds_b]
    agree = sum(1 for x, y in zip(a, b) if x == y) / len(a)
    try:
        kappa = float(cohen_kappa_score(a, b, labels=list(CLASSES)))
    except Exception:
        kappa = 0.0
    cm = confusion_matrix(a, b, labels=list(CLASSES)).tolist()
    return {
        "evaluation_type": "UNLABELLED_CROSS_MODEL_AGREEMENT_NOT_GROUND_TRUTH",
        "dataset_name": dataset_name,
        "model_a": model_a_name,
        "model_b": model_b_name,
        "sample_size": len(a),
        "agreement_rate": round(agree, 4),
        "cohen_kappa": round(kappa, 4),
        "model_a_distribution": dict(Counter(a)),
        "model_b_distribution": dict(Counter(b)),
        "cross_tab_matrix": {"labels": list(CLASSES), "rows_model_a_cols_model_b": cm},
    }
