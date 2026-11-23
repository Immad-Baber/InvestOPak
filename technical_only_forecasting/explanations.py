"""Phase 8: Feature Importance and SHAP Explanations."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import shap

import config as cfg

logger = logging.getLogger("technical_forecasting.explanations")


def compute_feature_importance_and_shap(
    model: Any,
    X_sample: np.ndarray,
    feature_names: List[str],
    max_shap_samples: int = 500
) -> Dict[str, Any]:
    """Compute feature importances and TreeExplainer SHAP values on a validation sample."""
    logger.info("Phase 8: Computing feature importances and SHAP values...")
    importances: Dict[str, float] = {}

    # Extract native feature importances if available
    if hasattr(model, "feature_importances_"):
        fi = model.feature_importances_
        importances = {name: float(score) for name, score in zip(feature_names, fi)}
    elif hasattr(model, "coef_"):
        # For linear/logistic models
        coef = np.mean(np.abs(model.coef_), axis=0)
        importances = {name: float(score) for name, score in zip(feature_names, coef)}

    # Sort descending
    sorted_importances = sorted(importances.items(), key=lambda x: x[1], reverse=True)
    top_15_features = [{"feature": k, "importance": round(v, 6)} for k, v in sorted_importances[:15]]

    # Check for excessive reliance on top features
    total_imp = sum(importances.values()) if importances else 1.0
    top_1_ratio = (sorted_importances[0][1] / total_imp) if sorted_importances else 0.0
    top_3_ratio = (sum(v for _, v in sorted_importances[:3]) / total_imp) if len(sorted_importances) >= 3 else 0.0

    # SHAP Explanations on validation subsample
    subsample_idx = np.random.choice(len(X_sample), size=min(max_shap_samples, len(X_sample)), replace=False)
    X_sub = X_sample[subsample_idx]

    shap_summary: Dict[str, Any] = {}
    try:
        if hasattr(model, "coef_"):
            explainer = shap.LinearExplainer(model, X_sub)
            shap_values = explainer.shap_values(X_sub)
        else:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_sub)

        # Handle multi-class shap output (list of arrays or 3D array)
        if isinstance(shap_values, list):
            mean_abs_shap = np.mean([np.mean(np.abs(sv), axis=0) for sv in shap_values], axis=0)
        elif len(shap_values.shape) == 3:
            mean_abs_shap = np.mean(np.mean(np.abs(shap_values), axis=2), axis=0)
        else:
            mean_abs_shap = np.mean(np.abs(shap_values), axis=0)

        shap_imp = sorted(zip(feature_names, mean_abs_shap), key=lambda x: x[1], reverse=True)
        shap_summary = {
            "top_shap_features": [{"feature": k, "mean_abs_shap": round(float(v), 6)} for k, v in shap_imp[:15]],
            "shap_samples_evaluated": len(X_sub),
        }
    except Exception as ex:
        logger.warning("SHAP calculation skipped or explainer incompatible: %s", ex)
        shap_summary = {"status": "skipped", "reason": str(ex)}


    return {
        "top_15_features": top_15_features,
        "concentration_metrics": {
            "top_1_feature_share_pct": round(top_1_ratio * 100.0, 2),
            "top_3_feature_share_pct": round(top_3_ratio * 100.0, 2),
            "excessive_reliance_detected": bool(top_1_ratio > 0.40 or top_3_ratio > 0.70),
        },
        "shap_summary": shap_summary,
    }
