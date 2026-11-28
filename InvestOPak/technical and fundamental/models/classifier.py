"""XGBoost Multiclass Direction Classifier for InvestOPak Module 1.

Predicts 20-trading-day forward market direction:
- BULLISH  (Label 2)
- SIDEWAYS (Label 1)
- BEARISH  (Label 0)
Returns calibrated class probability distributions.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.utils.class_weight import compute_sample_weight

try:
    from ..config import settings
except (ImportError, ValueError):
    from config import settings

logger = logging.getLogger("investopak.module1.classifier")


class XGBoostDirectionClassifier:
    """Estimator 1: XGBoost Multiclass Direction Classifier."""

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        self.params = params or settings.XGB_CLASSIFIER_PARAMS.copy()
        self.model: Optional[xgb.XGBClassifier] = None
        self.feature_names: List[str] = []
        self.is_fitted: bool = False

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        eval_set: Optional[List[tuple]] = None,
        verbose: bool = False,
        sample_weight: Optional[np.ndarray] = None,
        balance_classes: bool = False,
    ) -> XGBoostDirectionClassifier:
        """Fit classifier on training feature matrix and direction targets."""
        self.feature_names = list(X.columns)
        self.model = xgb.XGBClassifier(**self.params)

        # Ensure y is 0, 1, 2 integer type
        y_int = y.astype(int)
        if sample_weight is None and balance_classes:
            sample_weight = compute_sample_weight(class_weight="balanced", y=y_int)

        self.model.fit(
            X,
            y_int,
            sample_weight=sample_weight,
            eval_set=eval_set,
            verbose=verbose
        )
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict integer class labels (0, 1, 2)."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Classifier has not been fitted yet.")
        return self.model.predict(X[self.feature_names])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict class probability distribution [P(Bear), P(Side), P(Bull)]."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Classifier has not been fitted yet.")
        probs = self.model.predict_proba(X[self.feature_names])
        # Ensure probabilities sum strictly to 1.0 per row
        sums = probs.sum(axis=1, keepdims=True)
        sums[sums == 0] = 1.0
        return probs / sums

    def predict_dict(self, X: pd.DataFrame) -> List[Dict[str, Any]]:
        """Return human-readable direction and probability dictionary."""
        probs = self.predict_proba(X)
        preds = self.predict(X)
        results = []
        for i in range(len(X)):
            dir_str = settings.REVERSE_DIRECTION_MAP.get(int(preds[i]), "SIDEWAYS")
            results.append({
                "predicted_direction": dir_str,
                "direction_probabilities": {
                    "BEARISH": float(round(probs[i][0], 4)),
                    "SIDEWAYS": float(round(probs[i][1], 4)),
                    "BULLISH": float(round(probs[i][2], 4))
                },
                "confidence_pct": float(round(float(np.max(probs[i])) * 100.0, 1))
            })
        return results

    def get_feature_importances(self) -> Dict[str, float]:
        """Return relative feature importance scores."""
        if not self.is_fitted or self.model is None:
            return {}
        imp = self.model.feature_importances_
        return {f: float(imp[i]) for i, f in enumerate(self.feature_names)}

    def save(self, filepath: str) -> None:
        """Save fitted model to JSON or UBJ format."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Cannot save unfitted model.")
        self.model.save_model(filepath)

    def load(self, filepath: str, feature_names: List[str]) -> None:
        """Load fitted model from file."""
        self.model = xgb.XGBClassifier(**self.params)
        self.model.load_model(filepath)
        self.feature_names = feature_names
        self.is_fitted = True
