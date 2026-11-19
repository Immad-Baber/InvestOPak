"""XGBoost Return Regressor for InvestOPak Module 1.

Predicts continuous expected 20-trading-day forward return percentage:
    future_return_pct = ((price[t+20] / price[t]) - 1) * 100
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd
import xgboost as xgb

try:
    from ..config import settings
except (ImportError, ValueError):
    from config import settings

logger = logging.getLogger("investopak.module1.regressor")


class XGBoostReturnRegressor:
    """Estimator 2: XGBoost Continuous Return Regressor."""

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        self.params = params or settings.XGB_REGRESSOR_PARAMS.copy()
        self.model: Optional[xgb.XGBRegressor] = None
        self.feature_names: List[str] = []
        self.is_fitted: bool = False

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        eval_set: Optional[List[tuple]] = None,
        verbose: bool = False
    ) -> XGBoostReturnRegressor:
        """Fit regressor on training feature matrix and continuous return targets."""
        self.feature_names = list(X.columns)
        self.model = xgb.XGBRegressor(**self.params)

        self.model.fit(
            X,
            y.astype(float),
            eval_set=eval_set,
            verbose=verbose
        )
        self.is_fitted = True
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict expected 20-day percentage returns."""
        if not self.is_fitted or self.model is None:
            raise RuntimeError("Regressor has not been fitted yet.")
        return self.model.predict(X[self.feature_names])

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
        self.model = xgb.XGBRegressor(**self.params)
        self.model.load_model(filepath)
        self.feature_names = feature_names
        self.is_fitted = True
