"""Experiment A: Technical Features Only for InvestOPak Module 1.

Trains and evaluates Classifier + Regressor exclusively on technical indicators.
Serves as an empirical baseline against which the combined model is compared.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple
import pandas as pd

try:
    from ..config import settings
    from ..evaluation.backtesting import FinancialBacktester
    from ..evaluation.metrics import evaluate_classification, evaluate_regression
    from ..evaluation.walk_forward import WalkForwardSplitter
    from ..models.classifier import XGBoostDirectionClassifier
    from ..models.model_registry import ModelBundle, ModelRegistry
    from ..models.regressor import XGBoostReturnRegressor
except (ImportError, ValueError):
    from config import settings
    from evaluation.backtesting import FinancialBacktester
    from evaluation.metrics import evaluate_classification, evaluate_regression
    from evaluation.walk_forward import WalkForwardSplitter
    from models.classifier import XGBoostDirectionClassifier
    from models.model_registry import ModelBundle, ModelRegistry
    from models.regressor import XGBoostReturnRegressor

logger = logging.getLogger("investopak.module1.experiment_a")


def run_technical_only_experiment(
    df: pd.DataFrame,
    technical_features: List[str],
    save_bundle: bool = True
) -> Dict[str, Any]:
    """Execute Experiment A: Technical-only baseline."""
    logger.info("Starting Experiment A (Technical Only)...")
    splitter = WalkForwardSplitter()
    train_df, val_df, test_df, split_meta = splitter.split(df)

    X_train = train_df[technical_features]
    y_train_cls = train_df["future_direction"]
    y_train_reg = train_df["future_20_day_return_pct"]

    X_val = val_df[technical_features]
    y_val_cls = val_df["future_direction"]
    y_val_reg = val_df["future_20_day_return_pct"]

    X_test = test_df[technical_features]
    y_test_cls = test_df["future_direction"]
    y_test_reg = test_df["future_20_day_return_pct"]

    # 1. Train Classifier
    clf = XGBoostDirectionClassifier()
    clf.fit(X_train, y_train_cls, eval_set=[(X_val, y_val_cls)])

    # 2. Train Regressor
    reg = XGBoostReturnRegressor()
    reg.fit(X_train, y_train_reg, eval_set=[(X_val, y_val_reg)])

    # 3. Evaluate on untouched Test set
    test_cls_preds = clf.predict(X_test)
    test_cls_proba = clf.predict_proba(X_test)
    cls_metrics = evaluate_classification(y_test_cls.values, test_cls_preds, test_cls_proba)

    test_reg_preds = reg.predict(X_test)
    reg_metrics = evaluate_regression(y_test_reg.values, test_reg_preds)

    # 4. Financial Backtest on Test set
    # Strategy: Long when Bullish (pred == 2) or expected return > +3.0%
    signals = pd.Series((test_cls_preds == 2).astype(int), index=test_df.index)
    backtester = FinancialBacktester()
    backtest_metrics = backtester.run_backtest(test_df, signals)

    results = {
        "experiment": "Experiment A: Technical Only",
        "feature_group": "technical_indicators",
        "feature_count": len(technical_features),
        "split_metadata": split_meta,
        "classification_metrics": cls_metrics,
        "regression_metrics": reg_metrics,
        "backtest_metrics": backtest_metrics
    }

    if save_bundle:
        bundle = ModelBundle(
            classifier=clf,
            regressor=reg,
            feature_names=technical_features,
            metadata={
                "experiment": "Experiment A (Technical Only)",
                "version": "tech_only_v1.0",
                "split_metadata": split_meta,
                "metrics": results
            }
        )
        registry = ModelRegistry()
        registry.save_bundle(bundle, "technical_only_v1")

    return results
