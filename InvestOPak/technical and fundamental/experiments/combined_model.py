"""Experiment C: Combined Technical + Fundamental Model for InvestOPak Module 1.

Trains and evaluates Classifier + Regressor on the unified feature matrix (all technical +
all fundamental ratios). Tests whether fundamental factors add alpha and reduce drawdowns
over technical-only baselines under strict walk-forward evaluation.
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

logger = logging.getLogger("investopak.module1.experiment_c")


def run_combined_experiment(
    df: pd.DataFrame,
    combined_features: List[str],
    save_bundle: bool = True
) -> Dict[str, Any]:
    """Execute Experiment C: Combined Technical + Fundamental model."""
    logger.info("Starting Experiment C (Combined Technical + Fundamental)...")
    splitter = WalkForwardSplitter()
    train_df, val_df, test_df, split_meta = splitter.split(df)

    X_train = train_df[combined_features]
    y_train_cls = train_df["future_direction"]
    y_train_reg = train_df["future_20_day_return_pct"]

    X_val = val_df[combined_features]
    y_val_cls = val_df["future_direction"]
    y_val_reg = val_df["future_20_day_return_pct"]

    X_test = test_df[combined_features]
    y_test_cls = test_df["future_direction"]
    y_test_reg = test_df["future_20_day_return_pct"]

    # 1. Train Combined Classifier
    clf = XGBoostDirectionClassifier()
    clf.fit(X_train, y_train_cls, eval_set=[(X_val, y_val_cls)])

    # 2. Train Combined Regressor
    reg = XGBoostReturnRegressor()
    reg.fit(X_train, y_train_reg, eval_set=[(X_val, y_val_reg)])

    # 3. Evaluate on untouched Test set
    test_cls_preds = clf.predict(X_test)
    test_cls_proba = clf.predict_proba(X_test)
    cls_metrics = evaluate_classification(y_test_cls.values, test_cls_preds, test_cls_proba)

    test_reg_preds = reg.predict(X_test)
    reg_metrics = evaluate_regression(y_test_reg.values, test_reg_preds)

    # 4. Financial Backtest on Test set
    signals = pd.Series((test_cls_preds == 2).astype(int), index=test_df.index)
    backtester = FinancialBacktester()
    backtest_metrics = backtester.run_backtest(test_df, signals)

    results = {
        "experiment": "Experiment C: Combined Technical + Fundamental",
        "feature_group": "combined_features",
        "feature_count": len(combined_features),
        "split_metadata": split_meta,
        "classification_metrics": cls_metrics,
        "regression_metrics": reg_metrics,
        "backtest_metrics": backtest_metrics
    }

    if save_bundle:
        bundle = ModelBundle(
            classifier=clf,
            regressor=reg,
            feature_names=combined_features,
            metadata={
                "experiment": "Experiment C (Combined Model)",
                "version": "combined_v1.0",
                "split_metadata": split_meta,
                "metrics": results
            }
        )
        registry = ModelRegistry()
        registry.save_bundle(bundle, "combined_v1")

    return results
