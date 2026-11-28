"""Experiment B: Fundamental Features Only for InvestOPak Module 1.

Trains and evaluates Classifier + Regressor exclusively on point-in-time financial ratios.
Evaluates the standalone predictive power of valuation, profitability, solvency, and growth.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple
import numpy as np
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

logger = logging.getLogger("investopak.module1.experiment_b")


def run_fundamental_only_experiment(
    df: pd.DataFrame,
    fundamental_features: List[str],
    save_bundle: bool = True
) -> Dict[str, Any]:
    """Execute Experiment B: Fundamental-only baseline on active fundamental rows with balanced weights."""
    logger.info("Starting Experiment B (Fundamental Only)...")
    work_df = df.copy()
    if "fund_has_data" in work_df.columns:
        active_df = work_df[work_df["fund_has_data"] == 1].copy()
        if len(active_df) >= 200:
            logger.info(
                "Restricting Experiment B to rows with published fundamentals (fund_has_data==1): %d -> %d rows",
                len(work_df), len(active_df)
            )
            work_df = active_df

    splitter = WalkForwardSplitter()
    train_df, val_df, test_df, split_meta = splitter.split(work_df)

    X_train = train_df[fundamental_features]
    y_train_cls = train_df["future_direction"]
    y_train_reg = train_df["future_20_day_return_pct"]

    X_val = val_df[fundamental_features]
    y_val_cls = val_df["future_direction"]
    y_val_reg = val_df["future_20_day_return_pct"]

    X_test = test_df[fundamental_features]
    y_test_cls = test_df["future_direction"]
    y_test_reg = test_df["future_20_day_return_pct"]

    # 1. Train Classifier with balanced class weights to prevent single-class collapse
    clf = XGBoostDirectionClassifier()
    clf.fit(X_train, y_train_cls, eval_set=[(X_val, y_val_cls)], balance_classes=True)

    # 2. Train Regressor
    reg = XGBoostReturnRegressor()
    reg.fit(X_train, y_train_reg, eval_set=[(X_val, y_val_reg)])

    # 3. Evaluate on untouched Test set
    test_cls_preds = clf.predict(X_test)
    test_cls_proba = clf.predict_proba(X_test)
    cls_metrics = evaluate_classification(y_test_cls.values, test_cls_preds, test_cls_proba)
    unique_pred_classes = int(len(np.unique(test_cls_preds)))
    class_collapse = unique_pred_classes <= 1 or cls_metrics.get("balanced_accuracy", 0.0) <= 0.334

    test_reg_preds = reg.predict(X_test)
    reg_metrics = evaluate_regression(y_test_reg.values, test_reg_preds)

    # 4. Financial Backtest on Test set
    signals = pd.Series((test_cls_preds == 2).astype(int), index=test_df.index)
    backtester = FinancialBacktester()
    backtest_metrics = backtester.run_backtest(test_df, signals)

    results = {
        "experiment": "Experiment B: Fundamental Only",
        "feature_group": "fundamental_ratios",
        "feature_count": len(fundamental_features),
        "active_fundamental_rows_only": True,
        "unique_predicted_classes": unique_pred_classes,
        "class_collapse_detected": bool(class_collapse),
        "split_metadata": split_meta,
        "classification_metrics": cls_metrics,
        "regression_metrics": reg_metrics,
        "backtest_metrics": backtest_metrics
    }

    if save_bundle:
        bundle = ModelBundle(
            classifier=clf,
            regressor=reg,
            feature_names=fundamental_features,
            metadata={
                "experiment": "Experiment B (Fundamental Only)",
                "version": "fund_only_v1.1_balanced",
                "active_fundamental_rows_only": True,
                "class_collapse_detected": bool(class_collapse),
                "split_metadata": split_meta,
                "metrics": results
            }
        )
        registry = ModelRegistry()
        registry.save_bundle(bundle, "fundamental_only_v1")

    return results
