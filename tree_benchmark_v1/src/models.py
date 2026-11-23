"""Model Factory for Tree Ensemble Benchmark.

Defines identical architectures across:
1. XGBoost (Production Baseline)
2. RandomForestClassifier
3. ExtraTreesClassifier
4. HistGradientBoostingClassifier
"""
from __future__ import annotations

from typing import Any, Dict
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import xgboost as xgb

FEATURE_NAMES = [
    "ret_1d",
    "ret_5d",
    "ret_20d",
    "vol_20d",
    "dist_sma_20",
    "dist_sma_50",
    "dist_sma_200",
    "vol_ratio_20d",
    "rel_ret_20d_vs_kse100",
    "rolling_beta_60d",
    "cs_rank_ret_20d",
    "cs_rank_volume",
    "cs_rank_volatility",
    "cs_rank_rel_ret",
]


def get_three_class_models(seed: int = 42) -> Dict[str, Any]:
    """Return dict of 3-class model pipelines."""
    return {
        "XGBoost": xgb.XGBClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=3.0,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=-1,
        ),
        "RandomForest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=150,
                max_depth=10,
                min_samples_leaf=20,
                max_features="sqrt",
                random_state=seed,
                n_jobs=-1,
            )),
        ]),
        "ExtraTrees": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", ExtraTreesClassifier(
                n_estimators=150,
                max_depth=10,
                min_samples_leaf=20,
                max_features="sqrt",
                random_state=seed,
                n_jobs=-1,
            )),
        ]),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=4,
            learning_rate=0.04,
            l2_regularization=3.0,
            min_samples_leaf=20,
            random_state=seed,
        ),
    }


def get_binary_models(seed: int = 42) -> Dict[str, Any]:
    """Return dict of binary classification model pipelines."""
    return {
        "XGBoost": xgb.XGBClassifier(
            n_estimators=120,
            max_depth=4,
            learning_rate=0.04,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1.0,
            reg_lambda=3.0,
            objective="binary:logistic",
            eval_metric="logloss",
            random_state=seed,
            n_jobs=-1,
        ),
        "RandomForest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=150,
                max_depth=10,
                min_samples_leaf=20,
                max_features="sqrt",
                random_state=seed,
                n_jobs=-1,
            )),
        ]),
        "ExtraTrees": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("clf", ExtraTreesClassifier(
                n_estimators=150,
                max_depth=10,
                min_samples_leaf=20,
                max_features="sqrt",
                random_state=seed,
                n_jobs=-1,
            )),
        ]),
        "HistGradientBoosting": HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=4,
            learning_rate=0.04,
            l2_regularization=3.0,
            min_samples_leaf=20,
            random_state=seed,
        ),
    }
