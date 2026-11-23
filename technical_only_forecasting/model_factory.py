"""Phase 4 & Phase 6: Model Factory, Candidates, and Fast Hyperparameter Optimization."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss, mean_squared_error
import xgboost as xgb

import config as cfg

logger = logging.getLogger("technical_forecasting.models")


def fit_temperature_scaler(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit temperature parameter T > 0 on validation logits using cross-entropy loss."""
    def loss_func(t_val):
        t = max(t_val[0], 0.05)
        scaled_logits = logits / t
        # Stable softmax
        exp_l = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
        probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        return log_loss(y_true, probs, labels=[0, 1, 2])

    res = minimize(loss_func, [1.0], bounds=[(0.05, 5.0)], method="L-BFGS-B")
    return float(res.x[0]) if res.success else 1.0


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling to probability simplex."""
    t = max(temperature, 0.05)
    log_p = np.log(np.clip(probs, 1e-12, 1.0))
    scaled = log_p / t
    exp_s = np.exp(scaled - np.max(scaled, axis=1, keepdims=True))
    return exp_s / np.sum(exp_s, axis=1, keepdims=True)


def get_candidate_classifier(
    family: str,
    params: Optional[Dict[str, Any]] = None,
    seed: int = 42
) -> Any:
    """Instantiate classifier with appropriate parameters."""
    p = params or {}
    if family == "logistic":
        c_val = p.get("C", 0.1)
        return LogisticRegression(
            C=c_val,
            max_iter=500,
            solver="lbfgs",
            random_state=seed,
            class_weight="balanced"
        )
    elif family == "random_forest":
        return RandomForestClassifier(
            n_estimators=p.get("n_estimators", 100),
            max_depth=p.get("max_depth", 8),
            min_samples_leaf=p.get("min_samples_leaf", 50),
            random_state=seed,
            n_jobs=-1,
            class_weight="balanced_subsample"
        )
    elif family == "hist_gbdt":
        return HistGradientBoostingClassifier(
            learning_rate=p.get("learning_rate", 0.05),
            max_iter=p.get("max_iter", 100),
            max_depth=p.get("max_depth", 6),
            min_samples_leaf=p.get("min_samples_leaf", 50),
            l2_regularization=p.get("l2_regularization", 1.0),
            random_state=seed,
            class_weight="balanced"
        )
    elif family == "lightgbm":
        return lgb.LGBMClassifier(
            learning_rate=p.get("learning_rate", 0.05),
            n_estimators=p.get("n_estimators", 100),
            max_depth=p.get("max_depth", 6),
            num_leaves=p.get("num_leaves", 31),
            min_child_samples=p.get("min_child_samples", 50),
            random_state=seed,
            class_weight="balanced",
            verbose=-1,
            n_jobs=-1
        )
    elif family == "xgboost":
        return xgb.XGBClassifier(
            learning_rate=p.get("learning_rate", 0.05),
            n_estimators=p.get("n_estimators", 100),
            max_depth=p.get("max_depth", 5),
            tree_method="hist",
            random_state=seed,
            eval_metric="mlogloss",
            n_jobs=-1
        )
    else:
        raise ValueError(f"Unknown classifier family: {family}")


def get_candidate_regressor(
    family: str,
    params: Optional[Dict[str, Any]] = None,
    seed: int = 42
) -> Any:
    """Instantiate continuous 20d return regressor."""
    p = params or {}
    if family == "ridge":
        return Ridge(alpha=p.get("alpha", 10.0), random_state=seed)
    elif family == "hist_gbdt_reg":
        return HistGradientBoostingRegressor(
            learning_rate=p.get("learning_rate", 0.05),
            max_iter=p.get("max_iter", 100),
            max_depth=p.get("max_depth", 5),
            min_samples_leaf=p.get("min_samples_leaf", 50),
            l2_regularization=p.get("l2_regularization", 1.0),
            random_state=seed
        )
    elif family == "lightgbm_reg":
        return lgb.LGBMRegressor(
            learning_rate=p.get("learning_rate", 0.05),
            n_estimators=p.get("n_estimators", 100),
            max_depth=p.get("max_depth", 5),
            num_leaves=p.get("num_leaves", 31),
            min_child_samples=p.get("min_child_samples", 50),
            random_state=seed,
            verbose=-1,
            n_jobs=-1
        )
    elif family == "xgboost_reg":
        return xgb.XGBRegressor(
            learning_rate=p.get("learning_rate", 0.05),
            n_estimators=p.get("n_estimators", 100),
            max_depth=p.get("max_depth", 5),
            tree_method="hist",
            random_state=seed,
            n_jobs=-1
        )
    else:
        raise ValueError(f"Unknown regressor family: {family}")


def tune_classifier_on_inner_val(
    family: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = 42
) -> Tuple[Dict[str, Any], float]:
    """Fast, non-exhaustive hyperparameter tuning evaluated strictly on inner validation log loss."""
    candidates: List[Dict[str, Any]] = []

    if family == "logistic":
        for c_val in [0.01, 0.1, 1.0]:
            candidates.append({"C": c_val})
    elif family in ("hist_gbdt", "lightgbm"):
        for lr in [0.03, 0.07]:
            for md in [4, 6]:
                for leaf in [30, 80]:
                    candidates.append({"learning_rate": lr, "max_depth": md, "min_samples_leaf": leaf, "min_child_samples": leaf})
    elif family == "xgboost":
        for lr in [0.03, 0.07]:
            for md in [4, 6]:
                candidates.append({"learning_rate": lr, "max_depth": md})
    elif family == "random_forest":
        for md in [6, 10]:
            for leaf in [30, 80]:
                candidates.append({"max_depth": md, "min_samples_leaf": leaf})

    best_cfg: Dict[str, Any] = candidates[0] if candidates else {}
    best_loss = float("inf")

    for cfg_cand in candidates:
        try:
            model = get_candidate_classifier(family, cfg_cand, seed=seed)
            model.fit(X_train, y_train)
            val_probs = model.predict_proba(X_val)
            cand_loss = log_loss(y_val, val_probs, labels=[0, 1, 2])
            if cand_loss < best_loss:
                best_loss = cand_loss
                best_cfg = cfg_cand
        except Exception as ex:
            logger.debug("Tuning candidate failed: %s", ex)

    return best_cfg, best_loss
