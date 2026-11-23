"""Phase 6: Independent Models & Combined Multimodal Model Factory."""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, Tuple

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss

import config as cfg

logger = logging.getLogger("multimodal.models")


def fit_temperature_scaler(probs: np.ndarray, y_true: np.ndarray) -> float:
    """Fit temperature parameter T > 0 on validation probabilities using cross-entropy loss."""
    logits = np.log(np.clip(probs, 1e-12, 1.0))

    def loss_func(t_val):
        t = max(t_val[0], 0.05)
        scaled_logits = logits / t
        exp_l = np.exp(scaled_logits - np.max(scaled_logits, axis=1, keepdims=True))
        p_cal = exp_l / np.sum(exp_l, axis=1, keepdims=True)
        return log_loss(y_true, p_cal, labels=[0, 1, 2])

    res = minimize(loss_func, [1.0], bounds=[(0.05, 5.0)], method="L-BFGS-B")
    return float(res.x[0]) if res.success else 1.0


def apply_temperature(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Apply temperature scaling to probability simplex."""
    t = max(temperature, 0.05)
    log_p = np.log(np.clip(probs, 1e-12, 1.0))
    scaled = log_p / t
    exp_s = np.exp(scaled - np.max(scaled, axis=1, keepdims=True))
    return exp_s / np.sum(exp_s, axis=1, keepdims=True)


def get_multimodal_classifier(
    seed: int = 42,
    learning_rate: float = 0.05,
    max_depth: int = 6,
    max_iter: int = 100,
    min_samples_leaf: int = 50,
    l2_regularization: float = 1.0
) -> HistGradientBoostingClassifier:
    """Instantiate high-performance gradient-boosted decision tree classifier."""
    return HistGradientBoostingClassifier(
        learning_rate=learning_rate,
        max_iter=max_iter,
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        l2_regularization=l2_regularization,
        random_state=seed,
        class_weight="balanced"
    )
