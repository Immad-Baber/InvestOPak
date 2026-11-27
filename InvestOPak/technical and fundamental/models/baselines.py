"""Simple Classification & Regression Baselines for InvestOPak Module 1.

Provides transparent, zero-leakage benchmarks fitted strictly on training data:
Classification Baselines:
1. MajorityClassBaseline: always predicts training majority class.
2. HistoricalFrequencyBaseline: predicts training empirical class probability distribution.
3. MomentumDirectionBaseline: predicts direction from trailing 20-session return (ret_20d).

Regression Baselines:
1. ZeroReturnBaseline: always predicts 0.0% 20-session return.
2. HistoricalMeanBaseline: always predicts training mean 20-session return.
3. MomentumPersistenceBaseline: OLS linear scaling of trailing ret_20d fitted on training data.
"""
from __future__ import annotations

from typing import Dict, Optional
import numpy as np
import pandas as pd

try:
    from ..config import settings
except (ImportError, ValueError):
    from config import settings


class MajorityClassBaseline:
    """Predicts the most frequent class observed in the training set."""

    def __init__(self) -> None:
        self.majority_class: int = 1
        self.class_probs: np.ndarray = np.array([1 / 3, 1 / 3, 1 / 3], dtype=float)

    def fit(self, y_train: np.ndarray) -> "MajorityClassBaseline":
        y = np.asarray(y_train, dtype=int)
        counts = np.bincount(y, minlength=3).astype(float)
        self.majority_class = int(np.argmax(counts))
        self.class_probs = np.zeros(3, dtype=float)
        self.class_probs[self.majority_class] = 1.0
        return self

    def predict(self, n: int) -> np.ndarray:
        return np.full(n, self.majority_class, dtype=int)

    def predict_proba(self, n: int) -> np.ndarray:
        # Smooth slightly (1e-6) only to avoid log(0) infinities in log_loss while preserving argmax
        p = np.clip(self.class_probs, 1e-6, 1.0)
        p = p / p.sum()
        return np.tile(p, (n, 1))


class HistoricalFrequencyBaseline:
    """Predicts the empirical training class prior probabilities for every observation."""

    def __init__(self) -> None:
        self.priors: np.ndarray = np.array([1 / 3, 1 / 3, 1 / 3], dtype=float)
        self.majority_class: int = 1

    def fit(self, y_train: np.ndarray) -> "HistoricalFrequencyBaseline":
        y = np.asarray(y_train, dtype=int)
        counts = np.bincount(y, minlength=3).astype(float)
        total = counts.sum()
        self.priors = counts / total if total > 0 else np.array([1 / 3, 1 / 3, 1 / 3])
        self.majority_class = int(np.argmax(self.priors))
        return self

    def predict(self, n: int) -> np.ndarray:
        return np.full(n, self.majority_class, dtype=int)

    def predict_proba(self, n: int) -> np.ndarray:
        return np.tile(self.priors, (n, 1))


class MomentumDirectionBaseline:
    """Simple momentum classifier using trailing 20-session return (ret_20d)."""

    def __init__(
        self,
        bearish_threshold: float = settings.BEARISH_THRESHOLD_PCT,
        bullish_threshold: float = settings.BULLISH_THRESHOLD_PCT,
    ) -> None:
        self.bearish_threshold = float(bearish_threshold)
        self.bullish_threshold = float(bullish_threshold)
        # Empirical conditional class probabilities per momentum bucket fitted on train
        self.bucket_probs: Dict[int, np.ndarray] = {
            0: np.array([0.6, 0.2, 0.2]),
            1: np.array([0.2, 0.6, 0.2]),
            2: np.array([0.2, 0.2, 0.6]),
        }

    def _bucketize(self, ret_20d: np.ndarray) -> np.ndarray:
        r = np.asarray(ret_20d, dtype=float)
        # ret_20d in Module 0 is in decimal or percent? Auto-scale check handled in caller or check magnitude!
        buckets = np.ones(len(r), dtype=int)
        buckets[r < self.bearish_threshold] = 0
        buckets[r > self.bullish_threshold] = 2
        return buckets

    def fit(self, ret_20d_train: np.ndarray, y_train: np.ndarray) -> "MomentumDirectionBaseline":
        buckets = self._bucketize(ret_20d_train)
        y = np.asarray(y_train, dtype=int)
        global_counts = np.bincount(y, minlength=3).astype(float)
        global_prior = global_counts / max(global_counts.sum(), 1.0)
        for b in (0, 1, 2):
            mask = buckets == b
            if mask.sum() > 0:
                cnt = np.bincount(y[mask], minlength=3).astype(float) + 1.0  # Laplace smoothing
                self.bucket_probs[b] = cnt / cnt.sum()
            else:
                self.bucket_probs[b] = global_prior
        return self

    def predict(self, ret_20d: np.ndarray) -> np.ndarray:
        return self._bucketize(ret_20d)

    def predict_proba(self, ret_20d: np.ndarray) -> np.ndarray:
        buckets = self._bucketize(ret_20d)
        probs = np.zeros((len(buckets), 3), dtype=float)
        for b in (0, 1, 2):
            probs[buckets == b] = self.bucket_probs[b]
        return probs


class ZeroReturnBaseline:
    """Always predicts 0.0% 20-session return."""

    def fit(self, y_train: np.ndarray) -> "ZeroReturnBaseline":
        return self

    def predict(self, n: int) -> np.ndarray:
        return np.zeros(n, dtype=float)


class HistoricalMeanBaseline:
    """Always predicts the training-set mean 20-session return."""

    def __init__(self) -> None:
        self.mean_return: float = 0.0

    def fit(self, y_train: np.ndarray) -> "HistoricalMeanBaseline":
        y = np.asarray(y_train, dtype=float)
        self.mean_return = float(np.nanmean(y)) if len(y) > 0 else 0.0
        return self

    def predict(self, n: int) -> np.ndarray:
        return np.full(n, self.mean_return, dtype=float)


class MomentumPersistenceBaseline:
    """Linear persistence baseline y_hat = a + b * ret_20d fitted strictly on training data."""

    def __init__(self) -> None:
        self.intercept: float = 0.0
        self.slope: float = 0.0

    def fit(self, ret_20d_train: np.ndarray, y_train: np.ndarray) -> "MomentumPersistenceBaseline":
        x = np.asarray(ret_20d_train, dtype=float)
        y = np.asarray(y_train, dtype=float)
        valid = np.isfinite(x) & np.isfinite(y)
        if valid.sum() < 10 or np.std(x[valid]) < 1e-12:
            self.intercept = float(np.nanmean(y)) if len(y) > 0 else 0.0
            self.slope = 0.0
            return self
        xv = x[valid]
        yv = y[valid]
        cov = float(np.mean((xv - xv.mean()) * (yv - yv.mean())))
        var = float(np.var(xv))
        self.slope = cov / var if var > 1e-12 else 0.0
        self.intercept = float(yv.mean() - self.slope * xv.mean())
        return self

    def predict(self, ret_20d: np.ndarray) -> np.ndarray:
        x = np.asarray(ret_20d, dtype=float)
        x_clean = np.where(np.isfinite(x), x, 0.0)
        return self.intercept + self.slope * x_clean
