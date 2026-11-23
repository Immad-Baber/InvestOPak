"""Pure Python & NumPy 3-State Gaussian Hidden Markov Model for Market Regimes.

Strictly zero C++ compiler dependencies (works seamlessly on Python 3.14).
Provides:
- 3-state Gaussian HMM with diagonal covariances and Baum-Welch EM fitting.
- State sorting: state 0 = Bearish (lowest mean return), state 1 = Sideways, state 2 = Bullish.
- Causal walk-forward inference: posteriors computed forward-only (alpha pass) at inference time.
"""
from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("v3.hmm")


class PureGaussianHMM3:
    """3-State Gaussian HMM with EM fitting and forward-only inference."""

    def __init__(self, n_components: int = 3, n_iter: int = 60, tol: float = 1e-4, seed: int = 42):
        self.n_components = n_components
        self.n_iter = n_iter
        self.tol = tol
        self.seed = seed
        self.means: np.ndarray = np.zeros((n_components, 1))
        self.covars: np.ndarray = np.ones((n_components, 1))
        self.transmat: np.ndarray = np.full((n_components, n_components), 1.0 / n_components)
        self.startprob: np.ndarray = np.full(n_components, 1.0 / n_components)
        self.is_fitted: bool = False

    def fit(self, X: np.ndarray) -> "PureGaussianHMM3":
        """Fit 3-state HMM using Baum-Welch EM on training features X (shape N x D)."""
        rng = np.random.default_rng(self.seed)
        N, D = X.shape
        K = self.n_components

        # Initial means along first dimension (momentum/trend) using quantiles
        q = np.quantile(X[:, 0], [0.20, 0.50, 0.80])
        self.means = np.zeros((K, D))
        for k in range(K):
            mask = np.abs(X[:, 0] - q[k]) <= np.percentile(np.abs(X[:, 0] - q[k]), 30)
            self.means[k] = X[mask].mean(axis=0) if mask.any() else X.mean(axis=0) + rng.normal(0, 0.05, D)
            
        self.covars = np.tile(np.var(X, axis=0) + 1e-4, (K, 1))
        self.startprob = np.full(K, 1.0 / K)
        self.transmat = np.full((K, K), 0.1 / (K - 1))
        np.fill_diagonal(self.transmat, 0.90)  # Sticky regimes

        for it in range(self.n_iter):
            # Emission density
            B = np.zeros((N, K))
            for k in range(K):
                diff = X - self.means[k]
                var = self.covars[k]
                # Gaussian log-density with clip
                maha = np.sum(diff**2 / var, axis=1)
                log_det = np.sum(np.log(var)) + D * np.log(2.0 * np.pi)
                log_prob = -0.5 * (log_det + maha)
                B[:, k] = np.exp(np.clip(log_prob, -700.0, 700.0))
            B = np.maximum(B, 1e-300)

            # Forward pass (alpha)
            alpha = np.zeros((N, K))
            alpha[0] = self.startprob * B[0]
            alpha[0] /= max(alpha[0].sum(), 1e-300)
            for t in range(1, N):
                alpha[t] = (alpha[t - 1] @ self.transmat) * B[t]
                alpha[t] /= max(alpha[t].sum(), 1e-300)

            # Backward pass (beta)
            beta = np.zeros((N, K))
            beta[-1] = 1.0
            for t in range(N - 2, -1, -1):
                beta[t] = self.transmat @ (B[t + 1] * beta[t + 1])
                beta[t] /= max(beta[t].sum(), 1e-300)

            # State posteriors (gamma)
            gamma = alpha * beta
            gamma /= np.maximum(gamma.sum(axis=1, keepdims=True), 1e-300)

            # Transitions (xi)
            xi = np.zeros((K, K))
            for t in range(N - 1):
                trans_t = self.transmat * np.outer(alpha[t], B[t + 1] * beta[t + 1])
                denom = trans_t.sum()
                if denom > 1e-300:
                    xi += trans_t / denom

            # M-step update
            new_trans = xi / np.maximum(xi.sum(axis=1, keepdims=True), 1e-12)
            # Retain sticky diagonal prior
            self.transmat = 0.85 * new_trans + 0.15 * np.eye(K)
            self.transmat /= self.transmat.sum(axis=1, keepdims=True)

            for k in range(K):
                wk = gamma[:, k]
                w_sum = max(wk.sum(), 1e-12)
                self.means[k] = np.sum(wk[:, None] * X, axis=0) / w_sum
                diff = X - self.means[k]
                self.covars[k] = np.maximum(np.sum(wk[:, None] * diff**2, axis=0) / w_sum, 1e-4)

            # Order states by mean momentum (0=Bearish, 1=Sideways, 2=Bullish)
            order = np.argsort(self.means[:, 0])
            self.means = self.means[order]
            self.covars = self.covars[order]
            self.transmat = self.transmat[order][:, order]
            self.startprob = self.startprob[order]

        self.is_fitted = True
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Causal forward-pass probabilities (shape N x 3).
        
        Uses strictly forward filtering (alpha pass), ensuring no future data leaks into day t.
        """
        N, D = X.shape
        K = self.n_components
        B = np.zeros((N, K))
        for k in range(K):
            diff = X - self.means[k]
            var = self.covars[k]
            maha = np.sum(diff**2 / var, axis=1)
            log_det = np.sum(np.log(var)) + D * np.log(2.0 * np.pi)
            log_prob = -0.5 * (log_det + maha)
            B[:, k] = np.exp(np.clip(log_prob, -700.0, 700.0))
        B = np.maximum(B, 1e-300)

        alpha = np.zeros((N, K))
        alpha[0] = self.startprob * B[0]
        alpha[0] /= max(alpha[0].sum(), 1e-300)
        for t in range(1, N):
            alpha[t] = (alpha[t - 1] @ self.transmat) * B[t]
            alpha[t] /= max(alpha[t].sum(), 1e-300)

        return alpha


def extract_kse100_hmm_features(kse_df: pd.DataFrame) -> pd.DataFrame:
    """Extract causal 10d and 20d trend scaled by 250d historical volatility."""
    df = kse_df.sort_values("trading_date").copy().reset_index(drop=True)
    r = np.log(df["close"]).diff().clip(-0.15, 0.15)
    normal_vol = r.rolling(250, min_periods=60).std().replace(0, np.nan)
    mom10 = r.rolling(10).mean() / normal_vol
    mom20 = r.rolling(20).mean() / normal_vol
    vol20 = r.rolling(20).std() / normal_vol

    feat_df = pd.DataFrame({
        "trading_date": df["trading_date"],
        "hmm_mom10": mom10.fillna(0.0),
        "hmm_mom20": mom20.fillna(0.0),
        "hmm_vol20": vol20.fillna(1.0),
    })
    return feat_df
