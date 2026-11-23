"""Component 1: Causal Gaussian Hidden Markov Model Stream.

Pure Python & NumPy 3-State Gaussian HMM for market regime detection:
- Zero external C++ compiler dependencies (works on any Python environment).
- 3 States: Bearish (lowest mean return), Sideways, Bullish (highest mean return).
- Strictly causal: fitted on historical KSE-100 data only, with forward-only (alpha pass) inference.
"""
from __future__ import annotations

import logging
from typing import Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("fusion.hmm")


class PureGaussianHMM3:
    """3-State Gaussian HMM with EM fitting and forward-only inference."""

    def __init__(self, n_components: int = 3, n_iter: int = 50, tol: float = 1e-4, seed: int = 42):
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

        # Quantile-based initialization for stability
        q = np.percentile(X[:, 0], [20, 50, 80])
        self.means = q.reshape(K, 1)
        var_x = float(np.var(X[:, 0])) + 1e-4
        self.covars = np.full((K, 1), var_x)
        self.startprob = np.full(K, 1.0 / K)
        self.transmat = np.eye(K) * 0.7 + np.full((K, K), 0.3 / K)
        self.transmat /= self.transmat.sum(axis=1, keepdims=True)

        prev_ll = -np.inf
        for it in range(self.n_iter):
            # Compute log emission probabilities
            B = np.zeros((N, K))
            for k in range(K):
                diff = X[:, 0] - self.means[k, 0]
                var = max(float(self.covars[k, 0]), 1e-4)
                B[:, k] = -0.5 * np.log(2 * np.pi * var) - 0.5 * (diff**2) / var

            # Forward pass
            log_alpha = np.zeros((N, K))
            log_c = np.zeros(N)

            alpha_0 = self.startprob * np.exp(B[0] - np.max(B[0]))
            c_0 = np.sum(alpha_0) + 1e-12
            log_alpha[0] = np.log(alpha_0 / c_0 + 1e-12)
            log_c[0] = np.log(c_0) + np.max(B[0])

            for t in range(1, N):
                m_prev = np.max(log_alpha[t - 1])
                prev_prob = np.exp(log_alpha[t - 1] - m_prev)
                trans_prob = prev_prob @ self.transmat
                a_t = trans_prob * np.exp(B[t] - np.max(B[t]))
                c_t = np.sum(a_t) + 1e-12
                log_alpha[t] = np.log(a_t / c_t + 1e-12)
                log_c[t] = np.log(c_t) + m_prev + np.max(B[t])

            curr_ll = float(np.sum(log_c))

            # Backward pass
            log_beta = np.zeros((N, K))
            for t in range(N - 2, -1, -1):
                m_next = np.max(log_beta[t + 1] + B[t + 1])
                term = np.exp(log_beta[t + 1] + B[t + 1] - m_next)
                b_t = (term @ self.transmat.T)
                c_t = np.sum(b_t) + 1e-12
                log_beta[t] = np.log(b_t / c_t + 1e-12)

            # Gamma (posteriors)
            log_gamma = log_alpha + log_beta
            log_gamma -= np.max(log_gamma, axis=1, keepdims=True)
            gamma = np.exp(log_gamma)
            gamma /= gamma.sum(axis=1, keepdims=True) + 1e-12

            # M-step updates
            gamma_sum = gamma.sum(axis=0) + 1e-12
            for k in range(K):
                self.means[k, 0] = np.sum(gamma[:, k] * X[:, 0]) / gamma_sum[k]
                diff = X[:, 0] - self.means[k, 0]
                self.covars[k, 0] = max(np.sum(gamma[:, k] * (diff**2)) / gamma_sum[k], 1e-4)

            self.startprob = gamma[0] / (gamma[0].sum() + 1e-12)

            if abs(curr_ll - prev_ll) < self.tol:
                break
            prev_ll = curr_ll

        # Sort states so: 0 = Bearish (lowest mean), 1 = Sideways, 2 = Bullish (highest mean)
        order = np.argsort(self.means[:, 0])
        self.means = self.means[order]
        self.covars = self.covars[order]
        self.startprob = self.startprob[order]
        self.transmat = self.transmat[order, :][:, order]
        self.is_fitted = True
        return self

    def predict_causal_posteriors(self, X: np.ndarray) -> np.ndarray:
        """Causal forward-only inference (alpha pass) without future backward smoothing.
        
        Guarantees that posterior at time t depends strictly on data <= t.
        Returns N x 3 probability array.
        """
        N, D = X.shape
        K = self.n_components
        B = np.zeros((N, K))
        for k in range(K):
            diff = X[:, 0] - self.means[k, 0]
            var = max(float(self.covars[k, 0]), 1e-4)
            B[:, k] = -0.5 * np.log(2 * np.pi * var) - 0.5 * (diff**2) / var

        log_alpha = np.zeros((N, K))
        alpha_0 = self.startprob * np.exp(B[0] - np.max(B[0]))
        c_0 = np.sum(alpha_0) + 1e-12
        log_alpha[0] = np.log(alpha_0 / c_0 + 1e-12)

        for t in range(1, N):
            m_prev = np.max(log_alpha[t - 1])
            prev_prob = np.exp(log_alpha[t - 1] - m_prev)
            trans_prob = prev_prob @ self.transmat
            a_t = trans_prob * np.exp(B[t] - np.max(B[t]))
            c_t = np.sum(a_t) + 1e-12
            log_alpha[t] = np.log(a_t / c_t + 1e-12)

        log_alpha -= np.max(log_alpha, axis=1, keepdims=True)
        posteriors = np.exp(log_alpha)
        posteriors /= posteriors.sum(axis=1, keepdims=True)
        return posteriors


def generate_causal_hmm_features(kse_df: pd.DataFrame) -> pd.DataFrame:
    """Generate strictly causal HMM market regime features on KSE-100 index data.
    
    Returns DataFrame indexed by trading_date with:
    - hmm_p_bearish, hmm_p_sideways, hmm_p_bullish
    - hmm_regime_label (0=Bearish, 1=Sideways, 2=Bullish)
    """
    df = kse_df.copy().sort_values("trading_date").reset_index(drop=True)
    c = df["close"].astype(float)
    df["kse_ret_20d"] = c.pct_change(20) * 100.0
    df["kse_vol_20d"] = c.pct_change(1).rolling(20).std() * np.sqrt(252) * 100.0

    valid_mask = df["kse_ret_20d"].notna() & df["kse_vol_20d"].notna()
    valid_df = df[valid_mask].copy().reset_index(drop=True)

    X = valid_df[["kse_ret_20d"]].to_numpy()

    # Expanding causal walk-forward inference:
    # Use pre-2020 history (~4450 days, 2002-2019) as baseline training set, then expand annually
    min_train = min(4453, len(valid_df) // 2)
    n_days = len(valid_df)

    p_bear = np.full(n_days, 1.0 / 3.0)
    p_side = np.full(n_days, 1.0 / 3.0)
    p_bull = np.full(n_days, 1.0 / 3.0)

    # Initial baseline model on pre-2020 history
    init_hmm = PureGaussianHMM3(n_components=3, n_iter=25, seed=42)
    init_hmm.fit(X[:min_train])
    init_post = init_hmm.predict_causal_posteriors(X[:min_train])
    p_bear[:min_train] = init_post[:, 0]
    p_side[:min_train] = init_post[:, 1]
    p_bull[:min_train] = init_post[:, 2]

    # Fit model on expanding training history and predict causally forward
    recal_step = 252
    for start_idx in range(min_train, n_days, recal_step):
        end_idx = min(start_idx + recal_step, n_days)
        X_train = X[:start_idx]
        hmm = PureGaussianHMM3(n_components=3, n_iter=25, seed=42)
        hmm.fit(X_train)

        # Predict causally on test block [start_idx : end_idx]
        X_eval = X[:end_idx]
        all_post = hmm.predict_causal_posteriors(X_eval)
        block_post = all_post[start_idx:end_idx]

        p_bear[start_idx:end_idx] = block_post[:, 0]
        p_side[start_idx:end_idx] = block_post[:, 1]
        p_bull[start_idx:end_idx] = block_post[:, 2]

    valid_df["hmm_p_bearish"] = np.round(p_bear, 4)
    valid_df["hmm_p_sideways"] = np.round(p_side, 4)
    valid_df["hmm_p_bullish"] = np.round(p_bull, 4)
    valid_df["hmm_regime_label"] = np.argmax(np.column_stack([p_bear, p_side, p_bull]), axis=1)

    out = valid_df[["trading_date", "hmm_p_bearish", "hmm_p_sideways", "hmm_p_bullish", "hmm_regime_label"]]
    logger.info("Generated causal HMM features for %d trading dates.", len(out))
    return out
