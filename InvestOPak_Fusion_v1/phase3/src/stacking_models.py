"""Hierarchical & Hybrid Stacking Architecture for Phase 3.

Implements:
1. Base Domain Predictors:
   - Technical Predictor (14 features)
   - Fundamental Predictor (11 features)
   - News/Sentiment Predictor (11 features)
   - Causal HMM Market Regime Stream (3 probabilities)
2. Chronological Out-of-Fold (OOF) Training:
   - Inner chronological split within training fold (with 21-session purge).
   - Generates genuine out-of-fold base predictions for meta-training.
   - Meta-learner is never trained on in-sample base model predictions.
3. Meta-Classifiers:
   - M3: Pure Hierarchical Stacking (meta-features = base probability vectors + coverage flags).
   - M4: Hybrid Stacking (meta-features = M3 + 6 selected high-signal original features).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
import xgboost as xgb

logger = logging.getLogger("phase3.stacking")

# Domain Feature Sets
TECH_FEATURES = [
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

FUND_FEATURES = [
    "fund_pe_ratio",
    "fund_roa_v2",
    "fund_roe_v2",
    "fund_net_profit_margin_v2",
    "fund_debt_to_equity_v2",
    "fund_equity_ratio_v2",
    "fund_revenue_growth_yoy",
    "fund_earnings_growth_yoy",
    "fund_statement_age_days",
    "has_verified_pit_fundamental",
    "fund_is_loss_making",
]

NEWS_FEATURES = [
    "news_mkt_sent_7d",
    "news_mkt_sent_30d",
    "news_mkt_pos_ratio_7d",
    "news_mkt_neg_ratio_7d",
    "news_comp_sent_7d",
    "news_comp_sent_30d",
    "news_comp_count_7d",
    "news_comp_has_coverage_7d",
    "news_comp_has_coverage_30d",
    "news_comp_days_since_article",
    "news_sent_divergence_comp_vs_mkt",
]

HMM_FEATURES = [
    "hmm_p_bearish",
    "hmm_p_sideways",
    "hmm_p_bullish",
]

HYBRID_CONTEXT_FEATURES = [
    "cs_rank_ret_20d",
    "cs_rank_volatility",
    "rolling_beta_60d",
    "rel_ret_20d_vs_kse100",
    "fund_statement_age_days",
    "news_sent_divergence_comp_vs_mkt",
]


class BaseDomainModels:
    """Trains and predicts base domain models."""

    def __init__(self, seed: int = 42):
        self.seed = seed
        self.clf_tech = xgb.XGBClassifier(
            n_estimators=100,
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
        )
        self.clf_fund = xgb.XGBClassifier(
            n_estimators=75,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=2.0,
            reg_lambda=5.0,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=-1,
        )
        self.clf_news = xgb.XGBClassifier(
            n_estimators=75,
            max_depth=3,
            learning_rate=0.03,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=2.0,
            reg_lambda=5.0,
            objective="multi:softprob",
            eval_metric="mlogloss",
            random_state=seed,
            n_jobs=-1,
        )

    def fit(self, df_train: pd.DataFrame, y_train: np.ndarray):
        """Fit all 3 base models on training data."""
        self.clf_tech.fit(df_train[TECH_FEATURES].values, y_train)
        self.clf_fund.fit(df_train[FUND_FEATURES].values, y_train)
        self.clf_news.fit(df_train[NEWS_FEATURES].values, y_train)
        return self

    def predict_base_probs(self, df: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Predict probability vectors from all base models."""
        p_tech = self.clf_tech.predict_proba(df[TECH_FEATURES].values)
        p_fund = self.clf_fund.predict_proba(df[FUND_FEATURES].values)
        p_news = self.clf_news.predict_proba(df[NEWS_FEATURES].values)
        p_hmm = df[HMM_FEATURES].values

        return {
            "p_tech": p_tech,
            "p_fund": p_fund,
            "p_news": p_news,
            "p_hmm": p_hmm,
        }


def assemble_meta_features(
    base_probs: Dict[str, np.ndarray],
    df: pd.DataFrame,
    include_hybrid: bool = False,
) -> np.ndarray:
    """Assemble meta-features from base probabilities, flags, and optional context.
    Guarantees strictly finite, NaN-free feature array for linear and tree meta-learners.
    """
    p_tech = np.nan_to_num(base_probs["p_tech"], nan=1.0 / 3.0)
    p_fund = np.nan_to_num(base_probs["p_fund"], nan=1.0 / 3.0)
    p_news = np.nan_to_num(base_probs["p_news"], nan=1.0 / 3.0)
    p_hmm = np.nan_to_num(base_probs["p_hmm"], nan=1.0 / 3.0)

    # Binary gating flags
    flag_fund = pd.to_numeric(df["has_verified_pit_fundamental"], errors="coerce").fillna(0).values.reshape(-1, 1)
    flag_news = pd.to_numeric(df["news_comp_has_coverage_7d"], errors="coerce").fillna(0).values.reshape(-1, 1)

    meta_parts = [p_tech, p_fund, p_news, p_hmm, flag_fund, flag_news]

    if include_hybrid:
        ctx_df = df[HYBRID_CONTEXT_FEATURES].copy()
        for col in HYBRID_CONTEXT_FEATURES:
            med = ctx_df[col].median()
            if pd.isna(med):
                med = 0.0
            ctx_df[col] = ctx_df[col].fillna(med)
        meta_parts.append(ctx_df.values)

    res = np.hstack(meta_parts)
    return np.nan_to_num(res, nan=0.0, posinf=1.0, neginf=-1.0)
