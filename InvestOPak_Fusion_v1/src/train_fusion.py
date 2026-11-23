"""Training and Out-of-Sample Evaluation Engine for InvestOPak_Fusion_v1.

Implements:
1. Purged & Embargoed Expanding Walk-Forward Split (20-session purge, out-of-sample 2023-2026).
2. Five-Model Incremental Ablation:
   - Model 1: Technical & Cross-Sectional Baseline
   - Model 2: Tech + Causal HMM Regimes
   - Model 3: Tech + HMM + GA Multi-Horizon Indicators
   - Model 4: Tech + HMM + GA + Point-in-Time Fundamentals
   - Model 5: Full Multimodal Fusion (+ News & FinBERT Sentiment)
3. Rigorous Evaluation:
   - Multi-class Log Loss & Skill vs Training Prior
   - Macro F1 & Out-of-Sample Accuracy vs Majority Baseline
   - Information Coefficient (Rank IC & Pearson IC) vs Realized 20d Forward Return
   - Newey-West t-statistics (lag=20)
   - Paired Date-Block Bootstrap for incremental model comparison
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score, log_loss
import xgboost as xgb

logger = logging.getLogger("fusion.train")


FEATURE_MODELS = {
    "Model_1_Technical_Baseline": [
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
    ],
    "Model_2_Tech_HMM": [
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
        "hmm_p_bearish",
        "hmm_p_sideways",
        "hmm_p_bullish",
        "hmm_regime_label",
    ],
    "Model_3_Tech_HMM_GA": [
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
        "hmm_p_bearish",
        "hmm_p_sideways",
        "hmm_p_bullish",
        "hmm_regime_label",
        "ga_rsi_9",
        "ga_rsi_14",
        "ga_rsi_21",
        "ga_rsi_spread_s_m",
        "ga_rsi_spread_m_l",
        "ga_macd_hist_short",
        "ga_macd_hist_medium",
        "ga_macd_hist_long",
        "ga_ema_spread_short",
        "ga_ema_spread_long",
        "ga_bb_pctb_short",
        "ga_bb_pctb_long",
        "ga_atr_pct_short",
        "ga_atr_pct_long",
    ],
    "Model_4_Tech_HMM_GA_Fund": [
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
        "hmm_p_bearish",
        "hmm_p_sideways",
        "hmm_p_bullish",
        "hmm_regime_label",
        "ga_rsi_9",
        "ga_rsi_14",
        "ga_rsi_21",
        "ga_rsi_spread_s_m",
        "ga_rsi_spread_m_l",
        "ga_macd_hist_short",
        "ga_macd_hist_medium",
        "ga_macd_hist_long",
        "ga_ema_spread_short",
        "ga_ema_spread_long",
        "ga_bb_pctb_short",
        "ga_bb_pctb_long",
        "ga_atr_pct_short",
        "ga_atr_pct_long",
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
    ],
    "Model_5_Full_Fusion": [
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
        "hmm_p_bearish",
        "hmm_p_sideways",
        "hmm_p_bullish",
        "hmm_regime_label",
        "ga_rsi_9",
        "ga_rsi_14",
        "ga_rsi_21",
        "ga_rsi_spread_s_m",
        "ga_rsi_spread_m_l",
        "ga_macd_hist_short",
        "ga_macd_hist_medium",
        "ga_macd_hist_long",
        "ga_ema_spread_short",
        "ga_ema_spread_long",
        "ga_bb_pctb_short",
        "ga_bb_pctb_long",
        "ga_atr_pct_short",
        "ga_atr_pct_long",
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
    ],
}


def newey_west_t_stat(series: np.ndarray, max_lag: int = 20) -> float:
    """Compute Newey-West HAC t-statistic for a 1D time-series mean."""
    s = series[~np.isnan(series)]
    T = len(s)
    if T < max_lag + 2:
        return 0.0

    mean_val = np.mean(s)
    demeaned = s - mean_val
    gamma0 = np.mean(demeaned**2)

    var_hac = gamma0
    for lag in range(1, max_lag + 1):
        weight = 1.0 - (lag / (max_lag + 1.0))
        gamma_l = np.sum(demeaned[lag:] * demeaned[:-lag]) / T
        var_hac += 2.0 * weight * gamma_l

    if var_hac <= 1e-12:
        return 0.0

    se = np.sqrt(var_hac / T)
    return float(mean_val / se)


def evaluate_predictions(
    y_true: np.ndarray,
    probs: np.ndarray,
    fwd_ret: np.ndarray,
    dates: np.ndarray,
    train_prior: np.ndarray,
) -> Dict[str, Any]:
    """Calculate multi-class and financial metrics against baselines."""
    preds = np.argmax(probs, axis=1)

    # 1. Multi-class classification metrics
    acc = float(accuracy_score(y_true, preds))
    f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    loss = float(log_loss(y_true, probs, labels=[0, 1, 2]))

    # 2. Baselines
    majority_class = int(np.argmax(train_prior))
    majority_preds = np.full_like(y_true, majority_class)
    majority_acc = float(accuracy_score(y_true, majority_preds))
    acc_skill = acc - majority_acc

    # Uniform log loss: -ln(1/3) = ln(3) ~ 1.09861
    uniform_loss = float(np.log(3.0))

    # Prior log loss: cross entropy with train prior
    prior_probs = np.tile(train_prior, (len(y_true), 1))
    prior_loss = float(log_loss(y_true, prior_probs, labels=[0, 1, 2]))

    logloss_skill_vs_prior = prior_loss - loss
    logloss_skill_vs_uniform = uniform_loss - loss

    # 3. Information Coefficient (IC)
    # Continuous score = P(Bullish) - P(Bearish)
    score = probs[:, 2] - probs[:, 0]
    pearson_ic = float(np.corrcoef(score, fwd_ret)[0, 1]) if np.std(score) > 0 and np.std(fwd_ret) > 0 else 0.0

    rank_corr, _ = stats.spearmanr(score, fwd_ret)
    spearman_ic = float(rank_corr) if not np.isnan(rank_corr) else 0.0

    # Date-level daily ICs for Newey-West t-stat
    df_eval = pd.DataFrame({"date": dates, "score": score, "ret": fwd_ret})
    daily_ics = []
    for dt, grp in df_eval.groupby("date"):
        if len(grp) >= 10 and grp["score"].std() > 1e-6 and grp["ret"].std() > 1e-6:
            r, _ = stats.spearmanr(grp["score"], grp["ret"])
            if not np.isnan(r):
                daily_ics.append(r)

    daily_ics_arr = np.array(daily_ics)
    nw_t = newey_west_t_stat(daily_ics_arr, max_lag=20) if len(daily_ics_arr) > 20 else 0.0

    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(f1, 4),
        "log_loss": round(loss, 4),
        "majority_acc": round(majority_acc, 4),
        "acc_skill": round(acc_skill, 4),
        "uniform_loss": round(uniform_loss, 4),
        "prior_loss": round(prior_loss, 4),
        "logloss_skill_vs_prior": round(logloss_skill_vs_prior, 4),
        "logloss_skill_vs_uniform": round(logloss_skill_vs_uniform, 4),
        "pearson_ic": round(pearson_ic, 4),
        "spearman_rank_ic": round(spearman_ic, 4),
        "daily_ic_mean": round(float(np.mean(daily_ics_arr)), 4) if len(daily_ics_arr) > 0 else 0.0,
        "daily_ic_nw_t": round(nw_t, 2),
        "test_n": len(y_true),
    }


def _compute_rowwise_log_loss(y_true: np.ndarray, probs: np.ndarray) -> np.ndarray:
    """Vectorized calculation of per-sample cross-entropy log loss."""
    eps = 1e-15
    p_clipped = np.clip(probs, eps, 1.0 - eps)
    return -np.log(p_clipped[np.arange(len(y_true)), y_true])


def paired_date_block_bootstrap(
    dates: np.ndarray,
    y_true: np.ndarray,
    loss_base: np.ndarray,
    loss_model: np.ndarray,
    score_base: np.ndarray,
    score_model: np.ndarray,
    fwd_ret: np.ndarray,
    n_resamples: int = 1000,
    block_size: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fast vectorized paired date-block bootstrap on difference in log loss and Spearman IC."""
    unique_dates = np.unique(dates)
    n_dates = len(unique_dates)
    n_blocks = max(1, n_dates // block_size)

    # Pre-index rows for each date block for lightning-fast resampling
    date_blocks = [unique_dates[i * block_size : min((i + 1) * block_size, n_dates)] for i in range(n_blocks)]
    block_row_indices = [np.where(np.isin(dates, block))[0] for block in date_blocks]

    rng = np.random.default_rng(seed)
    delta_loss_samples = []
    delta_ic_samples = []

    for _ in range(n_resamples):
        sampled_block_indices = rng.choice(len(block_row_indices), size=len(block_row_indices), replace=True)
        sampled_idx = np.concatenate([block_row_indices[b] for b in sampled_block_indices])

        if len(sampled_idx) < 100:
            continue

        d_loss = float(np.mean(loss_base[sampled_idx]) - np.mean(loss_model[sampled_idx]))
        r_base, _ = stats.spearmanr(score_base[sampled_idx], fwd_ret[sampled_idx])
        r_mod, _ = stats.spearmanr(score_model[sampled_idx], fwd_ret[sampled_idx])
        d_ic = float(r_mod - r_base)

        delta_loss_samples.append(d_loss)
        delta_ic_samples.append(d_ic)

    loss_arr = np.array(delta_loss_samples)
    ic_arr = np.array(delta_ic_samples)

    loss_p = float(np.mean(loss_arr <= 0)) if np.mean(loss_arr) > 0 else float(np.mean(loss_arr >= 0))
    ic_p = float(np.mean(ic_arr <= 0)) if np.mean(ic_arr) > 0 else float(np.mean(ic_arr >= 0))

    return {
        "delta_log_loss_mean": round(float(np.mean(loss_arr)), 5),
        "delta_log_loss_ci95": [round(float(np.percentile(loss_arr, 2.5)), 5), round(float(np.percentile(loss_arr, 97.5)), 5)],
        "delta_log_loss_p_value": max(round(loss_p * 2, 4), 0.0001),
        "delta_ic_mean": round(float(np.mean(ic_arr)), 5),
        "delta_ic_ci95": [round(float(np.percentile(ic_arr, 2.5)), 5), round(float(np.percentile(ic_arr, 97.5)), 5)],
        "delta_ic_p_value": max(round(ic_p * 2, 4), 0.0001),
    }


def train_and_evaluate_all_models(
    df: pd.DataFrame,
    test_start_year: int = 2023,
    test_end_year: int = 2026,
    purge_sessions: int = 20,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """Train and evaluate the 5 models across expanding walk-forward folds."""
    logger.info("Starting Purged Walk-Forward Evaluation across %d models...", len(FEATURE_MODELS))

    # All evaluation results
    model_predictions = {name: [] for name in FEATURE_MODELS}
    test_metadata = []

    unique_dates = np.array(sorted(df["trading_date"].unique()))

    # Walk-forward years: 2023, 2024, 2025, 2026
    years = [y for y in range(test_start_year, test_end_year + 1)]

    for yr in years:
        logger.info("---------------- Fold: Test Year %d ----------------", yr)
        test_mask = df["year"] == yr
        test_df = df[test_mask].copy().sort_values("trading_date").reset_index(drop=True)

        if len(test_df) == 0:
            continue

        first_test_date = test_df["trading_date"].min()
        test_date_idx = np.where(unique_dates == first_test_date)[0][0]

        # Purge: drop rows within purge_sessions of test set start
        purge_cutoff_idx = max(0, test_date_idx - purge_sessions)
        purge_cutoff_date = unique_dates[purge_cutoff_idx]

        train_mask = (df["year"] < yr) & (df["trading_date"] <= purge_cutoff_date)
        train_df = df[train_mask].copy().reset_index(drop=True)

        logger.info(
            "Train set: %s to %s (%d rows) | Purged [%s to %s] | Test: %s to %s (%d rows)",
            train_df["trading_date"].min(),
            train_df["trading_date"].max(),
            len(train_df),
            purge_cutoff_date,
            first_test_date,
            test_df["trading_date"].min(),
            test_df["trading_date"].max(),
            len(test_df),
        )

        y_train = train_df["target_raw_cls_20d"].values
        y_test = test_df["target_raw_cls_20d"].values

        # Compute train prior
        train_counts = np.bincount(y_train, minlength=3)
        train_prior = train_counts / train_counts.sum()

        fold_meta = test_df[["trading_date", "effective_ticker", "fwd_ret_20d", "target_raw_cls_20d", "year"]].copy()
        fold_meta["train_prior_0"] = train_prior[0]
        fold_meta["train_prior_1"] = train_prior[1]
        fold_meta["train_prior_2"] = train_prior[2]
        test_metadata.append(fold_meta)

        # Train each model
        for name, feats in FEATURE_MODELS.items():
            X_train = train_df[feats].values
            X_test = test_df[feats].values

            # Tree-based multi-class XGBoost
            clf = xgb.XGBClassifier(
                n_estimators=120,
                max_depth=4,
                learning_rate=0.04,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=1.0,
                reg_lambda=3.0,
                objective="multi:softprob",
                eval_metric="mlogloss",
                random_state=42,
                n_jobs=-1,
            )
            clf.fit(X_train, y_train)

            # Predict probabilities
            probs = clf.predict_proba(X_test)
            pred_df = pd.DataFrame({
                f"{name}_p0": probs[:, 0],
                f"{name}_p1": probs[:, 1],
                f"{name}_p2": probs[:, 2],
            })
            model_predictions[name].append(pred_df)

    # Concatenate all test folds
    meta_df = pd.concat(test_metadata, ignore_index=True)
    all_preds_df = meta_df.copy()

    for name in FEATURE_MODELS:
        preds_concat = pd.concat(model_predictions[name], ignore_index=True)
        all_preds_df = pd.concat([all_preds_df, preds_concat], axis=1)

    # Comprehensive Evaluation
    summary_results = {
        "overall_oos_2023_2026": {},
        "by_year": {},
        "paired_bootstrap_vs_baseline": {},
    }

    y_oos = all_preds_df["target_raw_cls_20d"].values
    ret_oos = all_preds_df["fwd_ret_20d"].values
    dates_oos = all_preds_df["trading_date"].values
    train_prior_oos = np.array([
        all_preds_df["train_prior_0"].mean(),
        all_preds_df["train_prior_1"].mean(),
        all_preds_df["train_prior_2"].mean(),
    ])

    base_name = "Model_1_Technical_Baseline"
    probs_base = all_preds_df[[f"{base_name}_p0", f"{base_name}_p1", f"{base_name}_p2"]].values
    loss_base = _compute_rowwise_log_loss(y_oos, probs_base)
    score_base = probs_base[:, 2] - probs_base[:, 0]

    for name in FEATURE_MODELS:
        probs = all_preds_df[[f"{name}_p0", f"{name}_p1", f"{name}_p2"]].values
        metrics = evaluate_predictions(y_oos, probs, ret_oos, dates_oos, train_prior_oos)
        summary_results["overall_oos_2023_2026"][name] = metrics

        # Paired bootstrap vs Model 1
        if name != base_name:
            loss_mod = _compute_rowwise_log_loss(y_oos, probs)
            score_mod = probs[:, 2] - probs[:, 0]
            b_res = paired_date_block_bootstrap(
                dates=dates_oos,
                y_true=y_oos,
                loss_base=loss_base,
                loss_model=loss_mod,
                score_base=score_base,
                score_model=score_mod,
                fwd_ret=ret_oos,
                n_resamples=1000,
            )
            summary_results["paired_bootstrap_vs_baseline"][name] = b_res

    # Per-year breakdown
    for yr in years:
        yr_mask = all_preds_df["year"] == yr
        yr_df = all_preds_df[yr_mask].reset_index(drop=True)
        summary_results["by_year"][yr] = {}

        y_yr = yr_df["target_raw_cls_20d"].values
        ret_yr = yr_df["fwd_ret_20d"].values
        dates_yr = yr_df["trading_date"].values
        train_prior_yr = np.array([
            yr_df["train_prior_0"].iloc[0],
            yr_df["train_prior_1"].iloc[0],
            yr_df["train_prior_2"].iloc[0],
        ])

        for name in FEATURE_MODELS:
            probs = yr_df[[f"{name}_p0", f"{name}_p1", f"{name}_p2"]].values
            summary_results["by_year"][yr][name] = evaluate_predictions(y_yr, probs, ret_yr, dates_yr, train_prior_yr)

    return summary_results, all_preds_df
