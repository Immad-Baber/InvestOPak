"""Significance Engine for V3: Newey-West HAC, Non-Overlapping IC, and Paired Date-Block Bootstraps.

Provides rigorous time-series statistical inference:
1. Newey-West HAC variance estimator on daily cross-sectional Spearman IC with lag L >= 20.
2. Non-overlapping 20-session IC sampling and independent t-test.
3. Date-block bootstrap 95% confidence intervals for daily IC and returns.
4. Paired date-block bootstrap tests for model ablation comparisons (Model 1 vs Models 2-4).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import log_loss


def compute_newey_west_ic_stats(
    daily_ics: np.ndarray,
    max_lag: int = 20,
) -> Dict[str, float]:
    """Compute Newey-West HAC adjusted standard error and t-statistic for daily IC series.
    
    Given that 20-session forward returns overlap for 19 trading days, the daily IC
    series exhibits autocorrelation up to lag 20. Newey-West with Bartlett weights
    adjusts for this serial correlation.
    """
    T = len(daily_ics)
    if T <= max_lag + 1:
        return {"mean_ic": 0.0, "se_naive": 0.0, "t_naive": 0.0, "se_nw": 0.0, "t_nw": 0.0}

    mean_ic = float(np.mean(daily_ics))
    demeaned = daily_ics - mean_ic

    # Sample autocovariance gamma_0
    gamma_0 = float(np.mean(demeaned ** 2))
    se_naive = math.sqrt(gamma_0 / T)
    t_naive = mean_ic / se_naive if se_naive > 1e-8 else 0.0

    # Newey-West with Bartlett kernel: w_j = 1 - j / (L + 1)
    gamma_sum = 0.0
    for j in range(1, max_lag + 1):
        w_j = 1.0 - (j / (max_lag + 1.0))
        gamma_j = float(np.mean(demeaned[j:] * demeaned[:-j]))
        gamma_sum += 2.0 * w_j * gamma_j

    v_nw = max(gamma_0 + gamma_sum, 1e-12)
    se_nw = math.sqrt(v_nw / T)
    t_nw = mean_ic / se_nw if se_nw > 1e-8 else 0.0

    return {
        "mean_ic": round(mean_ic, 4),
        "se_naive": round(se_naive, 5),
        "t_naive": round(t_naive, 2),
        "se_nw": round(se_nw, 5),
        "t_nw": round(t_nw, 2),
        "autocorr_lag1": round(float(np.corrcoef(daily_ics[1:], daily_ics[:-1])[0, 1]), 3),
        "autocorr_lag20": round(float(np.corrcoef(daily_ics[20:], daily_ics[:-20])[0, 1]), 3) if T > 25 else 0.0,
    }


def compute_non_overlapping_ic_stats(
    eval_df: pd.DataFrame,
    score_col: str = "pred_score",
    ret_col: str = "fwd_ret_20d",
    date_col: str = "trading_date",
    step: int = 20,
    min_stocks: int = 5,
) -> Dict[str, Any]:
    """Calculate Spearman IC sampled strictly on non-overlapping 20-session rebalance dates.
    
    Subsampling every 20 trading days completely eliminates return label overlap,
    satisfying standard i.i.d. independence assumptions.
    """
    unique_dates = sorted(eval_df[date_col].unique())
    sub_dates = unique_dates[::step]

    sampled_ics = []
    for dt in sub_dates:
        grp = eval_df[eval_df[date_col] == dt].dropna(subset=[score_col, ret_col])
        if len(grp) >= min_stocks:
            sc = grp[score_col].to_numpy()
            rt = grp[ret_col].to_numpy()
            if np.std(sc) > 1e-8 and np.std(rt) > 1e-8:
                rho, _ = spearmanr(sc, rt)
                if not np.isnan(rho):
                    sampled_ics.append(rho)

    if not sampled_ics:
        return {"non_overlap_count": 0, "mean_ic_non_overlap": 0.0, "t_stat_non_overlap": 0.0}

    arr = np.array(sampled_ics)
    K = len(arr)
    mean_val = float(np.mean(arr))
    std_val = float(np.std(arr, ddof=1)) if K > 1 else 1e-4
    se_val = std_val / math.sqrt(K)
    t_val = mean_val / se_val if se_val > 1e-8 else 0.0

    return {
        "non_overlap_count": K,
        "mean_ic_non_overlap": round(mean_val, 4),
        "std_ic_non_overlap": round(std_val, 4),
        "se_ic_non_overlap": round(se_val, 5),
        "t_stat_non_overlap": round(t_val, 2),
        "pct_positive": round(float((arr > 0).mean()) * 100.0, 1),
    }


def compute_ic_date_block_bootstrap_ci(
    eval_df: pd.DataFrame,
    score_col: str = "pred_score",
    ret_col: str = "fwd_ret_20d",
    date_col: str = "trading_date",
    n_bootstrap: int = 2500,
    block_size_days: int = 20,
    seed: int = 42,
    min_stocks: int = 5,
) -> Tuple[float, float]:
    """Compute 95% date-block bootstrap CI for daily cross-sectional Spearman IC."""
    # Precompute daily ICs per date
    dates = sorted(eval_df[date_col].unique())
    date_to_ic = {}
    for dt, grp in eval_df.groupby(date_col):
        sub = grp.dropna(subset=[score_col, ret_col])
        if len(sub) >= min_stocks:
            sc = sub[score_col].to_numpy()
            rt = sub[ret_col].to_numpy()
            if np.std(sc) > 1e-8 and np.std(rt) > 1e-8:
                rho, _ = spearmanr(sc, rt)
                if not np.isnan(rho):
                    date_to_ic[dt] = rho

    valid_dates = [d for d in dates if d in date_to_ic]
    if len(valid_dates) < block_size_days * 2:
        return (0.0, 0.0)

    # Blocks of 20 days
    blocks = [valid_dates[i : i + block_size_days] for i in range(0, len(valid_dates), block_size_days)]
    block_ic_values = [[date_to_ic[d] for d in blk] for blk in blocks]

    rng = np.random.default_rng(seed)
    boot_means = []
    n_b = len(blocks)

    for _ in range(n_bootstrap):
        sampled_b = rng.integers(0, n_b, size=n_b)
        boot_sample = [v for idx in sampled_b for v in block_ic_values[idx]]
        boot_means.append(float(np.mean(boot_sample)))

    ci_low = round(float(np.percentile(boot_means, 2.5)), 4)
    ci_high = round(float(np.percentile(boot_means, 97.5)), 4)
    return (ci_low, ci_high)


def compute_paired_ablation_bootstrap(
    eval_df_base: pd.DataFrame,
    eval_df_ablation: pd.DataFrame,
    y_true_col: str = "y_true",
    p_cols: List[str] = ["p_bearish", "p_sideways", "p_bullish"],
    score_col: str = "pred_score",
    ret_col: str = "fwd_ret_20d",
    date_col: str = "trading_date",
    n_bootstrap: int = 2500,
    block_size_days: int = 20,
    seed: int = 42,
) -> Dict[str, Any]:
    """Paired date-block bootstrap test between Model 1 (base) and Ablation Model.
    
    Resamples identical 20-day blocks of dates for both models to test:
    - Delta Log Loss = LogLoss(Ablation) - LogLoss(Base)  (Negative is better)
    - Delta IC = IC(Ablation) - IC(Base)                  (Positive is better)
    Declares whether the difference is statistically significant (95% CI excludes 0).
    """
    common_dates = sorted(list(set(eval_df_base[date_col]).intersection(set(eval_df_ablation[date_col]))))
    blocks = [common_dates[i : i + block_size_days] for i in range(0, len(common_dates), block_size_days)]
    n_b = len(blocks)

    # Pre-partition indices
    base_idx_map = {b_id: eval_df_base.index[eval_df_base[date_col].isin(blocks[b_id])].to_numpy() for b_id in range(n_b)}
    abl_idx_map = {b_id: eval_df_ablation.index[eval_df_ablation[date_col].isin(blocks[b_id])].to_numpy() for b_id in range(n_b)}

    y_base = eval_df_base[y_true_col].to_numpy().astype(int)
    p_base = eval_df_base[p_cols].to_numpy()
    p_base = np.clip(p_base / np.maximum(p_base.sum(axis=1, keepdims=True), 1e-12), 1e-6, 1.0 - 1e-6)
    p_base /= p_base.sum(axis=1, keepdims=True)

    y_abl = eval_df_ablation[y_true_col].to_numpy().astype(int)
    p_abl = eval_df_ablation[p_cols].to_numpy()
    p_abl = np.clip(p_abl / np.maximum(p_abl.sum(axis=1, keepdims=True), 1e-12), 1e-6, 1.0 - 1e-6)
    p_abl /= p_abl.sum(axis=1, keepdims=True)

    # Precompute daily ICs per date for both models
    ic_base_by_date = {}
    for dt, grp in eval_df_base.groupby(date_col):
        sub = grp.dropna(subset=[score_col, ret_col])
        if len(sub) >= 5:
            r, _ = spearmanr(sub[score_col], sub[ret_col])
            if not np.isnan(r):
                ic_base_by_date[dt] = r

    ic_abl_by_date = {}
    for dt, grp in eval_df_ablation.groupby(date_col):
        sub = grp.dropna(subset=[score_col, ret_col])
        if len(sub) >= 5:
            r, _ = spearmanr(sub[score_col], sub[ret_col])
            if not np.isnan(r):
                ic_abl_by_date[dt] = r

    delta_ll_list = []
    delta_ic_list = []
    rng = np.random.default_rng(seed)

    for _ in range(n_bootstrap):
        sampled_b = rng.integers(0, n_b, size=n_b)
        idx_b = np.concatenate([base_idx_map[i] for i in sampled_b if len(base_idx_map[i]) > 0])
        idx_a = np.concatenate([abl_idx_map[i] for i in sampled_b if len(abl_idx_map[i]) > 0])

        ll_b = log_loss(y_base[idx_b], p_base[idx_b], labels=[0, 1, 2])
        ll_a = log_loss(y_abl[idx_a], p_abl[idx_a], labels=[0, 1, 2])
        delta_ll_list.append(ll_a - ll_b)

        # Dates in bootstrap
        sampled_dates = [d for i in sampled_b for d in blocks[i]]
        ics_b = [ic_base_by_date[d] for d in sampled_dates if d in ic_base_by_date]
        ics_a = [ic_abl_by_date[d] for d in sampled_dates if d in ic_abl_by_date]
        if len(ics_b) > 0 and len(ics_a) > 0:
            delta_ic_list.append(float(np.mean(ics_a) - np.mean(ics_b)))

    # Compute CIs
    ci_ll = (round(float(np.percentile(delta_ll_list, 2.5)), 5), round(float(np.percentile(delta_ll_list, 97.5)), 5))
    ci_ic = (round(float(np.percentile(delta_ic_list, 2.5)), 5), round(float(np.percentile(delta_ic_list, 97.5)), 5)) if delta_ic_list else (0.0, 0.0)

    # Significant if 0 is not in 95% CI
    is_ll_sig = bool(not (ci_ll[0] <= 0.0 <= ci_ll[1]))
    is_ic_sig = bool(not (ci_ic[0] <= 0.0 <= ci_ic[1]))

    # Empirical p-value
    p_val_ll = float(2.0 * min(float((np.array(delta_ll_list) >= 0).mean()), float((np.array(delta_ll_list) <= 0).mean())))
    p_val_ic = float(2.0 * min(float((np.array(delta_ic_list) >= 0).mean()), float((np.array(delta_ic_list) <= 0).mean()))) if delta_ic_list else 1.0

    p_str_ll = "< 0.001" if p_val_ll < 0.001 else f"{p_val_ll:.4f}"
    p_str_ic = "< 0.001" if p_val_ic < 0.001 else f"{p_val_ic:.4f}"

    return {
        "mean_delta_log_loss": round(float(np.mean(delta_ll_list)), 5),
        "ci95_delta_log_loss": ci_ll,
        "ci_log_loss_excludes_zero": is_ll_sig,
        "p_val_delta_log_loss": round(p_val_ll, 4),
        "p_val_delta_log_loss_str": p_str_ll,
        "is_log_loss_significant": is_ll_sig,
        "mean_delta_ic": round(float(np.mean(delta_ic_list)), 5) if delta_ic_list else 0.0,
        "ci95_delta_ic": ci_ic,
        "ci_ic_excludes_zero": is_ic_sig,
        "p_val_delta_ic": round(p_val_ic, 4),
        "p_val_delta_ic_str": p_str_ic,
        "is_ic_significant": is_ic_sig,
    }
