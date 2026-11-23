"""Comprehensive Rank-Target Buffered Long-Only Backtester vs Dual Benchmarks.

Implements Item 5:
- Long-only top quintile with 15%/30% rank buffer band on rank-target predictions.
- Dual Benchmarks:
  1. KSE-100 Index (Buy & Hold)
  2. Equal-Weight Portfolio of all eligible liquid stocks
- Liquidity Filter: Excludes Tier 3 scrips (zero-volume days >= 10% or median turnover < 1M PKR).
- Time-series alpha and beta regression with Newey-West HAC t-statistics.
- Paired date-block bootstrap test on Sharpe difference vs both benchmarks.
- Calendar year breakdown (2021-2026).
- Top-10 ticker concentration analysis.
- Cost sensitivity analysis (0.25%, 0.50%, 1.00% round-trip) with documented PSX cost assumptions.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd


def compute_liquidity_tiers(panel_df: pd.DataFrame) -> Tuple[Set[str], Dict[str, Any]]:
    """Identify and filter out Tier 3 illiquid / thinly-traded scrips."""
    stats = []
    for tk, grp in panel_df.groupby("effective_ticker"):
        n = len(grp)
        zv = int((grp["volume"] <= 0).sum()) + int(grp["volume"].isna().sum())
        pct_zv = (zv / n * 100.0) if n > 0 else 100.0
        med_turnover = float((grp["close"] * grp["volume"]).median())
        
        if pct_zv < 2.0 and med_turnover > 10_000_000:
            tier = "Tier 1: High Liquidity"
        elif pct_zv < 10.0 and med_turnover > 1_000_000:
            tier = "Tier 2: Moderate Liquidity"
        else:
            tier = "Tier 3: Illiquid / Thinly Traded"

        stats.append({
            "ticker": tk,
            "total_rows": n,
            "zero_volume_pct": round(pct_zv, 2),
            "median_turnover_pkr": round(med_turnover, 0),
            "tier": tier,
        })

    df_tiers = pd.DataFrame(stats)
    t3_tickers = set(df_tiers[df_tiers["tier"] == "Tier 3: Illiquid / Thinly Traded"]["ticker"])
    liquid_tickers = set(df_tiers[df_tiers["tier"] != "Tier 3: Illiquid / Thinly Traded"]["ticker"])

    summary = {
        "total_tickers": len(df_tiers),
        "liquid_tickers_count": len(liquid_tickers),
        "tier_3_excluded_count": len(t3_tickers),
        "tier_3_tickers": sorted(list(t3_tickers)),
        "tier_distribution": df_tiers["tier"].value_counts().to_dict(),
    }
    return liquid_tickers, summary


def compute_nw_hac_regression(
    y: np.ndarray,
    x: np.ndarray,
    max_lag: int = 3,
    periods_per_year: float = 12.6,
) -> Dict[str, float]:
    """Compute OLS regression y = alpha + beta * x with Newey-West HAC standard errors."""
    T = len(y)
    X = np.column_stack([np.ones(T), x])
    # OLS coefficients
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta_vec = XtX_inv @ (X.T @ y)
    alpha_period = beta_vec[0]
    beta = beta_vec[1]

    residuals = y - (X @ beta_vec)

    # HAC variance-covariance matrix (Newey-West)
    # Omega_0
    S = np.zeros((2, 2))
    for t in range(T):
        xt = X[t : t + 1, :].T
        S += (residuals[t] ** 2) * (xt @ xt.T)
    S /= T

    # Gamma_j
    for j in range(1, max_lag + 1):
        w_j = 1.0 - (j / (max_lag + 1.0))
        gamma_j = np.zeros((2, 2))
        for t in range(j, T):
            xt = X[t : t + 1, :].T
            xt_prev = X[t - j : t - j + 1, :].T
            gamma_j += residuals[t] * residuals[t - j] * (xt @ xt_prev.T + xt_prev @ xt.T)
        gamma_j /= T
        S += w_j * gamma_j

    V_hac = T * (XtX_inv @ S @ XtX_inv)
    se_alpha_period = math.sqrt(max(V_hac[0, 0], 1e-12))
    se_beta = math.sqrt(max(V_hac[1, 1], 1e-12))

    t_alpha = alpha_period / se_alpha_period if se_alpha_period > 1e-8 else 0.0
    t_beta = (beta - 1.0) / se_beta if se_beta > 1e-8 else 0.0  # t-test vs beta=1.0

    ann_alpha = float(alpha_period * periods_per_year)

    return {
        "annualized_alpha_pct": round(ann_alpha * 100.0, 2),
        "alpha_t_stat": round(float(t_alpha), 2),
        "beta": round(float(beta), 3),
        "beta_se": round(float(se_beta), 3),
        "beta_t_stat_vs_one": round(float(t_beta), 2),
    }


def run_rank_buffered_backtest(
    eval_df: pd.DataFrame,
    kse_df: pd.DataFrame,
    panel_df: pd.DataFrame,
    score_col: str = "pred_score",
    ret_col: str = "fwd_ret_20d",
    date_col: str = "trading_date",
    rebalance_step: int = 20,
    entry_pct: float = 0.15,
    exit_pct: float = 0.30,
    cost_levels: List[float] = [0.0025, 0.0050, 0.0100],
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute complete institutional-grade buffered backtest with dual benchmarks and liquidity filter."""
    # 1. Apply Liquidity Filter
    liquid_tickers, liq_summary = compute_liquidity_tiers(panel_df)
    work = eval_df[eval_df["effective_ticker"].isin(liquid_tickers)].copy()
    rows_removed = len(eval_df) - len(work)
    liq_summary["rows_removed_by_filter"] = rows_removed
    liq_summary["rows_retained"] = len(work)

    unique_dates = sorted(work[date_col].unique())
    rebalance_dates = unique_dates[::rebalance_step]

    # Pre-index KSE-100 returns
    kse_clean = kse_df.sort_values("trading_date").reset_index(drop=True)
    kse_map = dict(zip(kse_clean["trading_date"], kse_clean["close"]))

    current_holdings = set()
    period_records = []
    holding_history = []

    for idx, dt in enumerate(rebalance_dates):
        day_sub = work[work[date_col] == dt].dropna(subset=[score_col, ret_col])
        if len(day_sub) < 5:
            continue

        n_active = len(day_sub)
        sorted_sub = day_sub.sort_values(score_col, ascending=False).reset_index(drop=True)
        sorted_sub["rank_pct"] = (sorted_sub.index + 1) / float(n_active)

        # Equal-Weight Benchmark return of all eligible liquid stocks on this date
        eq_bench_ret = float(day_sub[ret_col].mean() / 100.0)

        # Buffer band logic
        candidate_entries = set(sorted_sub[sorted_sub["rank_pct"] <= entry_pct]["effective_ticker"])
        surviving_holdings = {t for t in current_holdings if t in set(sorted_sub[sorted_sub["rank_pct"] <= exit_pct]["effective_ticker"])}
        new_holdings = surviving_holdings.union(candidate_entries)

        if not new_holdings:
            new_holdings = set(sorted_sub.head(max(int(n_active * entry_pct), 2))["effective_ticker"])

        # Turnover
        if len(current_holdings) > 0:
            sold_count = len(current_holdings - new_holdings)
            bought_count = len(new_holdings - current_holdings)
            turnover_fraction = (sold_count + bought_count) / (2.0 * max(len(new_holdings), 1))
        else:
            turnover_fraction = 1.0

        # Portfolio return
        basket_rows = sorted_sub[sorted_sub["effective_ticker"].isin(new_holdings)]
        period_gross_ret = float(basket_rows[ret_col].mean() / 100.0)

        # KSE-100 return
        kse_ret = 0.0
        if dt in kse_map:
            curr_kse_idx = kse_clean.index[kse_clean["trading_date"] == dt]
            if len(curr_kse_idx) > 0:
                k_pos = curr_kse_idx[0]
                target_k_pos = min(k_pos + rebalance_step, len(kse_clean) - 1)
                kse_start = kse_clean.loc[k_pos, "close"]
                kse_end = kse_clean.loc[target_k_pos, "close"]
                kse_ret = float((kse_end - kse_start) / kse_start)

        period_records.append({
            "rebalance_date": dt,
            "year": int(dt[:4]),
            "active_universe_count": n_active,
            "held_positions_count": len(new_holdings),
            "turnover_pct": round(turnover_fraction * 100.0, 1),
            "turnover_fraction": turnover_fraction,
            "gross_return": period_gross_ret,
            "kse100_return": kse_ret,
            "equal_weight_return": eq_bench_ret,
        })

        for t in new_holdings:
            holding_history.append({"trading_date": dt, "ticker": t, "weight": 1.0 / len(new_holdings)})

        current_holdings = new_holdings

    df_p = pd.DataFrame(period_records)
    n_periods = len(df_p)
    periods_per_year = 252.0 / float(rebalance_step)

    # Ticker Concentration
    df_holdings = pd.DataFrame(holding_history)
    ticker_counts = df_holdings["ticker"].value_counts()
    top10_tickers = ticker_counts.head(10).to_dict()
    top10_alloc_share = float(df_holdings[df_holdings["ticker"].isin(top10_tickers.keys())]["weight"].sum() / df_holdings["weight"].sum() * 100.0)

    # Benchmark stats
    kse_rets = df_p["kse100_return"].to_numpy()
    eq_rets = df_p["equal_weight_return"].to_numpy()
    gross_rets = df_p["gross_return"].to_numpy()
    turnover_fractions = df_p["turnover_fraction"].to_numpy()

    def _calc_stats(r_series: np.ndarray) -> Dict[str, float]:
        eq = np.cumprod(1.0 + r_series)
        cum_ret = float(eq[-1] - 1.0)
        ann_ret = float(np.mean(r_series) * periods_per_year)
        ann_vol = float(np.std(r_series) * math.sqrt(periods_per_year))
        sharpe = float(ann_ret / ann_vol) if ann_vol > 1e-6 else 0.0
        peak = np.maximum.accumulate(eq)
        dd = float(np.min((eq - peak) / np.maximum(peak, 1e-6)))
        return {
            "cum_return_pct": round(cum_ret * 100.0, 2),
            "ann_return_pct": round(ann_ret * 100.0, 2),
            "ann_vol_pct": round(ann_vol * 100.0, 2),
            "sharpe": round(sharpe, 2),
            "max_dd_pct": round(dd * 100.0, 2),
        }

    kse_perf = _calc_stats(kse_rets)
    eq_perf = _calc_stats(eq_rets)

    # Cost Sensitivity & Alpha/Beta Regressions
    cost_sensitivity = {}
    for c_rt in cost_levels:
        net_rets = gross_rets - (turnover_fractions * c_rt)
        perf_net = _calc_stats(net_rets)

        # Regressions vs KSE-100 & Equal-Weight
        hac_kse = compute_nw_hac_regression(net_rets, kse_rets, max_lag=3, periods_per_year=periods_per_year)
        hac_eq = compute_nw_hac_regression(net_rets, eq_rets, max_lag=3, periods_per_year=periods_per_year)

        # Paired Date-Block Bootstrap for Sharpe Difference vs Benchmarks
        rng = np.random.default_rng(seed)
        boot_delta_sharpe_kse = []
        boot_delta_sharpe_eq = []

        for _ in range(2500):
            idx_b = rng.integers(0, n_periods, size=n_periods)
            r_s_b = net_rets[idx_b]
            r_k_b = kse_rets[idx_b]
            r_e_b = eq_rets[idx_b]

            sh_s = (np.mean(r_s_b) * periods_per_year) / (np.std(r_s_b) * math.sqrt(periods_per_year) + 1e-6)
            sh_k = (np.mean(r_k_b) * periods_per_year) / (np.std(r_k_b) * math.sqrt(periods_per_year) + 1e-6)
            sh_e = (np.mean(r_e_b) * periods_per_year) / (np.std(r_e_b) * math.sqrt(periods_per_year) + 1e-6)

            boot_delta_sharpe_kse.append(sh_s - sh_k)
            boot_delta_sharpe_eq.append(sh_s - sh_e)

        ci_sh_kse = (round(float(np.percentile(boot_delta_sharpe_kse, 2.5)), 2), round(float(np.percentile(boot_delta_sharpe_kse, 97.5)), 2))
        ci_sh_eq = (round(float(np.percentile(boot_delta_sharpe_eq, 2.5)), 2), round(float(np.percentile(boot_delta_sharpe_eq, 97.5)), 2))

        cost_key = f"{round(c_rt * 100.0, 2)}%"
        cost_sensitivity[cost_key] = {
            "round_trip_cost_pct": round(c_rt * 100.0, 2),
            "performance": perf_net,
            "vs_kse100": {
                "regression": hac_kse,
                "delta_sharpe": round(perf_net["sharpe"] - kse_perf["sharpe"], 2),
                "delta_sharpe_ci95": ci_sh_kse,
                "is_sharpe_diff_significant": bool(not (ci_sh_kse[0] <= 0 <= ci_sh_kse[1])),
            },
            "vs_equal_weight": {
                "regression": hac_eq,
                "delta_sharpe": round(perf_net["sharpe"] - eq_perf["sharpe"], 2),
                "delta_sharpe_ci95": ci_sh_eq,
                "is_sharpe_diff_significant": bool(not (ci_sh_eq[0] <= 0 <= ci_sh_eq[1])),
            },
        }

    # Calendar Year Breakdown at 0.50% cost
    df_p["net_return_50bps"] = gross_rets - (turnover_fractions * 0.0050)
    per_year_records = []
    for yr, ygrp in df_p.groupby("year"):
        r_s_yr = ygrp["net_return_50bps"].to_numpy()
        r_k_yr = ygrp["kse100_return"].to_numpy()
        r_e_yr = ygrp["equal_weight_return"].to_numpy()

        per_year_records.append({
            "year": int(yr),
            "strategy_net_return_pct": round(float((np.prod(1.0 + r_s_yr) - 1.0) * 100.0), 2),
            "kse100_return_pct": round(float((np.prod(1.0 + r_k_yr) - 1.0) * 100.0), 2),
            "equal_weight_return_pct": round(float((np.prod(1.0 + r_e_yr) - 1.0) * 100.0), 2),
            "strategy_alpha_vs_kse_pct": round(float(((np.prod(1.0 + r_s_yr) - 1.0) - (np.prod(1.0 + r_k_yr) - 1.0)) * 100.0), 2),
            "rebalance_count": len(ygrp),
        })

    return {
        "liquidity_filter_summary": liq_summary,
        "mean_turnover_pct_per_rebalance": round(float(df_p["turnover_pct"].mean()), 1),
        "mean_held_positions_count": round(float(df_p["held_positions_count"].mean()), 1),
        "top10_ticker_concentration": {
            "top10_allocation_share_pct": round(top10_alloc_share, 2),
            "top10_most_frequently_held": top10_tickers,
        },
        "benchmarks": {
            "kse100": kse_perf,
            "equal_weight": eq_perf,
        },
        "cost_sensitivity": cost_sensitivity,
        "per_year_breakdown": per_year_records,
    }
