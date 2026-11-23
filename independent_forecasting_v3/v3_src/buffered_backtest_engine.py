"""Buffered Long-Only Top-Quintile Backtest Engine vs KSE-100 Benchmark.

Implements realistic investor execution for PSX:
1. Long-Only Strategy:
   - No shorting (short selling in Pakistan has severe borrowing friction and regulatory bans).
   - Equal-weighted portfolio of top-quintile predicted stocks.
2. Rank Buffer Band (Turnover Reduction):
   - Entry Threshold: Stock enters portfolio only if rank <= 15% (top 15%).
   - Exit Threshold: Held stock is exited only if rank > 30% (slips past top 30%).
   - Retains stocks in the 15%-30% buffer, dramatically reducing portfolio turnover.
3. KSE-100 Benchmark:
   - Evaluates buy-and-hold KSE-100 over identical non-overlapping rebalance dates.
   - Computes Strategy Alpha vs KSE-100.
4. Transaction Cost Sensitivity Table:
   - Evaluates performance across 0.25% (25 bps), 0.50% (50 bps), and 1.00% (100 bps) round-trip costs.
5. Date-Block Bootstrap 95% Confidence Intervals for strategy returns.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def run_buffered_long_only_backtest(
    eval_df: pd.DataFrame,
    kse_df: pd.DataFrame,
    score_col: str = "pred_score",
    ret_col: str = "fwd_ret_20d",
    date_col: str = "trading_date",
    rebalance_step: int = 20,
    cost_levels: List[float] = [0.0025, 0.0050, 0.0100],  # 0.25%, 0.50%, 1.00% round-trip
    entry_pct: float = 0.15,
    exit_pct: float = 0.30,
    min_stocks: int = 10,
    n_bootstrap: int = 500,
    seed: int = 42,
) -> Dict[str, Any]:
    """Execute buffered long-only top-quintile backtest with cost sensitivity analysis."""
    work = eval_df.copy().sort_values([date_col, "effective_ticker"]).reset_index(drop=True)
    unique_dates = sorted(work[date_col].unique())
    rebalance_dates = unique_dates[::rebalance_step]

    # Pre-index KSE-100 returns over same rebalance periods
    kse_clean = kse_df.sort_values("trading_date").reset_index(drop=True)
    kse_map = dict(zip(kse_clean["trading_date"], kse_clean["close"]))

    current_holdings = set()
    period_records = []

    for idx, dt in enumerate(rebalance_dates):
        day_sub = work[work[date_col] == dt].dropna(subset=[score_col, ret_col])
        if len(day_sub) < min_stocks:
            continue

        n_active = len(day_sub)
        sorted_sub = day_sub.sort_values(score_col, ascending=False).reset_index(drop=True)
        # Percentile rank (0.0 = top ranked, 1.0 = bottom ranked)
        sorted_sub["rank_pct"] = (sorted_sub.index + 1) / float(n_active)

        entry_cutoff = entry_pct
        exit_cutoff = exit_pct

        candidate_entries = set(sorted_sub[sorted_sub["rank_pct"] <= entry_cutoff]["effective_ticker"])
        active_in_universe = set(sorted_sub["effective_ticker"])
        surviving_holdings = {t for t in current_holdings if t in set(sorted_sub[sorted_sub["rank_pct"] <= exit_cutoff]["effective_ticker"])}

        # New portfolio = surviving holdings + newly qualifying entries
        new_holdings = surviving_holdings.union(candidate_entries)
        if not new_holdings:
            # Fallback to top 15% if set is empty
            new_holdings = set(sorted_sub.head(max(int(n_active * entry_pct), 2))["effective_ticker"])

        # Compute one-way turnover: share of portfolio replaced
        if len(current_holdings) > 0:
            sold_count = len(current_holdings - new_holdings)
            bought_count = len(new_holdings - current_holdings)
            turnover_fraction = (sold_count + bought_count) / (2.0 * max(len(new_holdings), 1))
        else:
            turnover_fraction = 1.0  # Initial portfolio construction

        # Calculate basket return
        basket_rows = sorted_sub[sorted_sub["effective_ticker"].isin(new_holdings)]
        period_gross_ret = float(basket_rows[ret_col].mean() / 100.0)

        # Benchmark KSE-100 return over same period
        kse_ret = 0.0
        if dt in kse_map:
            # Look ahead 20 sessions for KSE close
            curr_kse_idx = kse_clean.index[kse_clean["trading_date"] == dt]
            if len(curr_kse_idx) > 0:
                k_pos = curr_kse_idx[0]
                target_k_pos = min(k_pos + rebalance_step, len(kse_clean) - 1)
                kse_start = kse_clean.loc[k_pos, "close"]
                kse_end = kse_clean.loc[target_k_pos, "close"]
                kse_ret = float((kse_end - kse_start) / kse_start)

        period_records.append({
            "rebalance_date": dt,
            "active_universe_count": n_active,
            "held_positions_count": len(new_holdings),
            "turnover_pct": round(turnover_fraction * 100.0, 1),
            "turnover_fraction": turnover_fraction,
            "gross_return": period_gross_ret,
            "gross_return_pct": round(period_gross_ret * 100.0, 2),
            "kse100_return": kse_ret,
            "kse100_return_pct": round(kse_ret * 100.0, 2),
        })

        current_holdings = new_holdings

    if not period_records:
        return {"error": "Insufficient observations for backtest"}

    df_p = pd.DataFrame(period_records)
    n_periods = len(df_p)
    periods_per_year = 252.0 / float(rebalance_step)

    # Benchmark stats
    kse_rets = df_p["kse100_return"].to_numpy()
    kse_cum_ret = float(np.prod(1.0 + kse_rets) - 1.0)
    kse_ann_ret = float(np.mean(kse_rets) * periods_per_year)
    kse_ann_vol = float(np.std(kse_rets) * math.sqrt(periods_per_year))
    kse_sharpe = float(kse_ann_ret / kse_ann_vol) if kse_ann_vol > 1e-6 else 0.0

    kse_eq = np.cumprod(1.0 + kse_rets)
    kse_peak = np.maximum.accumulate(kse_eq)
    kse_dd = float(np.min((kse_eq - kse_peak) / np.maximum(kse_peak, 1e-6)))

    mean_turnover_pct = float(df_p["turnover_pct"].mean())

    # Evaluate across each requested cost level
    cost_sensitivity = {}
    gross_rets = df_p["gross_return"].to_numpy()
    turnover_fractions = df_p["turnover_fraction"].to_numpy()

    # Gross metrics
    eq_gross = np.cumprod(1.0 + gross_rets)
    cum_ret_gross = float(eq_gross[-1] - 1.0)
    ann_ret_gross = float(np.mean(gross_rets) * periods_per_year)
    ann_vol_gross = float(np.std(gross_rets) * math.sqrt(periods_per_year))
    sharpe_gross = float(ann_ret_gross / ann_vol_gross) if ann_vol_gross > 1e-6 else 0.0

    for cost_rt in cost_levels:
        # Net return = gross_return - (turnover_fraction * cost_rt)
        net_rets = gross_rets - (turnover_fractions * cost_rt)
        eq_net = np.cumprod(1.0 + net_rets)
        cum_ret_net = float(eq_net[-1] - 1.0)
        ann_ret_net = float(np.mean(net_rets) * periods_per_year)
        ann_vol_net = float(np.std(net_rets) * math.sqrt(periods_per_year))
        sharpe_net = float(ann_ret_net / ann_vol_net) if ann_vol_net > 1e-6 else 0.0

        # Drawdown
        cummax_net = np.maximum.accumulate(eq_net)
        dd_net = float(np.min((eq_net - cummax_net) / np.maximum(cummax_net, 1e-6)))

        # Alpha vs KSE-100
        alpha_ann = ann_ret_net - kse_ann_ret
        win_rate = float((net_rets > 0).mean())

        # Date-block bootstrap for Net Annualized Return
        rng = np.random.default_rng(seed)
        boot_ann_rets = []
        for _ in range(n_bootstrap):
            sampled_idx = rng.integers(0, n_periods, size=n_periods)
            boot_ann_rets.append(float(np.mean(net_rets[sampled_idx]) * periods_per_year))
        ci_ann_net = (
            round(float(np.percentile(boot_ann_rets, 2.5)) * 100.0, 2),
            round(float(np.percentile(boot_ann_rets, 97.5)) * 100.0, 2),
        )

        cost_key = f"{round(cost_rt * 100.0, 2)}%"
        cost_sensitivity[cost_key] = {
            "round_trip_cost_pct": round(cost_rt * 100.0, 2),
            "cumulative_return_net_pct": round(cum_ret_net * 100.0, 2),
            "annualized_return_net_pct": round(ann_ret_net * 100.0, 2),
            "annualized_volatility_net_pct": round(ann_vol_net * 100.0, 2),
            "sharpe_ratio_net": round(sharpe_net, 2),
            "max_drawdown_pct": round(dd_net * 100.0, 2),
            "win_rate_pct": round(win_rate * 100.0, 1),
            "alpha_vs_kse100_pct": round(alpha_ann * 100.0, 2),
            "bootstrap_ci95_ann_ret_pct": ci_ann_net,
        }

    return {
        "strategy_type": "Buffered Long-Only Top-Quintile",
        "entry_threshold_pct": round(entry_pct * 100.0, 1),
        "exit_threshold_pct": round(exit_pct * 100.0, 1),
        "rebalance_periods_count": n_periods,
        "mean_held_positions": round(float(df_p["held_positions_count"].mean()), 1),
        "mean_turnover_pct_per_rebalance": round(mean_turnover_pct, 1),
        "gross_cumulative_return_pct": round(cum_ret_gross * 100.0, 2),
        "gross_annualized_return_pct": round(ann_ret_gross * 100.0, 2),
        "gross_annualized_volatility_pct": round(ann_vol_gross * 100.0, 2),
        "gross_sharpe_ratio": round(sharpe_gross, 2),
        "kse100_benchmark": {
            "cumulative_return_pct": round(kse_cum_ret * 100.0, 2),
            "annualized_return_pct": round(kse_ann_ret * 100.0, 2),
            "annualized_volatility_pct": round(kse_ann_vol * 100.0, 2),
            "sharpe_ratio": round(kse_sharpe, 2),
            "max_drawdown_pct": round(kse_dd * 100.0, 2),
        },
        "cost_sensitivity_table": cost_sensitivity,
        "periods_breakdown": df_p.to_dict(orient="records"),
    }
