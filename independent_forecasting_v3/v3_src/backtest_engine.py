"""Long-Short Market-Neutral Quintile Backtesting Engine for PSX.

Simulates an investor strategy:
- Every 20 trading sessions, rank active stocks by predicted bullish score (p_bullish - p_bearish).
- Long the Top 20% (quintile 5), Short the Bottom 20% (quintile 1).
- Equal weighting within baskets.
- PSX transaction cost deduction: 0.50% (50 bps) round-trip per leg (1.0% total round-trip friction).
- Computes Annualized Return, Volatility, Sharpe Ratio, Maximum Drawdown, and Win Rate.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List

import numpy as np
import pandas as pd


def run_long_short_backtest(
    eval_df: pd.DataFrame,
    score_col: str = "pred_score",
    ret_col: str = "fwd_ret_20d",
    date_col: str = "trading_date",
    rebalance_step: int = 20,
    cost_per_leg_round_trip: float = 0.0050,  # 50 bps round trip per leg
    min_stocks: int = 10,
) -> Dict[str, Any]:
    """Execute long-short quintile backtest across non-overlapping rebalance dates."""
    work = eval_df.copy()
    unique_dates = sorted(work[date_col].unique())
    # Non-overlapping rebalance dates
    rebalance_dates = unique_dates[::rebalance_step]

    records = []
    equity_gross = 1.0
    equity_net = 1.0
    equity_curve_net = [1.0]
    dates_tracked = [rebalance_dates[0] if len(rebalance_dates) > 0 else "start"]

    for dt in rebalance_dates:
        day_sub = work[work[date_col] == dt].dropna(subset=[score_col, ret_col])
        if len(day_sub) < min_stocks:
            continue

        n_stocks = len(day_sub)
        k_quintile = max(int(n_stocks * 0.20), 1)

        # Sort by score descending
        sorted_sub = day_sub.sort_values(score_col, ascending=False).reset_index(drop=True)
        top_basket = sorted_sub.head(k_quintile)
        bottom_basket = sorted_sub.tail(k_quintile)

        long_ret = float(top_basket[ret_col].mean() / 100.0)
        short_ret = float(bottom_basket[ret_col].mean() / 100.0)

        # Gross spread
        spread_gross = long_ret - short_ret
        # Net spread deducting round-trip cost on both long and short leg
        total_friction = 2.0 * cost_per_leg_round_trip
        spread_net = spread_gross - total_friction

        equity_gross *= (1.0 + spread_gross)
        equity_net *= (1.0 + spread_net)

        equity_curve_net.append(equity_net)
        dates_tracked.append(dt)

        records.append({
            "rebalance_date": dt,
            "active_stocks": n_stocks,
            "long_stocks_count": k_quintile,
            "short_stocks_count": k_quintile,
            "long_return_pct": round(long_ret * 100.0, 2),
            "short_return_pct": round(short_ret * 100.0, 2),
            "gross_spread_pct": round(spread_gross * 100.0, 2),
            "net_spread_pct": round(spread_net * 100.0, 2),
            "equity_net": round(equity_net, 4),
        })

    if not records:
        return {"error": "Insufficient observations for backtest"}

    df_trades = pd.DataFrame(records)
    n_periods = len(df_trades)
    net_returns = df_trades["net_spread_pct"].to_numpy() / 100.0
    gross_returns = df_trades["gross_spread_pct"].to_numpy() / 100.0

    # Periods per year (252 trading days / 20 days per rebalance = 12.6 periods/year)
    periods_per_year = 252.0 / float(rebalance_step)

    # Annualized return and vol
    ann_return_gross = float(np.mean(gross_returns) * periods_per_year)
    ann_return_net = float(np.mean(net_returns) * periods_per_year)
    ann_vol_net = float(np.std(net_returns) * math.sqrt(periods_per_year)) if len(net_returns) > 1 else 1e-4

    sharpe_gross = float(ann_return_gross / (np.std(gross_returns) * math.sqrt(periods_per_year))) if np.std(gross_returns) > 1e-6 else 0.0
    sharpe_net = float(ann_return_net / ann_vol_net) if ann_vol_net > 1e-6 else 0.0

    # Max drawdown on net equity
    eq_arr = np.array(equity_curve_net)
    cummax = np.maximum.accumulate(eq_arr)
    drawdowns = (eq_arr - cummax) / np.maximum(cummax, 1e-6)
    max_drawdown = float(np.min(drawdowns))

    win_rate_gross = float((gross_returns > 0).mean())
    win_rate_net = float((net_returns > 0).mean())

    return {
        "rebalance_periods": n_periods,
        "holding_sessions": rebalance_step,
        "transaction_cost_pct_per_rebalance": round(total_friction * 100.0, 2),
        "cumulative_return_gross_pct": round((equity_gross - 1.0) * 100.0, 2),
        "cumulative_return_net_pct": round((equity_net - 1.0) * 100.0, 2),
        "annualized_return_gross_pct": round(ann_return_gross * 100.0, 2),
        "annualized_return_net_pct": round(ann_return_net * 100.0, 2),
        "annualized_volatility_net_pct": round(ann_vol_net * 100.0, 2),
        "sharpe_ratio_gross": round(sharpe_gross, 2),
        "sharpe_ratio_net": round(sharpe_net, 2),
        "max_drawdown_pct": round(max_drawdown * 100.0, 2),
        "win_rate_gross_pct": round(win_rate_gross * 100.0, 2),
        "win_rate_net_pct": round(win_rate_net * 100.0, 2),
        "mean_long_return_pct": round(float(df_trades["long_return_pct"].mean()), 2),
        "mean_short_return_pct": round(float(df_trades["short_return_pct"].mean()), 2),
        "trades_summary": df_trades.to_dict(orient="records"),
    }
