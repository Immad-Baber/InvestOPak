"""Financial Backtesting Engine for InvestOPak Module 1.

Simulates an algorithmic trading strategy based on 20-day model forecasts with:
- Execution on day t+1 (realistic 1-day trade settlement, no lookahead).
- Transaction fees (25 bps broker/taxes) + Slippage (10 bps).
- Cumulative return, Annualized return, Sharpe Ratio, Max Drawdown, Turnover, and Exposure.
- Comparative Buy-and-Hold benchmark.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional
import numpy as np
import pandas as pd

try:
    from ..config import settings
except (ImportError, ValueError):
    from config import settings

logger = logging.getLogger("investopak.module1.backtest")


class FinancialBacktester:
    """Simulates realistic portfolio trading performance from model signals."""

    def __init__(
        self,
        transaction_cost_bps: float = settings.DEFAULT_TRANSACTION_COST_BPS,
        slippage_bps: float = settings.SLIPPAGE_BPS,
        risk_free_rate_pct: float = 0.0  # conservative baseline
    ):
        self.cost_per_trade = (transaction_cost_bps + slippage_bps) / 10000.0
        self.risk_free_rate = risk_free_rate_pct / 100.0

    def run_backtest(
        self,
        df: pd.DataFrame,
        signals: pd.Series,
        price_col: str = "close"
    ) -> Dict[str, Any]:
        """Execute backtest over price time series.
        
        Args:
            df: DataFrame containing at least ['date', price_col]
            signals: Series aligned with df, containing integer positions:
                     1 = Long, 0 = Flat/Cash
        """
        if df.empty or len(df) < 20:
            return {"status": "INSUFFICIENT_DATA"}

        df_work = df.copy()
        df_work["_price"] = df_work[price_col].astype(float)
        df_work["_signal"] = np.asarray(signals, dtype=float)

        if "ticker" not in df_work.columns:
            df_work["ticker"] = "SINGLE"
        if "date" in df_work.columns:
            df_work["_date"] = pd.to_datetime(df_work["date"])
        else:
            df_work["_date"] = pd.to_datetime(df_work.index)

        # 1. Group by ticker to compute 1-day delayed position and daily asset return
        df_work = df_work.sort_values(["ticker", "_date"]).reset_index(drop=True)
        df_work["_pos"] = df_work.groupby("ticker")["_signal"].shift(1).fillna(0.0)
        df_work["_asset_ret"] = df_work.groupby("ticker")["_price"].pct_change().fillna(0.0)
        df_work["_pos_change"] = df_work.groupby("ticker")["_pos"].diff().abs().fillna(df_work["_pos"])
        df_work["_cost"] = df_work["_pos_change"] * self.cost_per_trade
        df_work["_strat_ret"] = (df_work["_pos"] * df_work["_asset_ret"]) - df_work["_cost"]

        # 2. Aggregate across tickers by calendar date for equal-weighted portfolio return
        daily_portfolio = df_work.groupby("_date").agg(
            strat_ret=("_strat_ret", "mean"),
            asset_ret=("_asset_ret", "mean"),
            pos=("_pos", "mean"),
            cost=("_cost", "sum"),
            pos_change=("_pos_change", "sum")
        ).sort_index()

        strategy_returns = daily_portfolio["strat_ret"].values
        daily_asset_returns = daily_portfolio["asset_ret"].values
        n = len(daily_portfolio)

        # Cumulative equity curves
        equity = np.cumprod(1.0 + np.clip(strategy_returns, -0.99, 1.0)) * 100.0
        buy_hold_equity = np.cumprod(1.0 + np.clip(daily_asset_returns, -0.99, 1.0)) * 100.0

        # Key Metrics
        total_strategy_return = float((equity[-1] / equity[0] - 1.0) * 100.0)
        total_benchmark_return = float((buy_hold_equity[-1] / buy_hold_equity[0] - 1.0) * 100.0)

        n_years = max(0.1, n / settings.ANNUALIZING_FACTOR)
        ann_return = float(((equity[-1] / equity[0]) ** (1.0 / n_years) - 1.0) * 100.0)
        ann_bench_return = float(((buy_hold_equity[-1] / buy_hold_equity[0]) ** (1.0 / n_years) - 1.0) * 100.0)

        # Volatility & Sharpe
        daily_std = float(np.std(strategy_returns))
        daily_mean = float(np.mean(strategy_returns))
        ann_vol = daily_std * np.sqrt(settings.ANNUALIZING_FACTOR) * 100.0

        excess_daily_return = daily_mean - (self.risk_free_rate / settings.ANNUALIZING_FACTOR)
        sharpe = float((excess_daily_return / daily_std) * np.sqrt(settings.ANNUALIZING_FACTOR)) if daily_std > 0 else 0.0

        # Maximum Drawdown
        cum_max = np.maximum.accumulate(equity)
        drawdowns = (equity - cum_max) / cum_max * 100.0
        max_drawdown = float(np.min(drawdowns))

        # Benchmark Max Drawdown
        bench_cum_max = np.maximum.accumulate(buy_hold_equity)
        bench_drawdowns = (buy_hold_equity - bench_cum_max) / bench_cum_max * 100.0
        bench_max_drawdown = float(np.min(bench_drawdowns))

        # Turnover & Trades
        n_trades = int(np.sum(daily_portfolio["pos_change"] > 0.05))
        exposure_pct = float(np.mean(daily_portfolio["pos"] > 0) * 100.0)

        win_days = int(np.sum(strategy_returns > 0))
        loss_days = int(np.sum(strategy_returns < 0))
        win_rate = (win_days / (win_days + loss_days) * 100.0) if (win_days + loss_days) > 0 else 0.0

        return {
            "total_return_pct": round(total_strategy_return, 2),
            "annualized_return_pct": round(ann_return, 2),
            "benchmark_return_pct": round(total_benchmark_return, 2),
            "benchmark_annualized_return_pct": round(ann_bench_return, 2),
            "sharpe_ratio": round(sharpe, 2),
            "annualized_volatility_pct": round(ann_vol, 2),
            "max_drawdown_pct": round(max_drawdown, 2),
            "benchmark_max_drawdown_pct": round(bench_max_drawdown, 2),
            "trades_count": n_trades,
            "num_trades": n_trades,
            "market_exposure_pct": round(exposure_pct, 1),
            "win_rate_pct": round(win_rate, 1),
            "transaction_cost_bps": settings.DEFAULT_TRANSACTION_COST_BPS,
            "slippage_bps": settings.SLIPPAGE_BPS,
            "sessions_evaluated": n
        }
