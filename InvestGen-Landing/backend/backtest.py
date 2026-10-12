"""Small, explicit long/flat daily backtester with next-session execution."""
from __future__ import annotations
import numpy as np
import pandas as pd

TRADING_DAYS = 252
DEFAULT_COST = 0.0025


def _metrics(returns: pd.Series, position: pd.Series, equity: pd.Series, cost_trades: int = 0) -> dict:
    r = returns.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    total = float(equity.iloc[-1] - 1.0) if len(equity) else 0.0
    years = len(r) / TRADING_DAYS
    ann = float(equity.iloc[-1] ** (1 / years) - 1) if years > 0 and equity.iloc[-1] > 0 else -1.0 if years > 0 else 0.0
    sd = float(r.std(ddof=1)) if len(r) > 1 else 0.0
    sharpe = float(r.mean() / sd * np.sqrt(TRADING_DAYS)) if sd > 0 else 0.0
    peak = equity.cummax() if len(equity) else equity
    dd = equity / peak - 1 if len(equity) else equity
    return {"total_return": total, "annualised_return": ann, "sharpe": sharpe,
            "max_drawdown": float(dd.min()) if len(dd) else 0.0,
            "n_trades": int(cost_trades), "exposure": float(position.mean()) if len(position) else 0.0,
            "equity_curve": [round(float(x), 8) for x in equity.tolist()]}


def run_backtest(df: pd.DataFrame, signal: pd.Series, cost: float = DEFAULT_COST) -> dict:
    """Signal is known at close t; position is active on t+1. Cost is charged per flip."""
    if "close" not in df or len(df) != len(signal):
        raise ValueError("df must contain close and signal must have the same length")
    if cost < 0 or cost >= 1:
        raise ValueError("cost must be in [0, 1)")
    close = df["close"].astype(float)
    sig = pd.Series(signal, index=df.index).fillna(0).astype(float).clip(0, 1)
    pos = sig.shift(1).fillna(0.0)
    # Returns are indexed by the session on which the position is held: row t
    # represents close[t] -> close[t+1]. This makes a close-t signal shifted to
    # position[t+1] unable to capture the move that occurred before execution.
    market_ret = (close.shift(-1) / close - 1.0).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    changes = pos.diff().abs().fillna(pos.abs())
    net = pos * market_ret - changes * cost
    equity = (1 + net).cumprod()
    return _metrics(net, pos, equity, int((changes > 0).sum()))


def buy_and_hold(df: pd.DataFrame, cost: float = DEFAULT_COST) -> dict:
    signal = pd.Series(1.0, index=df.index)
    return run_backtest(df, signal, cost=cost)
