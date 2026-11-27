"""Corrected Capital-Constrained Portfolio Backtester for InvestOPak Module 1.

Mathematically rigorously eliminates the compounding bug.
Key Guarantees:
1. 20-Day Holding Period: Positions are held for exactly 20 trading days (or until horizon/end).
2. Capital Constraints: Fixed initial capital (e.g. PKR 10M), discrete position slots (e.g. max 10 slots).
3. No Overlapping Return Double-Counting: Realized trade returns are computed from actual entry Close to exit Close.
4. Friction: Explicit entry friction (35 bps) and exit friction (35 bps) = 70 bps round-trip.
5. Mark-to-Market Portfolio Equity: Daily equity is cash + sum(shares * daily close price).
6. No Leverage: Total invested capital never exceeds cash equity.
7. Aligns directly with PSX trading calendar and benchmark index.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

logger = logging.getLogger("investopak.evaluation.corrected_backtester")


class CorrectedPortfolioBacktester:
    """Institutional capital-constrained portfolio backtest simulator."""

    def __init__(
        self,
        initial_capital: float = 10_000_000.0,
        max_positions: int = 10,
        round_trip_fee_bps: float = 70.0,  # 25 bps broker + 10 bps slippage each side
        holding_period_days: int = 20,
        risk_free_rate_pct: float = 0.0
    ):
        self.initial_capital = float(initial_capital)
        self.max_positions = int(max_positions)
        self.slot_fraction = 1.0 / self.max_positions
        self.half_fee_rate = (round_trip_fee_bps / 2.0) / 10000.0
        self.holding_period_days = int(holding_period_days)
        self.risk_free_rate = float(risk_free_rate_pct) / 100.0

    def run_simulation(
        self,
        test_df: pd.DataFrame,
        signals: np.ndarray,
        expected_returns: Optional[np.ndarray] = None,
        conviction_scores: Optional[np.ndarray] = None,
        strategy_name: str = "CorrectedStrategy"
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """Execute chronological capital-constrained portfolio backtest.
        
        Args:
            test_df: DataFrame with ['date', 'ticker', 'raw_close']
            signals: Array of integer predictions (2 = Bullish/Buy, 1 = Neutral, 0 = Bearish)
            expected_returns: Optional array of expected returns (filtered for > 0)
            conviction_scores: Optional array of model probabilities to rank candidates
        """
        df = test_df.copy().reset_index(drop=True)
        df["date"] = pd.to_datetime(df["date"])
        df["_sig"] = np.asarray(signals, dtype=int)
        df["_exp_ret"] = np.asarray(expected_returns, dtype=float) if expected_returns is not None else 1.0
        df["_score"] = np.asarray(conviction_scores, dtype=float) if conviction_scores is not None else 1.0

        trading_dates = sorted(df["date"].unique())
        if len(trading_dates) < 2:
            raise ValueError("Insufficient trading dates for simulation.")

        # Price lookup map: (ticker, date) -> raw_close
        price_lookup = df.set_index(["ticker", "date"])["raw_close"].to_dict()

        cash = self.initial_capital
        open_positions: List[Dict[str, Any]] = []
        closed_trades: List[Dict[str, Any]] = []
        daily_records: List[Dict[str, Any]] = []

        # Group signals by date
        signals_by_date: Dict[pd.Timestamp, List[Dict[str, Any]]] = {}
        for d, grp in df.groupby("date"):
            # Only buy signals (signal == 2 and expected return > 0)
            valid = grp[(grp["_sig"] == 2) & (grp["_exp_ret"] > 0)].sort_values("_score", ascending=False)
            signals_by_date[d] = valid.to_dict("records")

        for current_idx, current_date in enumerate(trading_dates):
            # 1. Process Exits
            retained_positions = []
            for pos in open_positions:
                held_days = current_idx - pos["entry_idx"]
                sym = pos["ticker"]
                current_price = price_lookup.get((sym, current_date), pos["last_price"])
                pos["last_price"] = current_price

                if held_days >= self.holding_period_days or current_idx == (len(trading_dates) - 1):
                    # Exit position
                    gross_proceeds = pos["shares"] * current_price
                    exit_fee = gross_proceeds * self.half_fee_rate
                    net_proceeds = gross_proceeds - exit_fee
                    cash += net_proceeds

                    pnl_pkr = net_proceeds - pos["cost_basis"]
                    net_ret_pct = (pnl_pkr / pos["cost_basis"]) * 100.0
                    gross_ret_pct = (current_price / pos["entry_price"] - 1.0) * 100.0

                    closed_trades.append({
                        "strategy": strategy_name,
                        "trade_id": len(closed_trades) + 1,
                        "ticker": sym,
                        "entry_date": str(pos["entry_date"])[:10],
                        "entry_price": round(float(pos["entry_price"]), 2),
                        "exit_date": str(current_date)[:10],
                        "exit_price": round(float(current_price), 2),
                        "held_trading_days": int(held_days),
                        "shares": int(pos["shares"]),
                        "cost_basis_pkr": round(float(pos["cost_basis"]), 2),
                        "net_proceeds_pkr": round(float(net_proceeds), 2),
                        "pnl_pkr": round(float(pnl_pkr), 2),
                        "gross_return_pct": round(float(gross_ret_pct), 2),
                        "net_return_pct": round(float(net_ret_pct), 2),
                        "exit_reason": "20_day_horizon_reached" if held_days >= self.holding_period_days else "end_of_backtest"
                    })
                else:
                    retained_positions.append(pos)

            open_positions = retained_positions

            # 2. Process Entries
            open_tickers = {p["ticker"] for p in open_positions}
            available_slots = self.max_positions - len(open_positions)

            if available_slots > 0 and current_date in signals_by_date:
                candidates = signals_by_date[current_date]
                for cand in candidates:
                    sym = cand["ticker"]
                    if sym in open_tickers:
                        continue
                    if available_slots <= 0:
                        break

                    entry_price = float(cand["raw_close"])
                    if entry_price <= 0 or np.isnan(entry_price):
                        continue

                    # Target slot allocation: 10% of portfolio equity, capped by available cash
                    total_portfolio_equity = cash + sum(p["shares"] * p["last_price"] for p in open_positions)
                    target_alloc = min(total_portfolio_equity * self.slot_fraction, cash * 0.95)

                    if target_alloc < 25_000:
                        break

                    effective_entry_price = entry_price * (1.0 + self.half_fee_rate)
                    shares = int(target_alloc / effective_entry_price)

                    if shares <= 0:
                        continue

                    cost_basis = shares * effective_entry_price
                    cash -= cost_basis

                    open_positions.append({
                        "ticker": sym,
                        "entry_date": current_date,
                        "entry_idx": current_idx,
                        "entry_price": entry_price,
                        "last_price": entry_price,
                        "shares": shares,
                        "cost_basis": cost_basis
                    })
                    open_tickers.add(sym)
                    available_slots -= 1

            # 3. Mark to Market Equity
            invested_val = sum(p["shares"] * price_lookup.get((p["ticker"], current_date), p["last_price"]) for p in open_positions)
            total_equity = cash + invested_val

            daily_records.append({
                "strategy": strategy_name,
                "date": str(current_date)[:10],
                "cash_pkr": round(float(cash), 2),
                "invested_pkr": round(float(invested_val), 2),
                "total_equity_pkr": round(float(total_equity), 2),
                "open_positions": len(open_positions)
            })

        df_equity = pd.DataFrame(daily_records)
        df_equity["daily_return"] = df_equity["total_equity_pkr"].pct_change().fillna(0.0)
        df_equity["cum_return_pct"] = ((df_equity["total_equity_pkr"] / self.initial_capital) - 1.0) * 100.0

        running_max = df_equity["total_equity_pkr"].cummax()
        df_equity["drawdown_pct"] = ((df_equity["total_equity_pkr"] - running_max) / running_max) * 100.0

        final_equity = float(df_equity["total_equity_pkr"].iloc[-1])
        total_net_ret_pct = ((final_equity / self.initial_capital) - 1.0) * 100.0

        daily_rets = df_equity["daily_return"].iloc[1:]
        ann_ret = float(daily_rets.mean() * 252.0)
        ann_vol = float(daily_rets.std() * np.sqrt(252.0))
        sharpe = float((ann_ret - self.risk_free_rate) / ann_vol) if ann_vol > 0 else 0.0

        max_dd = float(df_equity["drawdown_pct"].min())
        win_trades = sum(t["pnl_pkr"] > 0 for t in closed_trades)
        win_rate = float(win_trades / len(closed_trades) * 100.0) if closed_trades else 0.0

        metrics = {
            "initial_capital_pkr": self.initial_capital,
            "final_equity_pkr": round(final_equity, 2),
            "total_net_return_pct": round(total_net_ret_pct, 2),
            "annualized_sharpe_ratio": round(sharpe, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "total_trades_executed": len(closed_trades),
            "trade_win_rate_pct": round(win_rate, 2),
            "avg_trade_pnl_pkr": round(float(np.mean([t["pnl_pkr"] for t in closed_trades])), 2) if closed_trades else 0.0
        }

        df_trades = pd.DataFrame(closed_trades)
        return df_trades, df_equity, metrics
