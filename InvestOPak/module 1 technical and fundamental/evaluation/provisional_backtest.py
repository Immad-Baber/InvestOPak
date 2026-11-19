"""Provisional Research-Oriented Financial Signal Backtester for InvestOPak Module 1.

Implements Section 11 strictly:
- Post-close forecasts generated on session t NEVER execute at close[t].
- Earliest hypothetical execution is the next available trading session (t+1),
  evaluated at `open[t+1]` (primary assumption) with `close[t+1]` sensitivity.
- Explicit PSX transaction costs (25 bps/side) + slippage (10 bps/side) = 70 bps round-trip.
- 20-trading-session holding period, discrete capital-constrained portfolio slots,
  no leverage, explicit position overlap handling, turnover tracking, and
  missing/suspended-session protection.
- Direct comparison against KSE-100 Index Buy-and-Hold over the exact same dates.
- Explicitly marked PROVISIONAL (raw unadjusted prices, survivorship & corporate-action caveats).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger("investopak.module1.provisional_backtest")


class ProvisionalSignalBacktester:
    """Research-only next-session execution backtester for decision-support signal audit."""

    def __init__(
        self,
        initial_capital_pkr: float = 10_000_000.0,
        max_positions: int = 10,
        brokerage_bps_per_side: float = 25.0,
        slippage_bps_per_side: float = 10.0,
        holding_sessions: int = 20,
        execution_price_col: str = "next_session_open",
        min_bullish_prob: float = 0.45,
        min_expected_return_pct: float = 0.0,
    ) -> None:
        self.initial_capital = float(initial_capital_pkr)
        self.max_positions = int(max_positions)
        self.slot_fraction = 1.0 / self.max_positions
        self.brokerage_bps = float(brokerage_bps_per_side)
        self.slippage_bps = float(slippage_bps_per_side)
        self.one_way_cost_rate = (self.brokerage_bps + self.slippage_bps) / 10_000.0
        self.holding_sessions = int(holding_sessions)
        self.execution_price_col = execution_price_col
        self.min_bullish_prob = float(min_bullish_prob)
        self.min_expected_return_pct = float(min_expected_return_pct)

    def run(
        self,
        eval_df: pd.DataFrame,
        pred_direction_code: np.ndarray,
        pred_bullish_prob: np.ndarray,
        pred_expected_return_pct: np.ndarray,
        indices_df: Optional[pd.DataFrame] = None,
        strategy_name: str = "ModelSignal",
    ) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
        """Execute provisional next-session backtest on chronological out-of-sample rows."""
        df = eval_df.reset_index(drop=True).copy()
        ticker_col = "effective_ticker" if "effective_ticker" in df.columns else "canonical_ticker"
        df["_ticker"] = df[ticker_col].astype(str)
        df["_date"] = pd.to_datetime(df["trading_date"])
        df["_pred_dir"] = np.asarray(pred_direction_code, dtype=int)
        df["_bull_p"] = np.asarray(pred_bullish_prob, dtype=float)
        df["_exp_ret"] = np.asarray(pred_expected_return_pct, dtype=float)

        # Next-session execution date & price MUST already be attached (from t+1 of same ticker)
        if "next_session_date" not in df.columns or self.execution_price_col not in df.columns:
            raise ValueError(
                f"Backtest requires 'next_session_date' and '{self.execution_price_col}' "
                "to prevent trading on the same close used to compute the forecast."
            )

        df["_exec_date"] = pd.to_datetime(df["next_session_date"], errors="coerce")
        df["_exec_price"] = pd.to_numeric(df[self.execution_price_col], errors="coerce")

        # Sanity assertion: execution date must strictly follow signal date
        valid_exec = df["_exec_date"].notna() & (df["_exec_date"] > df["_date"])
        if not valid_exec.any():
            raise ValueError("No valid next-session execution dates found in eval_df.")

        # Build lookup maps for mark-to-market close & open on trading calendar
        close_lookup = df.set_index(["_ticker", "_date"])["close"].to_dict()
        open_lookup = df.set_index(["_ticker", "_date"])["open"].to_dict()
        trading_dates = sorted(df["_date"].unique())

        # Schedule eligible post-close buy signals from session t to execute on session t+1
        scheduled_entries: Dict[pd.Timestamp, List[Dict[str, Any]]] = {}
        eligible = df[
            valid_exec
            & (df["_pred_dir"] == 2)
            & (df["_bull_p"] >= self.min_bullish_prob)
            & (df["_exp_ret"] > self.min_expected_return_pct)
            & (df["_exec_price"] > 0)
        ].copy()

        for exec_dt, grp in eligible.groupby("_exec_date"):
            ranked = grp.sort_values(["_bull_p", "_exp_ret"], ascending=[False, False])
            scheduled_entries[exec_dt] = ranked.to_dict("records")

        cash = self.initial_capital
        open_positions: List[Dict[str, Any]] = []
        closed_trades: List[Dict[str, Any]] = []
        daily_records: List[Dict[str, Any]] = []
        total_traded_notional = 0.0
        skipped_suspended_exits = 0

        for idx, current_date in enumerate(trading_dates):
            # 1. Process Exits at current_date (after holding_sessions trading sessions)
            retained = []
            for pos in open_positions:
                sym = pos["ticker"]
                has_today_bar = (sym, current_date) in close_lookup
                if has_today_bar:
                    pos["sessions_held"] += 1
                    pos["last_close"] = float(close_lookup[(sym, current_date)])

                is_final_day = idx == (len(trading_dates) - 1)
                due_to_exit = pos["sessions_held"] >= self.holding_sessions or is_final_day

                if due_to_exit:
                    if not has_today_bar and not is_final_day:
                        # Stock did not trade today (suspended/illiquid): wait until next tradable bar
                        skipped_suspended_exits += 1
                        retained.append(pos)
                        continue
                    exit_price = (
                        float(open_lookup.get((sym, current_date), pos["last_close"]))
                        if self.execution_price_col == "next_session_open" and has_today_bar
                        else pos["last_close"]
                    )
                    if exit_price <= 0 or np.isnan(exit_price):
                        exit_price = pos["last_close"]

                    gross_proceeds = pos["shares"] * exit_price
                    exit_cost = gross_proceeds * self.one_way_cost_rate
                    net_proceeds = gross_proceeds - exit_cost
                    cash += net_proceeds
                    total_traded_notional += gross_proceeds

                    pnl = net_proceeds - pos["cost_basis"]
                    net_ret_pct = (pnl / pos["cost_basis"]) * 100.0 if pos["cost_basis"] > 0 else 0.0
                    gross_ret_pct = ((exit_price / pos["entry_price"]) - 1.0) * 100.0

                    closed_trades.append(
                        {
                            "strategy": strategy_name,
                            "ticker": sym,
                            "signal_date": str(pos["signal_date"].date()),
                            "entry_date": str(pos["entry_date"].date()),
                            "entry_price": round(pos["entry_price"], 4),
                            "exit_date": str(current_date.date()),
                            "exit_price": round(exit_price, 4),
                            "sessions_held": int(pos["sessions_held"]),
                            "shares": int(pos["shares"]),
                            "cost_basis_pkr": round(pos["cost_basis"], 2),
                            "net_proceeds_pkr": round(net_proceeds, 2),
                            "pnl_pkr": round(pnl, 2),
                            "gross_return_pct": round(gross_ret_pct, 2),
                            "net_return_pct": round(net_ret_pct, 2),
                            "exit_reason": "horizon_reached" if pos["sessions_held"] >= self.holding_sessions else "end_of_test",
                        }
                    )
                else:
                    retained.append(pos)

            open_positions = retained

            # 2. Process Next-Session Entries scheduled for current_date (signals from previous session)
            open_tickers = {p["ticker"] for p in open_positions}
            available_slots = self.max_positions - len(open_positions)
            if available_slots > 0 and current_date in scheduled_entries:
                for cand in scheduled_entries[current_date]:
                    if available_slots <= 0:
                        break
                    sym = cand["_ticker"]
                    if sym in open_tickers:
                        continue  # Avoid duplicate overlapping position in same stock
                    entry_price = float(cand["_exec_price"])
                    if entry_price <= 0 or np.isnan(entry_price):
                        continue

                    mtm_equity = cash + sum(
                        p["shares"] * float(close_lookup.get((p["ticker"], current_date), p["last_close"]))
                        for p in open_positions
                    )
                    target_alloc = min(mtm_equity * self.slot_fraction, cash * 0.98)
                    if target_alloc < 25_000.0:
                        break

                    effective_entry = entry_price * (1.0 + self.one_way_cost_rate)
                    shares = int(target_alloc / effective_entry)
                    if shares <= 0:
                        continue

                    cost_basis = shares * effective_entry
                    cash -= cost_basis
                    total_traded_notional += shares * entry_price

                    open_positions.append(
                        {
                            "ticker": sym,
                            "signal_date": cand["_date"],
                            "entry_date": current_date,
                            "entry_price": entry_price,
                            "last_close": float(close_lookup.get((sym, current_date), entry_price)),
                            "shares": shares,
                            "cost_basis": cost_basis,
                            "sessions_held": 0,
                        }
                    )
                    open_tickers.add(sym)
                    available_slots -= 1

            # 3. Mark-to-Market Daily Equity
            invested = sum(
                p["shares"] * float(close_lookup.get((p["ticker"], current_date), p["last_close"]))
                for p in open_positions
            )
            total_eq = cash + invested
            daily_records.append(
                {
                    "strategy": strategy_name,
                    "date": str(current_date.date()),
                    "cash_pkr": round(cash, 2),
                    "invested_pkr": round(invested, 2),
                    "total_equity_pkr": round(total_eq, 2),
                    "open_positions": len(open_positions),
                }
            )

        df_eq = pd.DataFrame(daily_records)
        df_eq["daily_return"] = df_eq["total_equity_pkr"].pct_change().fillna(0.0)
        df_eq["cum_return_pct"] = ((df_eq["total_equity_pkr"] / self.initial_capital) - 1.0) * 100.0
        run_max = df_eq["total_equity_pkr"].cummax()
        df_eq["drawdown_pct"] = ((df_eq["total_equity_pkr"] - run_max) / run_max) * 100.0

        final_eq = float(df_eq["total_equity_pkr"].iloc[-1])
        total_ret_pct = ((final_eq / self.initial_capital) - 1.0) * 100.0
        d_rets = df_eq["daily_return"].iloc[1:]
        ann_ret = float(d_rets.mean() * 252.0)
        ann_vol = float(d_rets.std(ddof=0) * np.sqrt(252.0))
        sharpe = float(ann_ret / ann_vol) if ann_vol > 1e-12 else 0.0
        max_dd = float(df_eq["drawdown_pct"].min())
        avg_equity = float(df_eq["total_equity_pkr"].mean())
        turnover_ratio = total_traded_notional / max(avg_equity, 1.0)
        avg_invested_pct = float((df_eq["invested_pkr"] / df_eq["total_equity_pkr"].replace(0, np.nan)).mean() * 100.0)

        win_rate = (
            float(sum(t["pnl_pkr"] > 0 for t in closed_trades) / len(closed_trades) * 100.0)
            if closed_trades
            else 0.0
        )

        # KSE-100 Benchmark over exact same period
        benchmark = self._compute_kse100_benchmark(
            indices_df=indices_df,
            start_date=str(trading_dates[0].date()),
            end_date=str(trading_dates[-1].date()),
        )

        metrics = {
            "status": "PROVISIONAL_RAW_PRICE_BACKTEST",
            "strategy": strategy_name,
            "period": [str(trading_dates[0].date()), str(trading_dates[-1].date())],
            "trading_sessions": int(len(trading_dates)),
            "execution_assumption": f"Next trading session ({self.execution_price_col}); zero same-bar execution",
            "transaction_cost_bps_per_side": self.brokerage_bps,
            "slippage_bps_per_side": self.slippage_bps,
            "round_trip_friction_bps": 2.0 * (self.brokerage_bps + self.slippage_bps),
            "holding_sessions": self.holding_sessions,
            "max_concurrent_positions": self.max_positions,
            "min_bullish_prob": self.min_bullish_prob,
            "initial_capital_pkr": self.initial_capital,
            "final_equity_pkr": round(final_eq, 2),
            "total_net_return_pct": round(total_ret_pct, 2),
            "annualized_volatility_pct": round(ann_vol * 100.0, 2),
            "annualized_sharpe_ratio": round(sharpe, 3),
            "max_drawdown_pct": round(max_dd, 2),
            "total_trades_executed": len(closed_trades),
            "trade_win_rate_pct": round(win_rate, 2),
            "avg_trade_net_return_pct": round(float(np.mean([t["net_return_pct"] for t in closed_trades])), 2)
            if closed_trades
            else 0.0,
            "portfolio_turnover_ratio": round(turnover_ratio, 3),
            "avg_capital_utilization_pct": round(avg_invested_pct, 2),
            "delayed_suspended_exits": int(skipped_suspended_exits),
            "kse100_benchmark": benchmark,
            "excess_return_vs_kse100_pct": (
                round(total_ret_pct - benchmark["total_return_pct"], 2)
                if benchmark.get("available") and benchmark.get("total_return_pct") is not None
                else None
            ),
            "caveats": [
                "PROVISIONAL: Uses raw unadjusted PSX prices (verified corporate-action adjustment factors are unavailable across the full history).",
                "Survivorship bias: Universe reflects KSE-100 constituents available in Module 0 v1.0.1 rather than point-in-time historical index membership.",
                "Research evaluation only: Not brokerage execution, financial advice, or a guarantee of future profitability.",
            ],
        }

        return pd.DataFrame(closed_trades), df_eq, metrics

    @staticmethod
    def _compute_kse100_benchmark(
        indices_df: Optional[pd.DataFrame],
        start_date: str,
        end_date: str,
    ) -> Dict[str, Any]:
        if indices_df is None or indices_df.empty:
            return {"available": False}
        idx = indices_df.copy()
        idx["td"] = pd.to_datetime(idx["trading_date"])
        sub = idx[(idx["td"] >= pd.to_datetime(start_date)) & (idx["td"] <= pd.to_datetime(end_date))].sort_values("td")
        if len(sub) < 2:
            return {"available": False}
        closes = pd.to_numeric(sub["close"], errors="coerce").dropna()
        if len(closes) < 2:
            return {"available": False}
        tot_ret = ((float(closes.iloc[-1]) / float(closes.iloc[0])) - 1.0) * 100.0
        rets = closes.pct_change().dropna()
        ann_vol = float(rets.std(ddof=0) * np.sqrt(252.0))
        ann_ret = float(rets.mean() * 252.0)
        sharpe = float(ann_ret / ann_vol) if ann_vol > 1e-12 else 0.0
        rmax = closes.cummax()
        max_dd = float(((closes - rmax) / rmax).min() * 100.0)
        return {
            "available": True,
            "index": "KSE-100",
            "period": [str(sub["td"].iloc[0].date()), str(sub["td"].iloc[-1].date())],
            "total_return_pct": round(tot_ret, 2),
            "annualized_volatility_pct": round(ann_vol * 100.0, 2),
            "annualized_sharpe_ratio": round(sharpe, 3),
            "max_drawdown_pct": round(max_dd, 2),
        }
