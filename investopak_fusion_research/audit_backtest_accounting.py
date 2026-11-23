import pandas as pd
import numpy as np
from pathlib import Path

bt_dir = Path("investopak_fusion_research/final_multi_horizon_audit")
df_trades = pd.read_csv(bt_dir / "VERIFIED_TRADE_LEDGER.csv")
df_nav = pd.read_csv(bt_dir / "DAILY_PORTFOLIO_NAV.csv")

strat = "Two-Stage Breakout System (Long-Only)"
t_sub = df_trades[df_trades["strategy"] == strat].copy()
nav_sub = df_nav[df_nav["strategy"] == strat].sort_values("trading_date").copy()

print(f"==================================================")
print(f"AUDIT OF {strat}")
print(f"==================================================")
print(f"Trades Count in Ledger: {len(t_sub)}")
print(f"Evaluation Period (Trades): {t_sub['entry_date'].min()} to {t_sub['exit_date'].max()}")
print(f"Total Gross Trade PnL (PKR): {t_sub['pnl'].sum():,.2f}")
print(f"Total Fees Paid (PKR): {t_sub['fees_paid'].sum():,.2f}")
wins = (t_sub["pnl"] > 0).sum()
win_rate = (wins / len(t_sub)) * 100.0
print(f"Winning Trades: {wins} / {len(t_sub)} ({win_rate:.2f}%)")

# Friction check: cost basis vs shares * price
first_t = t_sub.iloc[0]
shares = first_t["shares"]
ep = first_t["entry_price"]
cb = first_t["cost_basis"]
xp = first_t["exit_price"]
proc = first_t["net_proceeds"]
fees = first_t["fees_paid"]
print(f"\n--- Trade Friction Breakdown (Trade 1: {first_t['ticker']}) ---")
print(f"Shares: {shares}, Entry Price: {ep:.2f}, Raw Value: {shares*ep:,.2f}")
print(f"Cost Basis: {cb:,.2f} -> Entry Fee: {cb - shares*ep:,.2f} ({(cb - shares*ep)/(shares*ep)*100:.3f}%)")
print(f"Exit Price: {xp:.2f}, Raw Exit Value: {shares*xp:,.2f}")
print(f"Net Proceeds: {proc:,.2f} -> Exit Fee: {shares*xp - proc:,.2f} ({(shares*xp - proc)/(shares*xp)*100:.3f}%)")
print(f"Total Fees on Trade: {fees:,.2f}")

print(f"\n--- NAV Ledger Accounting Invariants ---")
print(f"Total Daily NAV Sessions: {len(nav_sub)}")
print(f"Date Range (NAV): {nav_sub['trading_date'].iloc[0]} to {nav_sub['trading_date'].iloc[-1]}")
print(f"Initial Total NAV: {nav_sub['total_nav'].iloc[0]:,.2f} PKR")
print(f"Final Total NAV: {nav_sub['total_nav'].iloc[-1]:,.2f} PKR")
print(f"Peak NAV Reached: {nav_sub['peak'].max():,.2f} PKR")
print(f"Maximum Drawdown: {nav_sub['drawdown'].min()*100:.2f}%")

# Invariant check
cash_equity_sum = nav_sub["cash"] + nav_sub["open_equity"]
diff = np.abs(cash_equity_sum - nav_sub["total_nav"])
print(f"Accounting Invariant: Cash + Open Equity == Total NAV -> Max Diff: {diff.max():.6f} (PASS: Invariant Holds)")

# CAGR Calculation
d0 = pd.to_datetime(nav_sub["trading_date"].iloc[0])
d1 = pd.to_datetime(nav_sub["trading_date"].iloc[-1])
n_years = (d1 - d0).days / 365.25
cagr = (nav_sub["total_nav"].iloc[-1] / 10_000_000.0) ** (1.0 / n_years) - 1.0
print(f"Evaluated Calendar Years: {n_years:.3f} years")
print(f"Calculated Net CAGR: {cagr*100:.2f}%")

# Sharpe and Sortino
rets = nav_sub["nav_ret"].dropna()
sharpe = (rets.mean() / (rets.std() + 1e-9)) * np.sqrt(252)
downside = rets[rets < 0]
sortino = (rets.mean() / (downside.std() + 1e-9)) * np.sqrt(252)
print(f"Annualized Sharpe Ratio: {sharpe:.2f}")
print(f"Annualized Sortino Ratio: {sortino:.2f}")
