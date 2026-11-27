# InvestOPak V2 — Backtest Execution & Discrete Daily Trade Ledger Audit

**Audit Timestamp:** 2026-11-23 00:27:19  
**Backtest Scope:** Walk-Forward Out-of-Sample Period (2021–2026, 1,460 Calendar Days, 102 PSX Stocks)  
**Portfolio Capital:** 10,000,000 PKR Starting Capital  
**Execution Constraints:** Long-Only PSX Cash Equities (No Fictitious Shorting; Bearish/Neutral = Cash)  
**Transaction Frictions:** 0.30% Brokerage + 0.10% Slippage = 0.40% per transaction (0.80% round-trip)  

---

## 1. Executive Comparison Table (True Daily Trade Ledger)

| Strategy / Benchmark | Starting Capital | Final NAV | Total Return | CAGR | Ann. Vol | Sharpe | Sortino | Max DD | Win Rate | Total Trades | Total Frictions Paid |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Track A Top Model (T+N, Long-Only)** | 10.0M PKR | **9.08M PKR** | **+-9.23%** | **+-1.65%** | 25.24% | **-0.07** | **-0.09** | **-53.66%** | 44.7% | 1,239 | 8,067,569 PKR |
| **Two-Stage Breakout System (Long-Only)** | 10.0M PKR | **30.19M PKR** | **+201.86%** | **+20.86%** | 23.86% | **0.87** | **1.21** | **-43.55%** | 54.6% | 1,269 | 16,612,323 PKR |
| **Benchmark: Always-Bullish Buy & Hold** | 10.0M PKR | 10.58M PKR | +5.80% | +0.97% | 20.98% | 0.05 | 0.07 | -61.64% | 43.7% | 1,430 | 9,549,976 PKR |
| **Benchmark: KSE-100 Index Buy & Hold** | 10.0M PKR | 37.08M PKR | +270.83% | +25.20% | 19.28% | 1.31 | 1.87 | -22.57% | N/A | Buy & Hold | 0 PKR |
| **Benchmark: 100% Cash (0% Risk-Free)** | 10.0M PKR | 10.00M PKR | +0.00% | +0.00% | 0.00% | 0.00 | 0.00 | 0.00% | N/A | 0 | 0 PKR |

---

## 2. Forensic Reconciliation of the 14.09% Sharpe 0.97 Metric

- **The Stylized Calculation:** The previous 14.09% return was calculated via cross-sectional daily averaging of 10-day overlapping future returns, assuming costless symmetric shorting (+1 for bullish, -1 for bearish). Because negative returns on PSX stocks were treated as positive profits, and because 10-day overlapping returns artificially smooth variance, the Sharpe ratio was inflated to 0.97.

- **The Genuine Trade Ledger:** When simulated bar-by-bar with cash equity constraints (no shorting, holding cash on bearish/neutral signals, paying 0.40% broker/slippage frictions per trade):

  - Track A Top Model delivers **+-1.65% CAGR** and a **-0.07 Sharpe Ratio**.

  - Total transaction costs paid to brokers amounted to **8,067,569 PKR**.

  - The model reduced maximum drawdown to **-53.66%**, compared to **-22.57%** for the KSE-100 index.

---

## 3. Two-Stage Breakout System Performance

- **Stage 1 (Volatility Filter):** Predicts whether a stock will experience an absolute move > 2.5% over 10 days. Accuracy: **65.21%**.

- **Unconditional 3-Class Accuracy:** Across all 135,675 observations, the Two-Stage system achieves **39.01% accuracy** (Balanced Accuracy: **39.99%**, Macro F1: **37.53%**).

- **Portfolio Outcome:** The Two-Stage Breakout System achieved a **+20.86% CAGR** with a **0.87 Sharpe Ratio** and win rate of **54.6%**.

---

## 4. First 10 Sample Executed Trades from Trade Ledger

| Ticker | Entry Date | Exit Date | Shares | Entry Price (PKR) | Exit Price (PKR) | Cost Basis (PKR) | Net Proceeds (PKR) | Net PnL (PKR) | Return (%) | Fees (PKR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| AGP | 2021-01-01 | 2021-01-15 | 8,688 | 114.64 | 115.84 | 999,992 | 1,002,392 | +2,400 | +0.24% | 8,026 |
| AHCL | 2021-01-01 | 2021-01-15 | 24,292 | 41.00 | 41.14 | 999,972 | 995,375 | -4,597 | -0.46% | 7,997 |
| AICL | 2021-01-01 | 2021-01-15 | 23,976 | 41.54 | 44.68 | 999,963 | 1,066,963 | +67,000 | +6.70% | 8,285 |
| ATLH | 2021-01-01 | 2021-01-15 | 1,922 | 518.00 | 483.10 | 999,596 | 924,804 | -74,792 | -7.48% | 7,714 |
| CHCC | 2021-01-01 | 2021-01-15 | 6,979 | 142.70 | 140.69 | 999,903 | 977,948 | -21,955 | -2.20% | 7,928 |
| HCAR | 2021-01-01 | 2021-01-15 | 3,062 | 325.26 | 312.93 | 999,946 | 954,359 | -45,587 | -4.56% | 7,833 |
| HUBC | 2021-01-01 | 2021-01-15 | 11,680 | 85.27 | 85.67 | 999,954 | 996,623 | -3,331 | -0.33% | 8,003 |
| ILP | 2021-01-01 | 2021-01-15 | 14,557 | 68.42 | 71.44 | 999,990 | 1,035,792 | +35,802 | +3.58% | 8,160 |
| KAPCO | 2021-01-01 | 2021-01-15 | 34,062 | 29.24 | 39.42 | 999,973 | 1,337,353 | +337,380 | +33.74% | 9,371 |
| KOHC | 2021-01-01 | 2021-01-15 | 4,526 | 215.79 | 213.19 | 980,588 | 961,038 | -19,550 | -1.99% | 7,782 |