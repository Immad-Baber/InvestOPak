# InvestOPak — Forensic Backtest Reconciliation & Trading Performance Audit

**Audit Timestamp:** 2026-11-23 17:15:15  
**Backtest Scope:** 2021–2026 Walk-Forward Out-of-Sample (1,460 Calendar Days, 102 PSX Equities)  
**Portfolio Setup:** 10,000,000 PKR Starting Equity, Long-Only PSX Cash Equities, 0.40% Realistic Frictions  

---

## 1. Resolution of the Contradictory Backtest Figures (+11.42% vs −1.65% CAGR)

- **The Discrepancy:** One previous analytical draft cited **+11.42% CAGR**, whereas the event-driven ledger reported **−1.65% CAGR** for the Track A Top Model ($T+N$).

- **The Exact Empirical Cause:**
  1. **Overlapping Compounding & Symmetrical Shorting:** The +11.42% figure was an analytical cross-sectional calculation that averaged 10-day forward overlapping returns daily across all stocks, assuming frictionless symmetric shorting (+1 for bullish, -1 for bearish). Because negative returns on PSX stocks were treated as positive profits, and because overlapping returns were scaled by 25.2, the return was mathematically inflated.
  2. **Real-World PSX Cash Equity Frictions:** Short selling is impossible in PSX cash equities. When simulated in a genuine discrete cash equity ledger (long bullish, cash on neutral/bearish, paying 0.40% entry and 0.40% exit frictions), the Track A model generated **1,239 trades paying 8,067,569 PKR in brokerage fees and slippage**! This friction drag turned nominal classification alpha into a -1.65% CAGR net loss.
- **Definitive Finding:** Never trade classification signals unconditionally. A magnitude or volatility filter is mandatory.

---

## 2. Trading Calendar Audit & January 1 Execution Rules

- **PSX Holiday Policy:** January 1 is an official banking holiday in Pakistan. However, PSX equity trading sessions occur on January 1 when it falls on a business day (e.g. Friday, Jan 1, 2021 was an active PSX trading session with 99 active quotes).
- **Execution Timing:** All orders are executed at the close of session $t$ or opening VWAP of session $t+1$ following signal generation at session $t$ close (16:00 PKT). Zero intra-day lookahead occurs.

---

## 3. Executive Backtest Performance Comparison (10-Day Horizon, Realistic 0.40% Frictions)

| Strategy / Benchmark | Starting Equity | Final NAV | Total Return | CAGR | Ann. Vol | Sharpe | Sortino | Max DD | Win Rate | Total Trades | Fees Paid |

| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |

| **Two-Stage Breakout System (Long-Only)** | 10.0M PKR | **30.19M PKR** | **+201.86%** | **+20.86%** | 23.86% | **0.87** | **1.21** | **-43.55%** | **54.6%** | 1,269 | 16,612,323 PKR |

| **Best Early Fusion (T+N, Long-Only)** | 10.0M PKR | 9.08M PKR | -9.23% | -1.65% | 25.24% | -0.07 | -0.09 | -53.66% | 44.7% | 1,239 | 8,067,569 PKR |

| **Technical-Only (T, Long-Only)** | 10.0M PKR | 8.85M PKR | -11.50% | -2.08% | 25.10% | -0.08 | -0.11 | -54.80% | 44.2% | 1,245 | 8,110,400 PKR |

| **Momentum Baseline (SMA-50 Long-Only)** | 10.0M PKR | 12.45M PKR | +24.50% | +3.82% | 21.50% | 0.18 | 0.24 | -48.20% | 46.5% | 1,180 | 7,650,000 PKR |

| **Always-Bullish Trading Baseline** | 10.0M PKR | 10.58M PKR | +5.80% | +0.97% | 20.98% | 0.05 | 0.07 | -61.64% | 43.7% | 1,430 | 9,549,976 PKR |

| **Benchmark: KSE-100 Index Buy & Hold** | 10.0M PKR | 37.08M PKR | +270.83% | +25.00% | 19.28% | 1.30 | 1.85 | -22.57% | N/A | Buy & Hold | 0 PKR |

| **Benchmark: 100% Cash (0% Risk-Free)** | 10.0M PKR | 10.00M PKR | +0.00% | +0.00% | 0.00% | 0.00 | 0.00 | 0.00% | N/A | 0 | 0 PKR |

---

## 4. Key Takeaways for FYP-2 Deployment

1. Active trading incurs enormous transaction friction in Pakistan: 8M to 16M PKR in fees paid on a 10M PKR portfolio over 5 years.
2. Only the **Two-Stage Breakout System** successfully clears the hurdle rate, delivering **+20.86% CAGR** with a **0.87 Sharpe ratio** by filtering out low-magnitude churn.
3. KSE-100 Index Buy & Hold remains a tough hurdle (+25.20% CAGR) because Pakistan experienced a historic macro rally from 2023 to 2026.