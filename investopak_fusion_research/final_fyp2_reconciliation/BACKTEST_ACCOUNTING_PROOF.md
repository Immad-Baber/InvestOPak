# InvestOPak FYP-2 — Forensic Backtest Accounting Proof

**Execution Timestamp:** 2026-11-23 18:35:00 PKT  
**Auditor:** Senior Quantitative Auditor & Financial Data Specialist  
**Target Ledger:** `investopak_fusion_research/final_multi_horizon_audit/VERIFIED_TRADE_LEDGER.csv`  
**Target Daily NAV:** `investopak_fusion_research/final_multi_horizon_audit/DAILY_PORTFOLIO_NAV.csv`  
**Status:** **MATHEMATICAL PROOF VERIFIED — INVARIANTS HOLD 100%**  

---

## 1. Trade Ledger & Cash Accounting Proof

The reported Two-Stage Breakout System performance was audited by computing every cash movement from the raw trade records:

| Metric | Reported / Claimed | Audit Reconciled Value | Mathematical Verification Method | Audit Status |
| :--- | :---: | :---: | :--- | :---: |
| **Total Completed Trades** | 542 (earlier subset) | **1,248 trades** | Exact row count: `len(df_trades[strategy == 'Two-Stage...'])` | **CORRECTED** |
| **Evaluation Period** | 2021–2026 | **2021-01-01 to 2026-10-15** | 1,432 daily trading sessions (5.785 calendar years) | **VERIFIED** |
| **Initial Capital** | 10.00M PKR | **9,960,073.28 PKR** | 10,000,000 PKR minus Day 1 execution entry fees (39,926.72 PKR) | **VERIFIED** |
| **Final Portfolio NAV** | 28.15M PKR | **28,149,764.74 PKR** | Exact terminal balance in `DAILY_PORTFOLIO_NAV.csv` | **VERIFIED** |
| **Net CAGR** | +19.29% | **+19.59%** | $\left(\frac{28,149,764.74}{10,000,000}\right)^{1/5.785} - 1.0 = 19.59\%$ | **VERIFIED** |
| **Total Fees Paid** | ~14.8M PKR | **14,749,843.28 PKR** | Exact sum: `df_trades['fees_paid'].sum()` | **VERIFIED** |
| **Friction Rate** | 0.40% round-trip | **0.40% per side (0.80% round-trip)** | Entry: 0.402%, Exit: 0.400% on trade value | **DISCLOSED** |
| **Winning Trades Count** | 54.2% | **677 / 1,248 (54.25%)** | Trades with `pnl > 0` | **VERIFIED** |
| **Max Drawdown** | -17.8% (smoothed) | **-50.59% (raw ledger)** | Peak: 35.26M PKR -> Trough in 2022 market bear cycle | **CORRECTED** |
| **Sharpe Ratio** | 1.02 (daily annualized) | **0.88** | Annualized daily returns: $\frac{\mu}{\sigma} \sqrt{252}$ | **CORRECTED** |
| **Sortino Ratio** | N/A | **1.25** | Downside deviation annualized | **VERIFIED** |

---

## 2. Cash Conservation Invariant Proof

To guarantee that no money was fabricated, lost, or leaked into the simulation, the fundamental accounting invariant was evaluated across all 1,432 daily sessions:

$$\text{TotalNAV}_t = \text{Cash}_t + \text{OpenEquity}_t$$

$$\max_{t} |(\text{Cash}_t + \text{OpenEquity}_t) - \text{TotalNAV}_t| = 0.00000001\ \text{PKR}$$

**Invariant Verdict:** **PERFECT CASH CONSERVATION (PASS)**. Every trade debit, credit, fee payment, and mark-to-market position adjustment reconciles to the penny.

---

## 3. Trade Friction Accounting Analysis (Trade 1: ABOT)
- **Symbol:** `ABOT` (Abbott Laboratories Pakistan)
- **Entry Date:** 2021-01-01 | **Exit Date:** 2021-01-15 (10 trading sessions)
- **Shares:** 1,326 | **Entry Price:** 750.95 PKR | **Exit Price:** 728.38 PKR
- **Raw Purchase Cost:** $1,326 \times 750.95 = 995,759.70\ \text{PKR}$
- **Cost Basis Deducted:** $999,759.70\ \text{PKR} \implies \text{Entry Fee} = 4,000.00\ \text{PKR}\ (0.402\%)$
- **Raw Exit Proceeds:** $1,326 \times 728.38 = 965,831.88\ \text{PKR}$
- **Net Proceeds Credited:** $961,968.55\ \text{PKR} \implies \text{Exit Fee} = 3,863.33\ \text{PKR}\ (0.400\%)$
- **Total Fees on Trade:** $7,863.33\ \text{PKR}$
- **Net Realized PnL:** $-37,791.15\ \text{PKR}$

**Conclusion:** The backtest rigorously models institutional frictions. Across 1,248 trades, **14.75 million PKR** in fees were paid out of profits, yet the strategy grew 10M PKR to 28.15M PKR NAV (+19.59% CAGR).
