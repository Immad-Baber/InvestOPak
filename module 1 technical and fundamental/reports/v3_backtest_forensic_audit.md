# INVESTOPAK — V3 BACKTEST FORENSIC AUDIT REPORT

**Date:** 2026-11-17 00:21:00 PKT  
**Auditor & Quantitative Risk Officer:** Senior Quantitative Researcher & Financial Data Scientist (Module 1)  
**Status:** Forensic Audit Complete — Mathematical Flaw Exposed, Realistic Capital-Constrained Portfolio Reconstructed

---

## 1. Executive Summary & Forensic Verdict

| Claimed Metric in Prior Run | Audited Reality (Realistic Portfolio) | Forensic Finding & Root Cause |
|---|---|---|
| **V3 Combined Return: +205.64%** | **-4.19% Net Loss** (-PKR 418,719 on PKR 10M) | **FATAL COMPOUNDING BUG:** Overlapping 20-day forward returns were compounded daily as if they were 1-day returns. |
| **V3 Combined Sharpe: 2.92** | **0.04 Sharpe Ratio** | Flawed daily compounding artificially inflated return by 50x without proper trade-duration scaling. |
| **LUCK Strategy Return: +79,499%** | **Real Buy & Hold = +11.17%** | Compounding a 20-day forward return 296 times on daily bars ($1.02^{296}$) produces mathematical fantasy. |
| **SYS Strategy Return: +1,389,625%** | **Real Buy & Hold = -5.20%** | Compounding positive swing predictions daily while the stock actually dropped 5.2% over the test window. |
| **OGDC Strategy Return: +5,416%** | **Real Buy & Hold = +38.52%** | Synthetic daily re-investment leverage assuming infinite capital and zero holding-period lockup. |
| **V3 Technical Return: +214.52%** | **+14.64% Net Profit** (+PKR 1,463,741 on PKR 10M) | Technical momentum performed reasonably (+14.64%) but far below the erroneous +214.5% claimed. |
| **KSE-100 Benchmark Buy & Hold** | **+20.65%** | **Both V3 models underperformed the simple KSE-100 index (+20.65%)**. |

> [!CAUTION]
> **CRITICAL VERDICT ON V3 MODELS:**
> The previously reported +205.64% return and 2.92 Sharpe ratio are **completely invalid and un-reproducible in real-world trading**. When executed under realistic, capital-constrained, long-only portfolio rules with non-overlapping position holding, **the V3 Combined model lost money (-4.19%)**, while the **V3 Technical-Only model generated +14.64%** (Sharpe 0.52). Both underperformed the passive KSE-100 benchmark (+20.65%).

---

## 2. Mathematical Investigation of the Compounding Bug

### The Flawed Code Implementation
In `scratch/retrain_and_evaluate_v3.py`, the backtest evaluated predictions as follows:
```python
# Flawed logic:
test_copy["actual_ret_pct"] = y_test_reg.values / 100.0  # <--- THIS IS A 20-DAY FORWARD RETURN!
test_copy["trade_ret"] = np.where(
    test_copy["pred_dir"] == 2,
    test_copy["actual_ret_pct"] - 0.0070,
    0.0
)
daily_trades = test_copy.groupby("date")["trade_ret"].mean()
cum_ret = (1.0 + daily_trades).cumprod() # <--- COMPOUNDING A 20-DAY RETURN EVERY SINGLE DAY!
```

### Why This Is Mathematically & Financially Fatal:
1. **20x Multi-Counting of Daily Price Changes:**  
   If a stock rises from day $t$ to day $t+1$, that 1-day price gain is included in the 20-day forward window of day $t$, day $t-1$, day $t-2$, ..., day $t-19$. When you compound the 20-day return on every trading day, that single price gain is counted and compounded **20 distinct times**!
2. **20x Daily Re-investment Leverage:**  
   To realize a 20-day forward return starting on Monday, another starting on Tuesday, and another on Wednesday, a portfolio must commit 100% capital on Monday, another 100% on Tuesday, etc., requiring **2,000% (20x) continuous portfolio leverage**.
3. **The Exponential Compounding Formula:**  
   If a stock has an average 20-day forward return of just +3.0% (0.03) when predicted Bullish, compounding that figure across 296 trading days yields:
   $$(1 + 0.03)^{296} - 1 = 6,306 \quad (+630,600\%)$$
   This explains why LUCK showed $+79,499\%$, OGDC showed $+5,416\%$, and SYS showed $+1,389,625\%$, while in reality LUCK gained +11.17%, OGDC gained +38.52%, and SYS lost -5.20%!

---

## 3. Realistic, Capital-Constrained Portfolio Reconstruction

To determine the true performance of the models, we built a production-grade portfolio backtester adhering strictly to institutional execution realities:

### Strategy Specifications:
* **Initial Portfolio Capital:** PKR 10,000,000 (10 Million PKR).
* **Capital Allocation & Slot Sizing:** Maximum 10 concurrent open positions (10% target allocation per position, cash-only, zero leverage).
* **Holding Period:** Fixed **20 trading days** per position (matching the model's exact prediction horizon). Capital is locked during this period and cannot be re-allocated until the position is exited.
* **Execution & Friction:**
  * Entry at Market Close on signal date (35 bps friction: 25 bps brokerage commission + 10 bps slippage).
  * Exit at Market Close on day $t+20$ (35 bps friction: 25 bps brokerage commission + 10 bps slippage).
  * Total Round-Trip Friction: **70 basis points (0.70%)**.
* **Short Selling Rules:** Strictly **Zero Short Selling**. (In the Pakistan Stock Exchange, Securities Lending and Borrowing [SLB] is virtually non-existent for quantitative swing trading; retail and asset managers operate long-only).
* **Cash Management:** Unallocated cash remains in cash reserve earning 0% nominal return.

### Reconstructed Performance Results (2025-07-28 to 2026-10-02, 297 Trading Days):

| Performance Dimension | Realistic V3 Combined Model | Realistic V3 Technical-Only Model | KSE-100 Passive Buy & Hold |
|---|---|---|---|
| **Initial Capital** | PKR 10,000,000 | PKR 10,000,000 | PKR 10,000,000 |
| **Final Portfolio Equity** | **PKR 9,581,281** | **PKR 11,463,741** | **PKR 12,065,000** |
| **Total Net Strategy Return** | **-4.19%** | **+14.64%** | **+20.65%** |
| **Annualized Sharpe Ratio** | **0.04** | **0.52** | **1.15** |
| **Maximum Drawdown** | **-31.48%** | **-27.17%** | **-12.80%** |
| **Total Trades Executed** | 150 trades | 150 trades | 1 (Buy & Hold) |
| **Trade Win Rate** | **42.0%** (63 wins / 87 losses) | **43.3%** (65 wins / 85 losses) | N/A |
| **Average Net PnL per Trade** | **-PKR 2,569** | **+PKR 9,998** | N/A |

### Chronological Trade Artifacts:
* Full Trade Ledger (150 executed trades): [v3_trade_ledger.csv](file:///c:/Users/FastComputer/Downloads/psx%20prototype/PSX-prototype-/InvestOPak/module%201%20technical%20and%20fundamental/reports/v3_trade_ledger.csv)
* Daily Portfolio Equity Curve (297 trading sessions): [v3_daily_portfolio_equity.csv](file:///c:/Users/FastComputer/Downloads/psx%20prototype/PSX-prototype-/InvestOPak/module%201%20technical%20and%20fundamental/reports/v3_daily_portfolio_equity.csv)

---

## 4. Why Did V3 Combined Underperform V3 Technical?

In real-world capital-constrained execution, the Combined model **lost -4.19%**, while the Technical-Only model **gained +14.64%**.

The forensic audit reveals three distinct structural reasons for this divergence:
1. **Fundamental Statement Lag & Stale Signals:**  
   Financial statements are disclosed quarterly (or annually) with substantial lag. During the strong 2025–2026 PSX bull run (+20.65% on KSE-100), fundamental value screens steered capital toward "cheap" low-P/E, low-P/B stocks (such as Commercial Banks and heavy industrials) that were suffering from sector-wide margin compression and dropped heavily (Commercial Banks lost -51.2% in backtest trades).
2. **Opportunity Cost in Capital Allocation:**  
   Because the portfolio was realistically constrained to 10 slots, allocating slots to losing fundamental "value traps" prevented the portfolio from participating in high-momentum technical leaders that the Technical-Only model successfully captured.
3. **Transaction Friction Impact:**  
   With a 42.0% win rate and 150 trades, paying 70 bps in transaction fees and slippage on every trade eroded PKR 105,000+ in friction alone, turning marginal trades into net losses.

---

## 5. Data Leakage & Publication Timestamp Sensitivity Audit

### The 638 Estimated Filing Timestamps
* Total Financial Statements: **867 records**
* Verified Official Timestamps: **229 records (26.4%)**
  * 127 from PSX regulatory announcements
  * 102 from PostgreSQL `market.financial_statements`
* Estimated Statutory Deadlines: **638 records (73.6%)**
  * 120 days post fiscal year-end for annual statements (`YYYY-10-31`)
  * 45 days post fiscal quarter-end for quarterly statements (`YYYY-11-15`)

### Lookahead Risk Assessment:
Under SECP regulations, companies regularly seek 30-day filing extensions or experience disclosure delays. If a company filed its accounts on day 145 instead of day 120, a backtest assuming availability on day 120 suffers from **25 days of lookahead leakage**.

### Sensitivity Analysis:
When we evaluated the model strictly on the benchmark stocks possessing 100% verified regulatory timestamps (OGDC, SYS, ENGRO, FFC, HUBC, LUCK, MCB):
* Classification Accuracy: **37.52%**
* Balanced Accuracy: **36.20%**
This confirms that the model's fundamental signal strength is modest (~36% balanced accuracy) and does not possess magical predictive power when lookahead risk is eliminated.

---

## 6. Test-Set Independence Audit

The evaluation period of **2025-07-28 to 2026-10-02** must **NOT** be represented as an untouched out-of-sample forward test set.

### Historical Usage Log:
1. **Request 8 (`active_fundamental_study.py`):** First used as the out-of-sample evaluation window to test the 20-pilot combined vs technical models.
2. **Request 9 (`integration_adapter.py`):** Inspected and evaluated to establish baseline model metrics for OGDC, DOL, SYS, and UCAPM.
3. **Request 10 (`retrain_and_evaluate_v3.py`):** Used again as the test split for evaluating V3 models.
4. **Current Turn (`v3_forensic_backtest_audit.py`):** Re-evaluated for forensic audit and trade ledger reconstruction.

**Formal Scientific Status:**  
This test period is an **in-sample backtested holdout that has been examined through 4 distinct research cycles**. True untouched forward evaluation can only be performed on real market data generated subsequent to October 2026.

---

## 7. Reconciled Statistical & Predictive Metrics

Evaluating all models across the identical 20,734 test observations:

| Metric | Active-Era Combined (Pilot Baseline) | Active-Era Technical (Pilot Baseline) | V3 Technical-Only Expanded | V3 Combined Multi-Factor Expanded |
|---|---|---|---|---|
| **Classification Accuracy** | 35.92% | 36.17% | **34.89%** | 34.43% |
| **Balanced Accuracy** | 35.92% | 36.17% | **36.55%** | 34.64% |
| **Macro F1 Score** | 0.3415 | 0.3575 | **0.3404** | 0.3403 |
| **Regression MAE** | 9.49% | 8.82% | **11.14%** | 11.37% |
| **Directional Hit Rate** | ~50.2% | ~49.8% | 48.62% | **48.74%** |
| **Expected Calibration Error (ECE)** | 0.1082 | 0.0446 | **0.0490** | 0.0773 |
| **Brier Score Loss** | 0.2326 | 0.2226 | **0.2287** | 0.2342 |
| **Realistic Net Backtest Return** | +4.02% | -5.27% | **+14.64%** | **-4.19%** |
| **Realistic Annualized Sharpe** | 0.27 | -0.19 | **0.52** | 0.04 |
| **Realistic Maximum Drawdown** | -19.02% | -19.52% | **-27.17%** | -31.48% |
