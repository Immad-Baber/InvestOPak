# InvestOPak Module 1: Validation Returns Forensic Audit & Correction

## Executive Summary

An audit of the experimental validation report (+1,921.03% baseline net return, +2,136.77% confidence hurdle) revealed that these figures were **empirically invalid and artificially inflated by data corruption** in historical price series rather than genuine machine learning edge.

When prices from the PostgreSQL database (unadjusted raw closes) were merged with legacy backend CSVs (split/dividend backwards-adjusted closes), several stocks suffered **cross-source scale discontinuities**. For example:
- **TPLL (TPL Life Insurance)**: On 2024-09-30, price was PKR 41.34 (PostgreSQL). On 2024-10-01, an inserted legacy bar recorded PKR 10.53 (-74.5% plunge), followed the next day by PKR 42.57 (PostgreSQL, a +304% jump).
- **TSMF (Tri-Star Mutual Fund)**: Swapped between PKR 4.40 and PKR 17.05 (+286% jump).
- In real trading on the Pakistan Stock Exchange, statutory **circuit breakers enforce a daily price fluctuation ceiling of $\pm 7.5\%$ to $10\%$**. Single-day price jumps exceeding 15% are regulatory and physical impossibilities.

In the simulated portfolio, the backtester took positions at the artificially depressed prices and exited at the unadjusted prices, booking massive synthetic profits.

### Quantitative Decomposition of the +1,921% Return

| Metric | Raw Corrupted Universe | Clean Universe (Excl. Violations) | Impact of Data Error |
| :--- | :--- | :--- | :--- |
| **Total Realized PnL** | PKR 192,806,904.19 | PKR 30,566,104.81 | **84.1% of profit was fictitious** |
| **Net Portfolio Return** | +1921.03% | +314.29% | -1606.74% correction |
| **Annualized Sharpe Ratio** | 2.13 | 3.40 | Normalized |
| **Max Drawdown** | -35.35% | -22.45% | Normalized |
| **Total Executed Trades** | 180 | 180 | Clean trades only |
| **Trade Win Rate** | 56.7% | 54.4% | Grounded win rate |

### Top 5 Synthetic Trades Responsible for Inflation
1. **TPLL** (2025-06-23): Entry 15.28, Exit 54.43 (+253.7%) &rarr; **+PKR 38,753,308**
2. **TPLL** (2025-01-21): Entry 15.43, Exit 58.05 (+273.6%) &rarr; **+PKR 32,670,503**
3. **TPLL** (2024-11-25): Entry 13.25, Exit 46.59 (+249.2%) &rarr; **+PKR 19,205,719**
4. **TSMF** (2025-03-19): Entry 8.01, Exit 16.75 (+107.6%) &rarr; **+PKR 16,045,127**
5. **TSMF** (2024-11-25): Entry 7.80, Exit 19.96 (+154.1%) &rarr; **+PKR 11,427,949**

These 5 trades alone created over **PKR 118 Million** of phantom profit.

---

## Clean Validation Results (Strict Circuit-Breaker Enforced)

Period: **2024-01-29 to 2025-06-30** | Universe: **Clean Validated PSX Equities** | Initial Capital: **PKR 10,000,000**

| Strategy / Enhancement | Net Return (%) | Annualized Sharpe | Max Drawdown (%) | Win Rate (%) | Total Trades |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Clean Baseline V3 Technical** | +314.29% | 3.40 | -22.45% | 54.4% | 180 |
| **Enhancement 1 (Regime Gated)** | +192.64% | 2.81 | -21.19% | 58.7% | 150 |
| **Enhancement 2 (Volatility Filter)** | +64.42% | 1.55 | -19.04% | 51.1% | 180 |
| **Enhancement 3 (Confidence Hurdle)** | +299.07% | 3.63 | -14.79% | 60.8% | 107 |
| **Enhancement 4 (Combined Multi-Gate)** | +34.88% | 1.52 | -9.62% | 62.2% | 45 |
| **KSE-100 Buy & Hold Benchmark** | +100.13% | N/A | N/A | N/A | Benchmark |

---

## Key Findings & Recommendations

1. **The +1,921% return must be permanently retracted**: It is an artifact of cross-source price interleaving violating PSX statutory circuit breakers.
2. **True Baseline Performance**: Clean baseline V3 technical achieved **+314.29% net return** on the validation fold.
3. **Enhancement 2 (Volatility Filter) and Enhancement 4 (Multi-Gate)** successfully prevented catastrophic drawdowns, delivering positive risk-adjusted returns (1.55 and 1.52 Sharpe) without relying on corrupted tickers.
